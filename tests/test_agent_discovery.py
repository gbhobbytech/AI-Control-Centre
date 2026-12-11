"""Finding installed agent tools, without running them."""

from __future__ import annotations

from pathlib import Path

import pytest

from ai_control_centre import agent_discovery
from ai_control_centre.agent_discovery import (
    CONFIGURED,
    FOUND,
    NOT_INSTALLED,
    PROBLEM,
    discover_agents,
    find_agent_installs,
    find_runtime,
    script_runtime,
    validate_agent_program,
)
from ai_control_centre.cli import format_agent_discovery
from ai_control_centre.config import load_app_config
from ai_control_centre.discovery import SOURCE_COMMON, SOURCE_CONFIGURED, SOURCE_PATH
from ai_control_centre.domain import ProcessServiceConfig
from ai_control_centre.presets import apply_agent_preset, load_preset

ROOT = Path(__file__).resolve().parents[1]
ELF = b"\x7fELF\x02\x01\x01"


def _program(path: Path, header: bytes = ELF) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + b"\0" * 32)
    path.chmod(0o755)
    return path


def _node_script(path: Path) -> Path:
    return _program(path, b"#!/usr/bin/env node\n")


@pytest.fixture
def home(tmp_path: Path, monkeypatch) -> Path:
    """A fake home folder. System runtime folders are hidden so tests do not
    depend on what is installed on the machine running them."""
    monkeypatch.setattr(agent_discovery, "RUNTIME_FOLDERS", ("~/.local/bin", "~/.nvm/versions/node/*/bin"))
    folder = tmp_path / "home"
    folder.mkdir()
    return folder


def _discover(home: Path, services=None, path_env: str = ""):
    return {item.preset.id: item for item in discover_agents(services, home=home, path_env=path_env)}


# --- Finding an agent ----------------------------------------------------------


def test_nothing_installed_reports_not_installed_with_install_help(home: Path):
    found = _discover(home)
    assert {item.state for item in found.values()} == {NOT_INSTALLED}
    opencode = found["opencode"]
    assert opencode.preset.agent.install_command and opencode.preset.agent.install_hint
    assert opencode.recommended is None


def test_agent_in_a_known_folder_is_found(home: Path):
    _program(home / ".opencode/bin/opencode")
    item = _discover(home)["opencode"]
    assert item.state == FOUND
    assert item.recommended.source == SOURCE_COMMON
    assert item.recommended.path == home / ".opencode/bin/opencode"


def test_agent_on_path_is_found_and_not_listed_twice(home: Path):
    real = _program(home / ".opencode/bin/opencode")
    item = _discover(home, path_env=str(real.parent))["opencode"]
    assert len(item.installs) == 1
    assert item.recommended.source == SOURCE_PATH  # PATH is checked before known folders


def test_a_symlink_to_the_same_program_is_one_candidate(home: Path):
    real = _program(home / ".opencode/bin/opencode")
    link = home / ".local/bin/opencode"
    link.parent.mkdir(parents=True)
    link.symlink_to(real)
    assert len(_discover(home)["opencode"].installs) == 1


@pytest.mark.parametrize(
    "header, mode, expected",
    [(ELF, 0o644, "not executable"), (b"just some text", 0o755, "not a program")],
    ids=["not-executable", "not-a-program"],
)
def test_unusable_candidates_are_reported_with_a_reason(home: Path, header: bytes, mode: int, expected: str):
    path = _program(home / ".opencode/bin/opencode", header)
    path.chmod(mode)
    item = _discover(home)["opencode"]
    assert item.state == PROBLEM
    assert item.recommended is None
    assert expected in item.installs[0].problems[0]


def test_a_folder_is_not_a_program(home: Path):
    folder = home / "opencode"
    folder.mkdir()
    assert "is a folder" in validate_agent_program(folder, home=home).problems[0]


def test_a_usable_candidate_is_preferred_over_a_broken_one(home: Path):
    broken = home / ".opencode/bin/opencode"
    broken.parent.mkdir(parents=True)
    broken.write_bytes(ELF)
    broken.chmod(0o644)
    good = _program(home / ".local/bin/opencode")
    # Different files, so both are candidates; only the usable one is recommended.
    item = _discover(home, path_env=str(good.parent))["opencode"]
    assert item.state == FOUND
    assert item.recommended.path == good
    assert len(item.installs) == 2


def test_discovery_never_runs_what_it_finds(home: Path, tmp_path: Path):
    marker = tmp_path / "ran"
    _program(home / ".opencode/bin/opencode", f"#!/bin/sh\ntouch {marker}\n".encode())
    _node_script(home / "ai/apps/deepseek-harness/node_modules/.bin/dsh")
    node = _program(home / ".local/bin/node", f"#!/bin/sh\ntouch {marker}\n".encode())
    assert node.exists()
    _discover(home)
    assert not marker.exists()


# --- Runtimes ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "first_line, runtime",
    [
        (b"#!/usr/bin/env node\n", "node"),
        (b"#!/usr/bin/env -S node --no-warnings\n", "node"),
        (b"#!/usr/bin/env python3\n", "python3"),
        (b"#!/bin/sh\n", None),
        (b"#!/usr/bin/node\n", None),
        (ELF, None),
    ],
)
def test_script_runtime_reads_the_first_line(tmp_path: Path, first_line: bytes, runtime):
    assert script_runtime(_program(tmp_path / "tool", first_line)) == runtime


def test_agent_that_needs_node_reports_when_node_is_missing(home: Path):
    _node_script(home / "ai/apps/deepseek-harness/node_modules/.bin/dsh")
    item = _discover(home)["deepseek-harness"]
    assert item.state == PROBLEM
    problem = item.installs[0].problems[0]
    assert "needs node" in problem and "Install node" in problem


def test_node_in_a_version_manager_folder_is_found_and_newest_wins(home: Path):
    _node_script(home / "ai/apps/deepseek-harness/node_modules/.bin/dsh")
    for version in ("v9.11.2", "v22.4.0", "v20.1.0"):
        _program(home / f".nvm/versions/node/{version}/bin/node", b"#!/bin/sh\n")
    item = _discover(home)["deepseek-harness"]
    assert item.state == FOUND
    assert item.recommended.runtime == "node"
    assert item.recommended.runtime_dir == home / ".nvm/versions/node/v22.4.0/bin"


def test_node_on_path_is_preferred_over_version_folders(home: Path, tmp_path: Path):
    _node_script(home / "ai/apps/deepseek-harness/node_modules/.bin/dsh")
    _program(home / ".nvm/versions/node/v22.4.0/bin/node", b"#!/bin/sh\n")
    on_path = tmp_path / "custom/bin"
    _program(on_path / "node", b"#!/bin/sh\n")
    assert find_runtime("node", home=home, path_env=str(on_path)) == on_path


# --- Values for the preset -------------------------------------------------------


def test_discovered_values_use_portable_paths_and_leave_the_workspace_to_the_user(home: Path):
    _node_script(home / "ai/apps/deepseek-harness/node_modules/.bin/dsh")
    _program(home / ".local/bin/node", b"#!/bin/sh\n")
    item = _discover(home)["deepseek-harness"]
    values = item.recommended.preset_values(item.preset, home)
    assert values == {
        "executable": "~/ai/apps/deepseek-harness/node_modules/.bin/dsh",
        "node_bin_dir": "~/.local/bin",
    }
    assert "workspace" not in values


def test_a_program_that_needs_no_runtime_gets_only_its_path(home: Path):
    _program(home / ".opencode/bin/opencode")
    item = _discover(home)["opencode"]
    assert item.recommended.preset_values(item.preset, home) == {"executable": "~/.opencode/bin/opencode"}


def test_values_are_refused_for_an_unusable_install(home: Path):
    install = validate_agent_program(home / "missing", home=home)
    with pytest.raises(ValueError, match="cannot be used"):
        install.preset_values(load_preset("opencode"), home)


def test_discovered_values_can_be_applied_to_a_configuration(home: Path, tmp_path: Path):
    """Discovery feeds the presets: found paths plus a chosen folder make a working agent."""
    import shutil

    _program(home / ".opencode/bin/opencode")
    item = _discover(home)["opencode"]
    config_dir = tmp_path / "config"
    shutil.copytree(ROOT / "examples" / "reference", config_dir)
    values = {**item.recommended.preset_values(item.preset, home), "workspace": str(tmp_path)}
    apply_agent_preset(config_dir, item.preset, values)
    config = load_app_config(config_dir)
    assert str(config.services["opencode"].executable).endswith(".opencode/bin/opencode")
    assert config.harnesses["opencode"].uses_local_model is False


# --- Agents already set up ----------------------------------------------------------


def _service(executable: Path) -> ProcessServiceConfig:
    return ProcessServiceConfig(id="opencode", display_name="OpenCode", executable=executable, cwd=Path("/"))


def test_an_agent_already_in_the_configuration_is_reported_as_set_up(home: Path):
    program = _program(home / "tools/opencode")
    item = _discover(home, {"opencode": _service(program)})["opencode"]
    assert item.state == CONFIGURED
    assert item.installs[0].source == SOURCE_CONFIGURED and item.installs[0].usable


def test_a_configured_agent_whose_program_has_gone_is_still_explained(home: Path):
    item = _discover(home, {"opencode": _service(home / "gone/opencode")})["opencode"]
    assert item.state == CONFIGURED
    assert "does not exist" in item.installs[0].problems[0]
    assert item.recommended is None


def test_finding_installs_needs_an_agent_preset():
    with pytest.raises(ValueError, match="does not describe an agent"):
        find_agent_installs(load_preset("comfyui"))


# --- Command-line report -------------------------------------------------------------


def test_report_lists_each_state_in_plain_words(home: Path):
    _program(home / ".opencode/bin/opencode")
    lines = format_agent_discovery(discover_agents({}, home=home, path_env=""), home)
    text = "\n".join(lines)
    assert "OpenCode: found" in text and "~/.opencode/bin/opencode" in text
    assert "DeepSeek Harness: not installed" in text
    assert "To install: npm install --prefix" in text
