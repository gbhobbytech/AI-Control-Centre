"""The "Add an Agent" logic: choices, details, building and trying an agent."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

from ai_control_centre import agent_discovery
from ai_control_centre.agent_flow import (
    CUSTOM,
    AddAgentSession,
    AgentFlowError,
    PendingAgent,
    apply_pending_agents,
    local_llm_service_id,
)
from ai_control_centre.agent_discovery import CONFIGURED, FOUND, NOT_INSTALLED, PROBLEM
from ai_control_centre.agent_trial import TrialResult, run_agent_trial
from ai_control_centre.config import load_app_config
from ai_control_centre.domain import HarnessConfig, ProcessServiceConfig, TerminalServiceConfig

ROOT = Path(__file__).resolve().parents[1]
ELF = b"\x7fELF\x02\x01\x01"


def _program(path: Path, header: bytes = ELF) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + b"\0" * 32)
    path.chmod(0o755)
    return path


@pytest.fixture
def home(tmp_path: Path, monkeypatch) -> Path:
    monkeypatch.setattr(agent_discovery, "RUNTIME_FOLDERS", ("~/.local/bin", "~/.nvm/versions/node/*/bin"))
    folder = tmp_path / "home"
    (folder / "work").mkdir(parents=True)
    return folder


LLAMA = ProcessServiceConfig(
    id="llama", display_name="llama.cpp", executable=Path("/bin/true"), args=("-m", "{model.path}"), cwd=Path("/")
)
HELPER = ProcessServiceConfig(
    id="prompt_helper", display_name="Helper", executable=Path("/bin/true"), args=("-m", "{model.path}"), cwd=Path("/")
)


def _session(home: Path, services=None, harnesses=None, **kwargs) -> AddAgentSession:
    services = {"llama": LLAMA} if services is None else services
    return AddAgentSession(services, harnesses or {}, home=home, path_env="", **kwargs)


# --- Choices -----------------------------------------------------------------------


def test_choices_put_installed_agents_first_and_something_else_last(home: Path):
    _program(home / ".opencode/bin/opencode")
    choices = _session(home).choices()
    assert [c.title for c in choices] == ["OpenCode", "DeepSeek Harness", "Something else…"]
    assert [c.state for c in choices] == [FOUND, NOT_INSTALLED, CUSTOM]
    assert choices[0].detail == "Found at ~/.opencode/bin/opencode" and choices[0].can_continue
    assert not choices[1].can_continue and choices[1].detail == "Not installed yet."
    assert choices[2].key == CUSTOM and choices[2].can_continue


def test_a_found_but_unusable_agent_says_why(home: Path):
    path = _program(home / ".opencode/bin/opencode")
    path.chmod(0o644)
    choice = _session(home).choice("opencode")
    assert choice.state == PROBLEM and "not executable" in choice.detail and not choice.can_continue


def test_checking_again_notices_a_new_install(home: Path):
    session = _session(home)
    assert session.choice("opencode").state == NOT_INSTALLED
    _program(home / ".opencode/bin/opencode")
    session.refresh()
    assert session.choice("opencode").state == FOUND


def test_an_agent_already_set_up_can_be_chosen_from_the_list(home: Path):
    service = ProcessServiceConfig(id="opencode", display_name="OpenCode", executable=Path("/bin/true"), args=(), cwd=Path("/"))
    harness = HarnessConfig("opencode", "OpenCode", ("opencode",), uses_local_model=False)
    session = _session(home, {"llama": LLAMA, "opencode": service}, {"opencode": harness})
    assert session.choice("opencode").state == CONFIGURED
    assert session.existing_harness("opencode") == "opencode"
    assert session.configured_harness("opencode") is harness


def test_a_set_up_agent_without_a_harness_gets_one(home: Path):
    service = ProcessServiceConfig(id="opencode", display_name="OpenCode", executable=Path("/bin/true"), args=(), cwd=Path("/"))
    session = _session(home, {"llama": LLAMA, "opencode": service})
    assert session.existing_harness("opencode") is None
    assert session.configured_harness("opencode").uses_local_model is False


def test_the_local_model_service_is_found_but_not_the_prompt_helper():
    services = {"prompt_helper": HELPER, "llama": LLAMA}
    assert local_llm_service_id(services, "prompt_helper") == "llama"
    assert local_llm_service_id({}, None) is None


# --- Details for an agent that was found ----------------------------------------------


def test_a_found_agent_only_needs_a_working_folder(home: Path):
    _program(home / ".opencode/bin/opencode")
    session = _session(home)
    session.select("opencode")
    assert session.issues() == ["Choose the folder the agent should work in."]
    session.workspace = str(home / "nope")
    assert "does not exist" in session.issues()[0]
    session.workspace = str(home / "work")
    assert session.issues() == []


def test_building_a_found_agent_uses_discovered_values(home: Path):
    _program(home / ".opencode/bin/opencode")
    session = _session(home)
    session.select("opencode")
    session.workspace = str(home / "work")
    pending = session.build()
    assert pending.service_id == "opencode"
    assert pending.values == {"executable": "~/.opencode/bin/opencode", "workspace": portable(home / "work", home)}
    assert pending.harness.uses_local_model is False and pending.harness.open_service is None
    assert pending.display_name == "OpenCode"


def portable(path: Path, home: Path) -> str:
    return f"~/{path.relative_to(home)}"


def test_an_agent_that_uses_the_local_model_needs_one_to_exist(home: Path):
    _program(home / "ai/apps/deepseek-harness/node_modules/.bin/dsh", b"#!/usr/bin/env node\n")
    _program(home / ".local/bin/node", b"#!/bin/sh\n")
    without_llm = _session(home, services={})
    without_llm.select("deepseek-harness")
    without_llm.workspace = str(home / "work")
    assert any("no llama.cpp server" in issue for issue in without_llm.issues())

    session = _session(home)
    session.select("deepseek-harness")
    session.workspace = str(home / "work")
    assert session.issues() == []
    pending = session.build()
    assert pending.values["llm_service"] == "llama"
    assert pending.values["node_bin_dir"] == "~/.local/bin"
    assert pending.harness.open_service == "deepseek_harness" and pending.harness.uses_local_model


def test_an_agent_that_is_not_installed_cannot_be_built(home: Path):
    session = _session(home)
    session.select("opencode")
    session.workspace = str(home / "work")
    assert session.issues() == ["Not installed yet."]
    with pytest.raises(AgentFlowError, match="Not installed yet"):
        session.build()


def test_nothing_chosen_is_explained(home: Path):
    with pytest.raises(AgentFlowError, match="Choose an agent first"):
        _session(home).issues()


def test_an_agent_already_waiting_to_be_saved_is_not_offered_twice(home: Path):
    _program(home / ".opencode/bin/opencode")
    session = _session(home)
    session.select("opencode")
    session.workspace = str(home / "work")
    pending = session.build()
    again = _session(home, pending=[pending], harnesses={"opencode": pending.harness})
    assert again.choice("opencode").state == CONFIGURED


# --- "Something else" ------------------------------------------------------------------


def _custom(home: Path, **changes) -> AddAgentSession:
    session = _session(home)
    session.select(CUSTOM)
    program = _program(home / "bin/mytool")
    session.custom.name = "My Tool"
    session.custom.program = str(program)
    session.custom.workspace = str(home / "work")
    for key, value in changes.items():
        setattr(session.custom, key, value)
    return session


def test_something_else_lists_everything_that_is_missing(home: Path):
    session = _session(home)
    session.select(CUSTOM)
    issues = session.issues()
    assert "Give the agent a name." in issues
    assert "Choose the agent's program." in issues
    assert "Choose the folder the agent should work in." in issues


def test_a_terminal_tool_becomes_a_terminal_service(home: Path):
    session = _custom(home, launch="terminal", arguments="--flag 'two words'", uses_local_model=False)
    pending = session.build()
    assert pending.service_id == "my_tool"
    service, launch = session.trial_inputs()
    assert isinstance(service, TerminalServiceConfig) and launch == "terminal"
    assert service.args == ("--flag", "two words")
    assert pending.harness.open_service is None and pending.harness.uses_local_model is False
    assert pending.preset.service["type"] == "terminal"
    assert "dependencies" not in pending.preset.service


def test_using_the_local_model_adds_the_dependency_but_a_trial_ignores_it(home: Path):
    session = _custom(home, launch="background", uses_local_model=True)
    pending = session.build()
    assert pending.preset.render(pending.values)["dependencies"] == ["llama"]
    service, launch = session.trial_inputs()
    assert launch == "background" and service.dependencies == ()


def test_custom_agents_reject_unreadable_options_and_ports(home: Path):
    assert any("could not be read" in i for i in _custom(home, arguments="'unclosed").issues())
    assert any("cannot contain" in i for i in _custom(home, arguments="--x {preset.port}").issues())
    assert any("port must be" in i for i in _custom(home, launch="browser", port="70000").issues())


def test_a_custom_agent_that_uses_the_local_model_needs_one_to_exist(home: Path):
    session = AddAgentSession({}, {}, home=home, path_env="")
    session.select(CUSTOM)
    session.custom.name = "My Tool"
    session.custom.program = str(_program(home / "bin/mytool"))
    session.custom.workspace = str(home / "work")
    assert any("no llama.cpp server" in issue for issue in session.issues())
    session.custom.uses_local_model = False
    assert session.issues() == []


def test_a_missing_program_runtime_is_reported_for_custom_tools(home: Path):
    script = _program(home / "bin/nodetool", b"#!/usr/bin/env node\n")
    session = _custom(home, program=str(script))
    assert any("needs node" in issue for issue in session.issues())


def test_ids_never_clash_with_existing_services(home: Path):
    session = _custom(home, name="llama", uses_local_model=False)
    assert session.build().service_id == "llama_2"


def test_a_web_tool_learns_its_page_from_the_trial(home: Path):
    session = _custom(home, launch="browser", uses_local_model=False)
    assert session.issues() == ["Try the agent first so its web address can be found, or enter its port."]
    with pytest.raises(AgentFlowError):
        session.build()
    service, launch = session.trial_inputs()  # a trial does not need the address
    assert launch == "browser" and service.open_url is None and service.health is None

    session.record_trial(TrialResult(True, "ok", address="http://127.0.0.1:3080", status_code=401))

    pending = session.build()
    rendered = pending.preset.render(pending.values)
    assert rendered["open_url"] == "http://127.0.0.1:3080"
    assert rendered["health"]["expected_status"] == 401
    assert pending.harness.open_service == "my_tool"


def test_a_failed_trial_teaches_nothing(home: Path):
    session = _custom(home, launch="browser", uses_local_model=False)
    session.record_trial(TrialResult(False, "no", address="http://127.0.0.1:3080", status_code=200))
    assert session.custom.port == ""
    _custom(home, launch="terminal").record_trial(TrialResult(True, "ok", address="http://127.0.0.1:1"))


def test_a_custom_agent_can_be_tried_for_real(home: Path):
    session = _session(home)
    session.select(CUSTOM)
    session.custom.name = "Sleeper"
    session.custom.program = sys.executable
    session.custom.arguments = "-c 'import time; time.sleep(30)'"
    session.custom.workspace = str(home / "work")
    session.custom.launch = "background"
    session.custom.uses_local_model = False
    service, launch = session.trial_inputs()
    result = run_agent_trial(service, launch, work_dir=home.parent / "trial", settle=0.3)
    assert result.ok and result.stop_problem is None


# --- Saving ------------------------------------------------------------------------------


def test_pending_agents_are_written_only_when_applied(home: Path, tmp_path: Path):
    _program(home / ".opencode/bin/opencode")
    session = _session(home)
    session.select("opencode")
    session.workspace = str(home / "work")
    pending = session.build()

    config_dir = tmp_path / "config"
    shutil.copytree(ROOT / "examples" / "reference", config_dir)
    before = (config_dir / "services.toml").read_bytes()
    assert "opencode" not in load_app_config(config_dir).services  # nothing written yet

    apply_pending_agents(config_dir, [pending])

    assert (config_dir / "services.toml").read_bytes().startswith(before)
    config = load_app_config(config_dir)
    assert isinstance(config.services["opencode"], TerminalServiceConfig)
    # Applying again leaves the file exactly as it is.
    snapshot = (config_dir / "services.toml").read_bytes()
    apply_pending_agents(config_dir, [pending])
    assert (config_dir / "services.toml").read_bytes() == snapshot
    assert isinstance(pending, PendingAgent)
