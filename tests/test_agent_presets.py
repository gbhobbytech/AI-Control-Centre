"""Agent presets: describing, rendering and applying a local agent tool."""

from __future__ import annotations

import shutil
import tomllib
from pathlib import Path

import pytest

from ai_control_centre.config import load_app_config, load_services
from ai_control_centre.domain import ProcessServiceConfig, TerminalServiceConfig
from ai_control_centre.preferences import write_toml_atomic
from ai_control_centre.presets import (
    LAUNCH_STYLES,
    PresetError,
    agent_harness_for,
    apply_agent_preset,
    list_agent_presets,
    list_presets,
    load_preset,
    parse_preset,
)

ROOT = Path(__file__).resolve().parents[1]

DEEPSEEK = {"executable": "/opt/dsh/bin/dsh", "workspace": "/work/agent"}
OPENCODE = {"executable": "/opt/opencode/bin/opencode", "workspace": "/work/code"}


def _service(tmp_path: Path, service_id: str, table: dict):
    path = tmp_path / "services.toml"
    path.unlink(missing_ok=True)
    stub_llm = {"display_name": "LLM", "type": "process", "executable": "/bin/true", "cwd": "/"}
    write_toml_atomic(path, {"services": {"llama": stub_llm, service_id: table}})
    return load_services(path)[service_id]


def _config_dir(tmp_path: Path) -> Path:
    target = tmp_path / "config"
    shutil.copytree(ROOT / "examples" / "reference", target)
    return target


# --- The bundled presets ------------------------------------------------------


def test_agent_presets_are_listed_and_service_presets_are_not_agents():
    agents = list_agent_presets()
    assert {"deepseek-harness", "opencode"} <= set(agents)
    assert not list_presets()["llama-cpp"].is_agent
    assert not list_presets()["comfyui"].is_agent


def test_deepseek_preset_is_a_browser_agent_using_the_local_model(tmp_path: Path):
    preset = load_preset("deepseek-harness")
    assert preset.agent.launch == "browser" and preset.agent.uses_local_model is True
    service = _service(tmp_path, "deepseek_harness", preset.render(DEEPSEEK))
    assert isinstance(service, ProcessServiceConfig)
    assert service.dependencies == ("llama",)
    assert service.open_url == "http://127.0.0.1:3080"
    assert service.args[-2:] == ("--port", "3080")
    assert service.environment["PATH"].startswith("/usr/local/bin:")
    # The login page answers 401 while it waits for a token; that means ready.
    assert service.health is not None and service.health.expected_status == 401
    assert service.health.url == "http://127.0.0.1:3080/"
    assert service.gpu is False


def test_deepseek_preset_values_can_be_changed(tmp_path: Path):
    preset = load_preset("deepseek-harness")
    values = {**DEEPSEEK, "port": "4000", "llm_service": "main_llm", "node_bin_dir": "/home/me/node/bin"}
    rendered = preset.render(values)
    assert rendered["dependencies"] == ["main_llm"]
    assert rendered["open_url"] == "http://127.0.0.1:4000"
    assert rendered["environment"]["PATH"].startswith("/home/me/node/bin:")


def test_opencode_preset_is_a_terminal_agent_with_its_own_provider(tmp_path: Path):
    preset = load_preset("opencode")
    assert preset.agent.launch == "terminal" and preset.agent.uses_local_model is False
    service = _service(tmp_path, "opencode", preset.render(OPENCODE))
    assert isinstance(service, TerminalServiceConfig)
    assert service.executable == Path("/opt/opencode/bin/opencode")
    assert service.cwd == Path("/work/code")
    assert service.dependencies == ()  # nothing needs the local model
    assert service.uses_model is False


def test_harness_follows_the_launch_style_and_model_use():
    deepseek = agent_harness_for(load_preset("deepseek-harness"))
    assert deepseek.services == ("deepseek_harness",)
    assert deepseek.open_service == "deepseek_harness"  # opens in the browser
    assert deepseek.uses_local_model is True
    opencode = agent_harness_for(load_preset("opencode"))
    assert opencode.open_service is None  # the terminal window is the interface
    assert opencode.uses_local_model is False


def test_service_presets_cannot_produce_a_harness():
    with pytest.raises(PresetError, match="does not describe an agent"):
        agent_harness_for(load_preset("comfyui"))


def test_agent_presets_stay_local_and_hold_no_credentials():
    """Control Centre does not manage cloud access, so presets must not carry any."""
    forbidden = ("key", "secret", "token", "password", "credential", "provider", "api")
    for preset_id, preset in list_agent_presets().items():
        service = preset.service

        def walk(table, path=""):
            for name, value in table.items():
                lowered = name.lower()
                assert not any(word in lowered for word in forbidden), f"{preset_id}: {path}{name}"
                if isinstance(value, dict):
                    walk(value, f"{path}{name}.")

        walk(service)
        for name in preset.variables:
            assert not any(word in name.lower() for word in forbidden), f"{preset_id}: variable {name}"
        for url in (service.get("open_url"), service.get("health", {}).get("url")):
            if url:
                assert url.startswith("http://127.0.0.1:"), f"{preset_id}: {url}"


def test_agent_presets_explain_how_to_find_and_install_them():
    for preset_id, preset in list_agent_presets().items():
        agent = preset.agent
        assert agent.executable_names, preset_id
        assert agent.install_command and agent.install_hint and agent.summary, preset_id
        assert agent.warnings, preset_id
        assert agent.launch in LAUNCH_STYLES


# --- Definitions are validated -------------------------------------------------


def _definition(agent: dict | None, service: dict | None = None) -> dict:
    data = {
        "preset": {"id": "x", "display_name": "X", "service_id": "x", "version": 1},
        "service": service or {"type": "process", "executable": "/bin/x", "open_url": "http://127.0.0.1:1"},
    }
    if agent is not None:
        data["agent"] = agent
    return data


def test_invalid_agent_definitions_are_rejected():
    ok = {"launch": "browser", "uses_local_model": True}
    assert parse_preset(_definition(ok), "x.toml").is_agent

    with pytest.raises(PresetError, match="'launch' must be one of"):
        parse_preset(_definition({**ok, "launch": "window"}), "x.toml")
    with pytest.raises(PresetError, match="uses_local_model"):
        parse_preset(_definition({"launch": "browser"}), "x.toml")
    with pytest.raises(PresetError, match="uses_local_model"):
        parse_preset(_definition({**ok, "uses_local_model": "yes"}), "x.toml")
    with pytest.raises(PresetError, match="terminal agent needs a service of type 'terminal'"):
        parse_preset(_definition({**ok, "launch": "terminal"}), "x.toml")
    with pytest.raises(PresetError, match="needs an open_url"):
        parse_preset(_definition(ok, {"type": "process", "executable": "/bin/x"}), "x.toml")
    with pytest.raises(PresetError, match="executable_names"):
        parse_preset(_definition({**ok, "executable_names": "dsh"}), "x.toml")
    with pytest.raises(PresetError, match="single line"):
        parse_preset(_definition({**ok, "install_command": "a\nb"}), "x.toml")


def test_background_agent_needs_no_page_or_terminal():
    preset = parse_preset(
        _definition({"launch": "background", "uses_local_model": False}, {"type": "process", "executable": "/bin/x"}),
        "x.toml",
    )
    assert agent_harness_for(preset).open_service is None


# --- Applying an agent preset ----------------------------------------------------


def test_applying_adds_service_and_harness_and_keeps_existing_text(tmp_path: Path):
    target = _config_dir(tmp_path)
    services_before = (target / "services.toml").read_text(encoding="utf-8")
    profiles_before = (target / "profiles.toml").read_text(encoding="utf-8")

    result = apply_agent_preset(target, load_preset("deepseek-harness"), DEEPSEEK)

    assert result.service.action == "add" and result.harness_added
    assert (target / "services.toml").read_text(encoding="utf-8").startswith(services_before)
    profiles_after = (target / "profiles.toml").read_text(encoding="utf-8")
    assert profiles_after.startswith(profiles_before)
    assert "# Added by AI Control Centre from the DeepSeek Harness preset" in profiles_after
    config = load_app_config(target)
    harness = config.harnesses["deepseek_harness"]
    assert harness.services == ("deepseek_harness",) and harness.open_service == "deepseek_harness"
    assert harness.uses_local_model is True
    assert "computer_dmz" in config.services  # existing services are still there
    # Adding an agent does not choose it for the Agent task.
    assert config.profiles["agent"].harness == tomllib.loads(profiles_before)["profiles"]["agent"].get("harness")


def test_applying_a_terminal_agent_records_that_it_has_no_local_model(tmp_path: Path):
    target = _config_dir(tmp_path)
    apply_agent_preset(target, load_preset("opencode"), OPENCODE)
    config = load_app_config(target)
    assert isinstance(config.services["opencode"], TerminalServiceConfig)
    harness = config.harnesses["opencode"]
    assert harness.uses_local_model is False and harness.open_service is None


def test_applying_twice_changes_nothing_the_second_time(tmp_path: Path):
    target = _config_dir(tmp_path)
    apply_agent_preset(target, load_preset("opencode"), OPENCODE)
    snapshot = {name: (target / name).read_bytes() for name in ("services.toml", "profiles.toml")}

    again = apply_agent_preset(target, load_preset("opencode"), OPENCODE)

    assert again.service.action == "keep" and again.harness_added is False
    assert {name: (target / name).read_bytes() for name in snapshot} == snapshot


def test_an_existing_harness_with_the_same_id_is_never_replaced(tmp_path: Path):
    target = _config_dir(tmp_path)
    apply_agent_preset(target, load_preset("opencode"), OPENCODE)
    profiles = target / "profiles.toml"
    profiles.write_text(
        profiles.read_text(encoding="utf-8").replace('display_name = "OpenCode"', 'display_name = "My OpenCode"'),
        encoding="utf-8",
    )
    apply_agent_preset(target, load_preset("opencode"), OPENCODE)
    assert load_app_config(target).harnesses["opencode"].display_name == "My OpenCode"


def test_missing_local_llm_service_leaves_both_files_unchanged(tmp_path: Path):
    target = _config_dir(tmp_path)
    snapshot = {name: (target / name).read_bytes() for name in ("services.toml", "profiles.toml")}
    with pytest.raises(PresetError):
        apply_agent_preset(target, load_preset("deepseek-harness"), {**DEEPSEEK, "llm_service": "no_such_llm"})
    assert {name: (target / name).read_bytes() for name in snapshot} == snapshot


def test_unreadable_profiles_file_stops_before_services_are_changed(tmp_path: Path):
    target = _config_dir(tmp_path)
    (target / "profiles.toml").write_text("[profiles\nbroken", encoding="utf-8")
    services_before = (target / "services.toml").read_bytes()
    with pytest.raises(PresetError, match="profiles.toml is not valid TOML"):
        apply_agent_preset(target, load_preset("opencode"), OPENCODE)
    assert (target / "services.toml").read_bytes() == services_before


def test_applying_creates_profiles_file_when_there_is_none(tmp_path: Path):
    target = _config_dir(tmp_path)
    (target / "profiles.toml").unlink()
    apply_agent_preset(target, load_preset("opencode"), OPENCODE)
    from ai_control_centre.config import load_harnesses

    harnesses = load_harnesses(target / "profiles.toml", load_services(target / "services.toml"))
    assert set(harnesses) == {"opencode"}
