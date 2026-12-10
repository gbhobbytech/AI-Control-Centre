"""Agent harnesses that manage their own model (uses_local_model = false)."""

from __future__ import annotations

import socket
import sys
import tomllib
from dataclasses import replace
from pathlib import Path

import pytest

from ai_control_centre.config import (
    AppConfig,
    ConfigError,
    Settings,
    environment_services,
    load_harnesses,
    profile_base_services,
)
from ai_control_centre.domain import (
    HarnessConfig,
    HealthCheckConfig,
    ProcessServiceConfig,
    ProfileConfig,
    ServiceState,
    TASK_IDS,
)
from ai_control_centre.environments import Availability, evaluate_profile, profile_requires_model
from ai_control_centre.manager import ServiceManager
from ai_control_centre.preferences import write_toml_atomic
from ai_control_centre.setup_flow import SetupDraft


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _llama() -> ProcessServiceConfig:
    return ProcessServiceConfig(
        id="llama", display_name="llama.cpp", executable=Path(sys.executable),
        args=("-m", "{model.path}"), cwd=Path("/"),
    )


def _agent_service() -> ProcessServiceConfig:
    return ProcessServiceConfig(
        id="agent_tool", display_name="Agent tool", executable=Path(sys.executable),
        args=("tool.py",), cwd=Path("/"),
    )


def _profiles_toml(tmp_path: Path, harness_table: dict) -> Path:
    path = tmp_path / "profiles.toml"
    write_toml_atomic(path, {"harnesses": {"h": {"display_name": "H", "services": ["agent_tool"], **harness_table}}})
    return path


# --- Configuration -----------------------------------------------------------


def test_harness_uses_local_model_by_default(tmp_path: Path):
    harnesses = load_harnesses(_profiles_toml(tmp_path, {}), {"agent_tool": _agent_service()})
    assert harnesses["h"].uses_local_model is True


def test_harness_can_opt_out_of_local_model(tmp_path: Path):
    path = _profiles_toml(tmp_path, {"uses_local_model": False})
    harnesses = load_harnesses(path, {"agent_tool": _agent_service()})
    assert harnesses["h"].uses_local_model is False


def test_uses_local_model_must_be_a_boolean(tmp_path: Path):
    path = _profiles_toml(tmp_path, {"uses_local_model": "no"})
    with pytest.raises(ConfigError, match="uses_local_model"):
        load_harnesses(path, {"agent_tool": _agent_service()})


def test_saved_harness_keeps_flag_and_omits_default(tmp_path: Path):
    from ai_control_centre.preferences import save_preferences

    # save_preferences needs a full configuration; assert on the written table
    # through the same code path the wizard uses.
    config_dir = tmp_path
    write_toml_atomic(config_dir / "settings.toml", {})
    write_toml_atomic(config_dir / "profiles.toml", {"profiles": {"agent": {"display_name": "Agent", "services": ["llama"]}}})
    save_preferences(
        config_dir,
        model_roots=(),
        task_models={},
        agent_harness="own",
        agent_base_services=("llama",),
        harnesses={
            "own": HarnessConfig("own", "Own provider", ("agent_tool",), uses_local_model=False),
            "local": HarnessConfig("local", "Local", ("agent_tool",)),
        },
        prompt_model=None,
        prompt_enabled=False,
        prompt_auto_lightest=True,
        prompt_processing_mode="auto",
        prompt_keep_loaded=True,
        prompt_gpu_layers=None,
        prompt_context_length=4096,
        prompt_port=8081,
        prompt_startup_timeout=60,
        prompt_cache_type_k="q8_0",
        prompt_cache_type_v="q8_0",
    )
    saved = tomllib.loads((config_dir / "profiles.toml").read_text(encoding="utf-8"))
    assert saved["harnesses"]["own"]["uses_local_model"] is False
    assert "uses_local_model" not in saved["harnesses"]["local"]
    assert saved["profiles"]["agent"]["services"] == ["llama"]  # kept for switching back


# --- Which services start ----------------------------------------------------


def test_base_services_are_skipped_for_a_harness_without_a_local_model():
    profile = ProfileConfig("agent", "Agent", ("llama",), harness="own")
    own = {"own": HarnessConfig("own", "Own", ("agent_tool",), uses_local_model=False)}
    local = {"own": HarnessConfig("own", "Own", ("agent_tool",))}
    assert profile_base_services(profile, own) == ()
    assert profile_base_services(profile, local) == ("llama",)
    assert profile_base_services(profile, {}) == ("llama",)
    services = {"llama": _llama(), "agent_tool": _agent_service()}
    assert environment_services(profile, services, own) == {"agent_tool"}
    assert environment_services(profile, services, local) == {"llama", "agent_tool"}


def _config(harness: HarnessConfig, *, agent_model: str | None = None) -> AppConfig:
    settings = replace(
        Settings(log_dir=Path("/tmp/logs"), runtime_dir=Path("/tmp/run")),
        environments={t: t == "agent" for t in TASK_IDS},
        environments_explicit=True,
    )
    return AppConfig(
        settings=settings,
        services={"llama": _llama(), "agent_tool": _agent_service()},
        profiles={"agent": ProfileConfig("agent", "Agent", ("llama",), None, agent_model, harness.id)},
        harnesses={harness.id: harness},
        models={},
    )


def test_agent_without_local_model_needs_no_model_to_be_available():
    own = HarnessConfig("own", "Own", ("agent_tool",), "agent_tool", uses_local_model=False)
    config = _config(own, agent_model=None)
    assert not profile_requires_model(config, config.profiles["agent"])
    assert evaluate_profile(config, "agent").availability is Availability.READY


def test_agent_with_local_model_still_needs_one():
    local = HarnessConfig("local", "Local", ("agent_tool",), "agent_tool")
    config = _config(local, agent_model=None)
    assert evaluate_profile(config, "agent").availability is Availability.NO_MODEL_SELECTED


def test_manager_starts_only_harness_services_without_local_model(tmp_path: Path):
    port = _free_port()
    llama = replace(_llama(), args=("-c", "raise SystemExit('llama must not start')"))
    tool = ProcessServiceConfig(
        id="agent_tool", display_name="Agent tool", executable=Path(sys.executable),
        args=("-m", "http.server", str(port), "--bind", "127.0.0.1"), cwd=tmp_path,
        health=HealthCheckConfig(url=f"http://127.0.0.1:{port}/", startup_timeout=5, retry_interval=0.05, request_timeout=0.2),
        stop_timeout=2,
    )
    own = HarnessConfig("own", "Own", ("agent_tool",), uses_local_model=False)
    config = AppConfig(
        settings=Settings(log_dir=tmp_path / "logs", runtime_dir=tmp_path / "runtime"),
        services={"llama": llama, "agent_tool": tool},
        profiles={"agent": ProfileConfig("agent", "Agent", ("llama",), harness="own")},
        harnesses={"own": own},
    )
    manager = ServiceManager(config)
    try:
        results = manager.start_profile("agent", open_interface=False)
        assert [service_id for service_id, _ in results] == ["agent_tool"]
        assert results[0][1].state == ServiceState.READY
        assert manager.get("llama").status().state == ServiceState.STOPPED
    finally:
        manager.stop_all()


# --- Setup Wizard draft ------------------------------------------------------


def _draft(harness: HarnessConfig | None) -> SetupDraft:
    return SetupDraft(
        environments={"coding": True, "chat": False, "agent": True, "image": False},
        llama=None, comfyui=None, comfyui_port=8188, model_roots=[], task_models={},
        agent_harness=harness.id if harness else None,
        harnesses={harness.id: harness} if harness else {},
        agent_base_services=(), prompt=None,
    )


def test_draft_only_skips_agent_model_for_a_harness_without_local_model():
    own = HarnessConfig("own", "Own", ("agent_tool",), uses_local_model=False)
    local = HarnessConfig("local", "Local", ("agent_tool",))
    assert _draft(own).task_needs_model("agent") is False
    assert _draft(own).task_needs_model("coding") is True
    assert _draft(local).task_needs_model("agent") is True
    assert _draft(None).task_needs_model("agent") is True
