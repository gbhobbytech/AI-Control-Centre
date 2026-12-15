"""v1.3 multiple llama.cpp installations ("inference engines")."""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import pytest

from ai_control_centre.config import AppConfig, ConfigError, Settings, load_app_config, load_settings
from ai_control_centre.discovery import find_llama_cpp
from ai_control_centre.domain import (
    EngineConfig,
    HealthCheckConfig,
    ModelConfig,
    ProcessServiceConfig,
    ProfileConfig,
    ServiceState,
)
from ai_control_centre.engines import (
    EngineError,
    clear_capability_cache,
    engine_capabilities,
    new_engine_id,
    resolve_engine,
)
from ai_control_centre.environments import Availability, evaluate_profile
from ai_control_centre.manager import ModelChangeError, ServiceManager
from ai_control_centre.preferences import save_engine, write_toml_atomic
from ai_control_centre.runtime import proc_cmdline

sys.path.insert(0, str(Path(__file__).parent))
import fake_llama_server  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.fixture(autouse=True)
def _fresh_capabilities():
    clear_capability_cache()
    yield
    clear_capability_cache()


def _elf(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x7fELF" + b"\0" * 32)
    path.chmod(0o755)
    return path


# --- Configuration -----------------------------------------------------------


def _settings_file(tmp_path: Path, engines: dict | None = None) -> Path:
    data = {"paths": {"log_dir": str(tmp_path / "logs"), "runtime_dir": str(tmp_path / "run")}}
    if engines is not None:
        data["engines"] = engines
    write_toml_atomic(tmp_path / "settings.toml", data)
    return tmp_path / "settings.toml"


def test_single_engine_configuration_has_no_engines(tmp_path):
    assert load_settings(_settings_file(tmp_path)).engines == {}


def test_engines_load_with_derived_working_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    settings = load_settings(_settings_file(tmp_path, {
        "qwen4": {"display_name": "llama.cpp-qwen4", "executable": "~/apps/llama.cpp-qwen4/build/bin/llama-server"},
        "custom": {"executable": "/opt/x/llama-server", "cwd": "/opt"},
    }))
    qwen4 = settings.engines["qwen4"]
    assert qwen4.executable == tmp_path / "apps/llama.cpp-qwen4/build/bin/llama-server"
    assert qwen4.cwd == tmp_path / "apps/llama.cpp-qwen4"
    assert settings.engines["custom"].cwd == Path("/opt") and settings.engines["custom"].display_name == "custom"


@pytest.mark.parametrize("engines", [{"default": {"executable": "/x"}}, {"bad": "text"}, {"noexe": {"display_name": "x"}}])
def test_invalid_engines_are_rejected(tmp_path, engines):
    with pytest.raises(ConfigError):
        load_settings(_settings_file(tmp_path, engines))


def test_save_engine_keeps_other_settings(tmp_path):
    path = _settings_file(tmp_path)
    save_engine(tmp_path, EngineConfig("qwen4", "llama.cpp-qwen4", Path("/a/llama-server"), Path("/a")))
    settings = load_settings(path)
    assert settings.engines["qwen4"].executable == Path("/a/llama-server")
    assert settings.log_dir == tmp_path / "logs"


def test_engine_ids_come_from_the_installation_folder():
    existing = {"llama_cpp_qwen4": None}
    program = Path("/home/u/ai/apps/llama.cpp-qwen4/build/bin/llama-server")
    assert new_engine_id(program, {}) == "llama_cpp_qwen4"
    assert new_engine_id(program, existing) == "llama_cpp_qwen4_2"


def test_models_inherit_the_default_engine_or_override_it(tmp_path):
    service = ProcessServiceConfig(id="llama", display_name="llama.cpp", executable=Path("/a/llama-server"), cwd=Path("/a"))
    engines = {"qwen4": EngineConfig("qwen4", "llama.cpp-qwen4", Path("/b/llama-server"), Path("/b"))}
    model = ModelConfig(id="m", display_name="M", path=tmp_path / "m.gguf")
    assert resolve_engine(service, model, engines).executable == Path("/a/llama-server")
    assert resolve_engine(service, replace(model, engine="default"), engines).executable == Path("/a/llama-server")
    assert resolve_engine(service, replace(model, engine="qwen4"), engines).executable == Path("/b/llama-server")
    with pytest.raises(EngineError, match="'missing', which is not configured"):
        resolve_engine(service, replace(model, engine="missing"), engines)


# --- Discovery -----------------------------------------------------------------


def test_side_by_side_installations_are_all_discovered(tmp_path):
    original = _elf(tmp_path / "ai/apps/llama.cpp/build/bin/llama-server")
    newer = _elf(tmp_path / "ai/apps/llama.cpp-qwen4/build/bin/llama-server")
    _elf(tmp_path / "ai/apps/not-llama/build/bin/llama-server")
    found = find_llama_cpp(home=tmp_path, path_env="")
    assert [item.path for item in found] == [original, newer]
    assert found[0].recommended and not found[1].recommended
    assert found[1].cwd == tmp_path / "ai/apps/llama.cpp-qwen4"


def test_configured_engines_are_reported_first_even_when_missing(tmp_path):
    from ai_control_centre.discovery import discover_installations

    _elf(tmp_path / "ai/apps/llama.cpp/build/bin/llama-server")
    gone = EngineConfig("old", "old", tmp_path / "gone/llama-server", tmp_path / "gone")
    report = discover_installations({}, home=tmp_path, path_env="", engines={"old": gone})
    assert report.llama_cpp[0].path == gone.executable and not report.llama_cpp[0].usable


# --- Capabilities --------------------------------------------------------------


def test_capabilities_are_read_from_help_and_cached(tmp_path):
    program = fake_llama_server.install(tmp_path / "llama.cpp", "new")
    engine = EngineConfig("x", "llama.cpp", program, program.parent)
    first = engine_capabilities(engine)
    assert first.known and first.supports("--fit") and first.supports("--mmproj") and first.version
    program_text = program.read_text()
    program.write_text(program_text)  # same size: still the cached answer
    assert engine_capabilities(engine).flags == first.flags


def test_unreadable_program_has_unknown_capabilities(tmp_path):
    engine = EngineConfig("x", "x", tmp_path / "missing", tmp_path)
    capabilities = engine_capabilities(engine)
    assert not capabilities.known and capabilities.supports("--anything")


# --- Lifecycle with two installations -----------------------------------------


def _manager(tmp_path: Path, *, new_variant="new", other_variant="new", models=None, engines=None):
    default_program = fake_llama_server.install(tmp_path / "llama.cpp", new_variant)
    other_program = fake_llama_server.install(tmp_path / "llama.cpp-qwen4", other_variant)
    port = _free_port()
    llama = ProcessServiceConfig(
        id="llama",
        display_name="llama.cpp",
        executable=default_program,
        cwd=tmp_path / "llama.cpp",
        args=("-m", "{model.path}", "-ngl", "{model.recommended_gpu_layers}", "--host", "127.0.0.1", "--port", str(port)),
        health=HealthCheckConfig(url=f"http://127.0.0.1:{port}/health", startup_timeout=10, retry_interval=0.05, request_timeout=0.5),
        stop_timeout=3,
        gpu=True,
    )
    tuned = dict(tuning_reviewed=True, tuning_schema_version=1, recommended_gpu_layers=10, recommended_context_length=4096,
                 cache_type_k="q8_0", cache_type_v="q8_0", flash_attention="auto", max_output_tokens=1024)
    for name in ("coder.gguf", "qwen4.gguf"):
        (tmp_path / name).write_bytes(b"GGUF")
    models = models or {
        "coder": ModelConfig(id="coder", display_name="Coder", path=tmp_path / "coder.gguf", **tuned),
        "qwen4": ModelConfig(id="qwen4", display_name="Qwen4", path=tmp_path / "qwen4.gguf", engine="qwen4",
                             gpu_strategy="fit", fit_target_mib=1024, **{**tuned, "recommended_gpu_layers": 0}),
    }
    engines = engines if engines is not None else {
        "qwen4": EngineConfig("qwen4", "llama.cpp-qwen4", other_program, tmp_path / "llama.cpp-qwen4"),
    }
    config = AppConfig(
        settings=Settings(log_dir=tmp_path / "logs", runtime_dir=tmp_path / "runtime", engines=engines),
        services={"llama": llama},
        profiles={
            "coding": ProfileConfig(id="coding", display_name="Coding", services=("llama",), selected_model="coder"),
            "chat": ProfileConfig(id="chat", display_name="Chat", services=("llama",), selected_model="qwen4"),
        },
        models=models,
    )
    return ServiceManager(config), default_program, other_program, port


def _argv(program: Path) -> list[str]:
    return json.loads(program.with_name("argv.json").read_text())


def test_each_model_runs_with_its_own_engine_and_is_owned_correctly(tmp_path):
    manager, default_program, other_program, _port = _manager(tmp_path)
    try:
        manager.start_profile("chat", open_interface=False)
        status = manager.get("llama").status()
        assert status.state == ServiceState.READY
        argv = _argv(other_program)
        assert "--fit" in argv and "-ngl" not in argv
        # Ownership is tied to the process that really runs, from the other installation.
        assert str(other_program) in " ".join(proc_cmdline(status.pid))
        assert manager.running_model_id("llama") == "qwen4"

        # Switching to a model on the default engine is a launch change: it asks first.
        with pytest.raises(ModelChangeError):
            manager.start_profile("coding", open_interface=False)
        manager.start_profile("coding", open_interface=False, replace_model=True)
        status = manager.get("llama").status()
        assert status.state == ServiceState.READY and manager.running_model_id("llama") == "coder"
        assert str(default_program) in " ".join(proc_cmdline(status.pid))
        assert "-ngl" in _argv(default_program)
    finally:
        manager.stop_all()
    assert manager.get("llama").status().state == ServiceState.STOPPED


def test_unsupported_setting_on_an_old_engine_stops_nothing(tmp_path):
    manager, *_ = _manager(tmp_path, other_variant="old")
    try:
        manager.start_profile("coding", open_interface=False)
        with pytest.raises(RuntimeError, match="does not support automatic GPU fitting"):
            manager.start_profile("chat", open_interface=False, replace_model=True)
        # The running model was not stopped for a launch that could never work.
        assert manager.get("llama").status().state == ServiceState.READY
        assert manager.running_model_id("llama") == "coder"
    finally:
        manager.stop_all()


def test_unknown_engine_is_reported_before_anything_starts(tmp_path):
    manager, *_ = _manager(tmp_path, engines={})
    with pytest.raises(RuntimeError, match="not configured"):
        manager.start_profile("chat", open_interface=False)
    assert manager.get("llama").status().state == ServiceState.STOPPED


def _external(program: Path, model: Path, port: int) -> subprocess.Popen:
    process = subprocess.Popen([str(program), "-m", str(model), "--host", "127.0.0.1", "--port", str(port)],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return process
        except OSError:
            time.sleep(0.05)
    process.kill()
    raise AssertionError("fake server did not start")


def test_external_server_with_the_requested_model_is_used_without_restart(tmp_path):
    manager, default_program, _other, port = _manager(tmp_path)
    external = _external(default_program, tmp_path / "coder.gguf", port)
    try:
        results = manager.start_profile("coding", open_interface=False)
        assert results == [("llama", manager.get("llama").status())]
        assert results[0][1].state == ServiceState.EXTERNAL
        assert external.poll() is None  # never stopped or replaced
    finally:
        external.terminate()
        external.wait(5)


def test_external_server_with_another_model_is_never_stopped(tmp_path):
    manager, default_program, _other, port = _manager(tmp_path)
    external = _external(default_program, tmp_path / "qwen4.gguf", port)
    try:
        with pytest.raises(ModelChangeError) as raised:
            manager.start_profile("coding", open_interface=False, replace_model=True)
        assert raised.value.plan.blocked
        assert "Harness only" in raised.value.plan.describe()
        assert external.poll() is None
    finally:
        external.terminate()
        external.wait(5)


# --- Readiness -----------------------------------------------------------------


def test_missing_engine_program_makes_the_task_unavailable_with_a_reason(tmp_path):
    config_dir = tmp_path / "config"
    import shutil

    shutil.copytree(ROOT / "examples" / "reference", config_dir)
    config = load_app_config(config_dir)
    llama = config.services["llama"]
    _elf(llama.executable)
    llama.cwd.mkdir(parents=True, exist_ok=True)
    model_path = tmp_path / "m.gguf"
    model_path.write_bytes(b"GGUF")
    model = ModelConfig(id="m", display_name="M", path=model_path, engine="qwen4", tuning_reviewed=True, tuning_schema_version=1)
    engines = {"qwen4": EngineConfig("qwen4", "llama.cpp-qwen4", tmp_path / "gone/llama-server", tmp_path / "gone")}
    config = replace(
        config,
        settings=replace(config.settings, engines=engines),
        models={**config.models, "m": model},
        profiles={**config.profiles, "chat": replace(config.profiles["chat"], selected_model="m")},
    )
    status = evaluate_profile(config, "chat")
    assert status.availability == Availability.LAUNCH_FILES_MISSING
    assert "llama.cpp-qwen4" in status.reason and status.setup_page == "launch"
