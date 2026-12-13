"""v1.3 Agent launch configurations: "Harness only" and "Harness + local inference"."""

from __future__ import annotations

import json
import os
import signal
import socket
import sys
import time
from dataclasses import replace
from pathlib import Path

import pytest

from ai_control_centre.config import AppConfig, Settings, load_app_config
from ai_control_centre.domain import (
    HarnessConfig,
    HealthCheckConfig,
    ModelConfig,
    ProcessServiceConfig,
    ProfileConfig,
    ServiceState,
    TerminalServiceConfig,
)
from ai_control_centre.environments import Availability, evaluate_profile
from ai_control_centre.harnesses import (
    harness_requires_local_inference,
    local_inference_endpoint,
    starts_local_inference,
)
from ai_control_centre.manager import ServiceManager
from ai_control_centre.preferences import save_harness_launch_mode
from ai_control_centre.presets import load_preset

sys.path.insert(0, str(Path(__file__).parent))
import fake_llama_server  # noqa: E402


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _health(port: int, path: str = "/health") -> HealthCheckConfig:
    return HealthCheckConfig(url=f"http://127.0.0.1:{port}{path}", startup_timeout=10, retry_interval=0.05, request_timeout=0.5)


TUNED = dict(tuning_reviewed=True, tuning_schema_version=1, recommended_gpu_layers=0, recommended_context_length=4096,
             cache_type_k="q8_0", cache_type_v="q8_0", flash_attention="auto", max_output_tokens=1024)

# A harness that, when it starts, records whether the local model was already answering.
HARNESS_SCRIPT = """
import json, sys, urllib.request
from http.server import HTTPServer, BaseHTTPRequestHandler
llama_url, record, port = sys.argv[1], sys.argv[2], int(sys.argv[3])
try:
    with urllib.request.urlopen(llama_url, timeout=1) as r:
        seen = r.status
except Exception as exc:
    seen = str(exc)
open(record, "w").write(json.dumps({"llama_health_at_start": seen}))
class H(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b"ok")
    def log_message(self, *a): pass
HTTPServer(("127.0.0.1", port), H).serve_forever()
"""


def _setup(tmp_path: Path, *, local: bool, harness_depends_on_llama: bool = False):
    llama_program = fake_llama_server.install(tmp_path / "llama.cpp")
    llama_port, harness_port, comfy_port = _free_port(), _free_port(), _free_port()
    (tmp_path / "coder.gguf").write_bytes(b"GGUF")
    script = tmp_path / "harness.py"
    script.write_text(HARNESS_SCRIPT, encoding="utf-8")
    record = tmp_path / "harness-start.json"
    services = {
        "llama": ProcessServiceConfig(
            id="llama", display_name="llama.cpp", executable=llama_program, cwd=tmp_path / "llama.cpp",
            args=("-m", "{model.path}", "-ngl", "{model.recommended_gpu_layers}", "--host", "127.0.0.1", "--port", str(llama_port)),
            health=_health(llama_port), gpu=True, conflict_groups=("large-gpu-workload",), stop_timeout=3,
        ),
        "agent_tool": ProcessServiceConfig(
            id="agent_tool", display_name="Agent Tool", executable=Path(sys.executable), cwd=tmp_path,
            args=(str(script), f"http://127.0.0.1:{llama_port}/health", str(record), str(harness_port)),
            health=_health(harness_port, "/"), stop_timeout=3,
            dependencies=("llama",) if harness_depends_on_llama else (),
        ),
        "comfyui": ProcessServiceConfig(
            id="comfyui", display_name="ComfyUI", executable=Path(sys.executable), cwd=tmp_path,
            args=("-m", "http.server", str(comfy_port), "--bind", "127.0.0.1"),
            health=_health(comfy_port, "/"), gpu=True, conflict_groups=("large-gpu-workload",), stop_timeout=3,
        ),
    }
    harness = HarnessConfig(id="tool", display_name="Agent Tool", services=("agent_tool",), uses_local_model=local)
    config = AppConfig(
        settings=Settings(log_dir=tmp_path / "logs", runtime_dir=tmp_path / "runtime",
                          environments={"agent": True, "image": True}),
        services=services,
        profiles={
            "agent": ProfileConfig(id="agent", display_name="Agent", services=("llama",), selected_model="coder", harness="tool"),
            "image": ProfileConfig(id="image", display_name="Image", services=("comfyui",), open_service="comfyui"),
        },
        harnesses={"tool": harness},
        models={"coder": ModelConfig(id="coder", display_name="Coder", path=tmp_path / "coder.gguf", **TUNED)},
    )
    return config, record


# --- Readiness -------------------------------------------------------------------


def test_harness_only_is_ready_without_a_model_or_llama_cpp(tmp_path):
    config, _ = _setup(tmp_path, local=False)
    services = {**config.services, "llama": replace(config.services["llama"], executable=tmp_path / "gone/llama-server")}
    profile = replace(config.profiles["agent"], selected_model=None)
    config = replace(config, services=services, profiles={**config.profiles, "agent": profile}, models={})
    status = evaluate_profile(config, "agent")
    assert status.availability == Availability.READY, status.reason


def test_harness_with_local_inference_needs_llama_cpp_and_a_model(tmp_path):
    config, _ = _setup(tmp_path, local=True)
    assert evaluate_profile(config, "agent").available
    no_model = replace(config, profiles={**config.profiles, "agent": replace(config.profiles["agent"], selected_model=None)})
    assert evaluate_profile(no_model, "agent").availability == Availability.NO_MODEL_SELECTED
    gone = replace(config, services={**config.services, "llama": replace(config.services["llama"], executable=tmp_path / "gone")})
    assert evaluate_profile(gone, "agent").availability == Availability.MISSING_SOFTWARE


def test_a_harness_that_depends_on_llama_always_uses_local_inference(tmp_path):
    config, _ = _setup(tmp_path, local=False, harness_depends_on_llama=True)
    harness = config.harnesses["tool"]
    assert harness_requires_local_inference(harness, config.services)
    assert starts_local_inference(harness, config.services)
    no_model = replace(config, profiles={**config.profiles, "agent": replace(config.profiles["agent"], selected_model=None)})
    assert evaluate_profile(no_model, "agent").availability == Availability.NO_MODEL_SELECTED


def test_local_endpoint_is_derived_from_the_llama_service(tmp_path):
    config, _ = _setup(tmp_path, local=True)
    port = config.services["llama"].health.url.split(":")[2].split("/")[0]
    assert local_inference_endpoint(("llama",), config.services) == f"http://127.0.0.1:{port}/v1"
    assert local_inference_endpoint(("agent_tool",), config.services) is None


# --- Start order and resources ---------------------------------------------------------


def test_local_inference_is_ready_before_the_harness_starts(tmp_path):
    config, record = _setup(tmp_path, local=True)
    manager = ServiceManager(config)
    try:
        results = manager.start_profile("agent", open_interface=False)
        assert [sid for sid, _ in results] == ["llama", "agent_tool"]
        assert all(status.state == ServiceState.READY for _, status in results)
        assert json.loads(record.read_text())["llama_health_at_start"] == 200
    finally:
        manager.stop_all()


def test_harness_only_starts_no_model_and_takes_no_gpu(tmp_path):
    config, record = _setup(tmp_path, local=False)
    manager = ServiceManager(config)
    try:
        manager.start_profile("image", open_interface=False)  # a GPU workload is running
        results = manager.start_profile("agent", open_interface=False)
        assert [sid for sid, _ in results] == ["agent_tool"]
        assert manager.get("llama").status().state == ServiceState.STOPPED
        assert manager.get("comfyui").status().state == ServiceState.READY  # not stopped for Agent
        assert json.loads(record.read_text())["llama_health_at_start"] != 200
    finally:
        manager.stop_all()


def test_local_inference_still_resolves_gpu_conflicts(tmp_path):
    from ai_control_centre.manager import ConflictError

    config, _ = _setup(tmp_path, local=True)
    manager = ServiceManager(config)
    try:
        manager.start_profile("image", open_interface=False)
        with pytest.raises(ConflictError) as raised:
            manager.start_profile("agent", open_interface=False)
        assert [stop.service_id for stop in raised.value.plan.stops] == ["comfyui"]
    finally:
        manager.stop_all()


def test_local_inference_starts_and_stops_while_the_harness_keeps_running(tmp_path):
    config, _ = _setup(tmp_path, local=False)
    manager = ServiceManager(config)
    try:
        manager.start_profile("agent", open_interface=False)
        harness_pid = manager.get("agent_tool").status().pid
        manager.start_service("llama", model_id="coder")
        assert manager.get("llama").status().state == ServiceState.READY
        manager.stop_service("llama")
        assert manager.get("llama").status().state == ServiceState.STOPPED
        status = manager.get("agent_tool").status()
        assert status.state == ServiceState.READY and status.pid == harness_pid
    finally:
        manager.stop_all()


def test_switching_tasks_keeps_a_running_agent_session(tmp_path):
    config, _ = _setup(tmp_path, local=True)
    config = replace(config, profiles={**config.profiles, "chat": ProfileConfig(
        id="chat", display_name="Chat", services=("llama",), selected_model="coder")})
    manager = ServiceManager(config)
    try:
        manager.start_profile("agent", open_interface=False)
        harness_pid = manager.get("agent_tool").status().pid
        manager.start_profile("chat", open_interface=False)  # same model: no reload
        assert manager.get("agent_tool").status().pid == harness_pid
    finally:
        manager.stop_all()


# --- Persistence -------------------------------------------------------------------


def test_launch_mode_is_saved_per_harness_keeping_comments(tmp_path):
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "settings.toml").write_text(
        f'[paths]\nlog_dir = "{tmp_path}/logs"\nruntime_dir = "{tmp_path}/run"\n\n[prompt_workshop]\nenabled = false\n',
        encoding="utf-8")
    (config_dir / "services.toml").write_text(
        f'[services.oc]\ndisplay_name = "OpenCode"\ntype = "terminal"\nexecutable = "{sys.executable}"\ncwd = "{tmp_path}"\n',
        encoding="utf-8")
    (config_dir / "profiles.toml").write_text(
        '# my notes\n[profiles]\n\n[harnesses.oc]\ndisplay_name = "OpenCode"\nservices = ["oc"]  # keep\n',
        encoding="utf-8")

    assert load_app_config(config_dir).harnesses["oc"].uses_local_model is True  # v1.2 default
    save_harness_launch_mode(config_dir, "oc", False)
    text = (config_dir / "profiles.toml").read_text()
    assert "# my notes" in text and "# keep" in text
    assert load_app_config(config_dir).harnesses["oc"].uses_local_model is False
    save_harness_launch_mode(config_dir, "oc", True)
    assert load_app_config(config_dir).harnesses["oc"].uses_local_model is True
    with pytest.raises(ValueError):
        save_harness_launch_mode(config_dir, "missing", True)


# --- OpenCode -------------------------------------------------------------------


def test_opencode_preset_defaults_to_harness_only_and_holds_no_provider_settings():
    preset = load_preset("opencode")
    assert preset.agent.uses_local_model is False and preset.agent.launch == "terminal"
    assert "~/.opencode/bin" in preset.agent.search_paths
    rendered = preset.render({"executable": "~/.opencode/bin/opencode", "workspace": "~/code"})
    flat = json.dumps(rendered).lower()
    for word in ("api_key", "apikey", "provider", "token", "baseurl", "auth"):
        assert word not in flat
    assert rendered["args"] == [] and rendered["gpu"] is False and "dependencies" not in rendered


# Mimics OpenCode 2.x: the terminal interface starts a background server in its own session.
FAKE_OPENCODE = """\
#!{python}
import os, subprocess, sys, time
pid_file = sys.argv[1]
server = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
open(pid_file, "w").write(str(server.pid))
time.sleep(60)
"""


def test_stopping_opencode_never_stops_its_background_server(tmp_path):
    from ai_control_centre.runtime import RuntimeStore
    from ai_control_centre.terminal_service import TerminalService

    program = tmp_path / "opencode"
    program.write_text(FAKE_OPENCODE.format(python=sys.executable), encoding="utf-8")
    program.chmod(0o755)
    pid_file = tmp_path / "server.pid"
    config = TerminalServiceConfig(
        id="opencode", display_name="OpenCode", executable=program, args=(str(pid_file),), cwd=tmp_path,
        terminal_executable=sys.executable,
        terminal_args=("-c", "import os,sys; os.execv(sys.argv[1], sys.argv[1:])"),
        startup_grace=0.1, stop_timeout=2.0,
    )
    service = TerminalService(config, RuntimeStore(tmp_path / "runtime"))
    server_pid = None
    try:
        assert service.start().state == ServiceState.READY
        deadline = time.monotonic() + 5
        while not pid_file.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        server_pid = int(pid_file.read_text())
        assert service.stop().state == ServiceState.STOPPED
        os.kill(server_pid, 0)  # still alive: it was never ours to stop
    finally:
        if server_pid is not None:
            try:
                os.kill(server_pid, signal.SIGTERM)
            except ProcessLookupError:
                pass


def test_starting_opencode_does_not_touch_its_configuration(tmp_path, monkeypatch):
    """AI Control Centre never writes OpenCode's config, providers or credentials."""
    home = Path(os.environ["HOME"])
    opencode_config = home / ".config" / "opencode"
    opencode_config.mkdir(parents=True)
    (opencode_config / "opencode.jsonc").write_text('{"providers": {}}', encoding="utf-8")
    auth = home / ".local" / "share" / "opencode"
    auth.mkdir(parents=True)
    (auth / "auth.json").write_text("{}", encoding="utf-8")
    before = {path: path.stat().st_mtime_ns for path in (opencode_config / "opencode.jsonc", auth / "auth.json")}

    config, _ = _setup(tmp_path, local=True)
    manager = ServiceManager(config)
    try:
        manager.start_profile("agent", open_interface=False)
    finally:
        manager.stop_all()
    assert {path: path.stat().st_mtime_ns for path in before} == before
    assert sorted(p.name for p in opencode_config.iterdir()) == ["opencode.jsonc"]
