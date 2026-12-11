"""Trying an agent before adding it (real processes, local ports only)."""

from __future__ import annotations

import socket
import sys
from pathlib import Path

import pytest

from ai_control_centre.agent_trial import (
    detect_addresses,
    probe_http,
    redact,
    run_agent_trial,
)
from ai_control_centre.domain import (
    HealthCheckConfig,
    ProcessServiceConfig,
    TerminalServiceConfig,
)
from ai_control_centre.health import port_accepts_connections
from ai_control_centre.process_service import ProcessService

SERVER = """
import http.server, sys
class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(int(sys.argv[2]))
        self.end_headers()
    def log_message(self, *args):
        pass
port = int(sys.argv[1])
print(f"Open http://127.0.0.1:{port}/auth/connect/SECRET123?token=SECRET456", flush=True)
http.server.HTTPServer(("127.0.0.1", port), Handler).serve_forever()
"""


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.fixture
def server_script(tmp_path: Path) -> Path:
    path = tmp_path / "server.py"
    path.write_text(SERVER, encoding="utf-8")
    return path


def _process(tmp_path: Path, args: tuple[str, ...], **extra) -> ProcessServiceConfig:
    return ProcessServiceConfig(
        id="agent", display_name="Test agent", executable=Path(sys.executable),
        args=args, cwd=tmp_path, stop_timeout=2, **extra,
    )


def _sleeper(tmp_path: Path, seconds: int = 30) -> ProcessServiceConfig:
    return _process(tmp_path, ("-c", f"import time; time.sleep({seconds})"))


def _trial(config, launch: str, tmp_path: Path, **kwargs):
    kwargs.setdefault("settle", 0.2)
    kwargs.setdefault("timeout", 5.0)
    return run_agent_trial(config, launch, work_dir=tmp_path / "trial", **kwargs)


# --- Reading logs safely ----------------------------------------------------------


def test_addresses_are_found_in_log_lines_and_tidied():
    lines = [
        "Listening on http://localhost:3080/",
        "Open http://0.0.0.0:3080/login?token=abc",
        "docs at https://example.com/help",
        "ipv6 http://[::1]:9000",
    ]
    assert detect_addresses(lines) == ["http://127.0.0.1:3080", "http://127.0.0.1:9000"]


def test_tokens_are_removed_before_anything_is_shown():
    assert redact("Open http://127.0.0.1:3080/auth/connect/SECRET?token=SECRET") == "Open http://127.0.0.1:3080/…"
    assert redact("Listening on http://127.0.0.1:3080/") == "Listening on http://127.0.0.1:3080/"
    assert "abc123" not in redact("api_key = abc123")
    assert "abc123" not in redact("Authorization: Bearer abc123")
    assert "abc123" not in redact("export OPENAI_API_KEY=abc123")
    assert redact("nothing secret-looking here") == "nothing secret-looking here"
    assert redact("Press any key to continue") == "Press any key to continue"


def test_probe_reports_any_page_including_login_pages(tmp_path: Path, server_script: Path):
    port = _free_port()
    config = _process(tmp_path, (str(server_script), str(port), "401"))
    service = ProcessService(config, _store(tmp_path), tmp_path / "logs")
    service.start()
    try:
        _wait_for_port(port)
        assert probe_http(f"http://127.0.0.1:{port}/") == 401
    finally:
        service.stop()
    assert probe_http(f"http://127.0.0.1:{_free_port()}/", timeout=0.5) is None


def _store(tmp_path: Path):
    from ai_control_centre.runtime import RuntimeStore

    return RuntimeStore(tmp_path / "probe-run")


def _wait_until_closed(port: int, seconds: float = 3.0) -> bool:
    """True once nothing listens on the port (a stopped process takes a moment to let go)."""
    import time

    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if not port_accepts_connections("127.0.0.1", port):
            return True
        time.sleep(0.05)
    return False


def _wait_for_port(port: int, seconds: float = 5.0) -> None:
    import time

    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if port_accepts_connections("127.0.0.1", port):
            return
        time.sleep(0.05)
    raise AssertionError("server did not start")


# --- Web agents -------------------------------------------------------------------


def test_web_agent_address_is_found_from_its_log_without_the_token(tmp_path: Path, server_script: Path):
    port = _free_port()
    config = _process(tmp_path, (str(server_script), str(port), "401"))

    result = _trial(config, "browser", tmp_path)

    assert result.ok
    assert result.address == f"http://127.0.0.1:{port}"
    assert result.status_code == 401
    assert any("login" in detail for detail in result.details)
    shown = " ".join((result.headline, *result.details, *result.log_tail, result.address))
    assert "SECRET123" not in shown and "SECRET456" not in shown
    assert result.log_tail  # the log is shown, but redacted
    assert _wait_until_closed(port)  # stopped afterwards
    assert result.stop_problem is None


def test_web_agent_with_a_readiness_check_uses_it(tmp_path: Path, server_script: Path):
    port = _free_port()
    config = _process(
        tmp_path,
        (str(server_script), str(port), "401"),
        open_url=f"http://127.0.0.1:{port}",
        health=HealthCheckConfig(
            url=f"http://127.0.0.1:{port}/", expected_status=401,
            startup_timeout=5, retry_interval=0.05, request_timeout=0.5,
        ),
    )
    result = _trial(config, "browser", tmp_path)
    assert result.ok and result.address == f"http://127.0.0.1:{port}" and result.status_code == 401
    assert _wait_until_closed(port)


def test_web_agent_with_a_typed_address_is_probed_directly(tmp_path: Path, server_script: Path):
    port = _free_port()
    config = _process(tmp_path, (str(server_script), str(port), "200"), open_url=f"http://127.0.0.1:{port}")
    result = _trial(config, "browser", tmp_path)
    assert result.ok and result.status_code == 200 and result.details == ()


def test_web_agent_that_never_serves_a_page_is_explained(tmp_path: Path):
    result = _trial(_sleeper(tmp_path), "browser", tmp_path, timeout=0.6)
    assert not result.ok
    assert "could not find its web page" in result.headline
    assert any("enter it" in detail for detail in result.details)


def test_web_agent_that_stops_before_its_page_appears(tmp_path: Path):
    config = _process(tmp_path, ("-c", "import time; time.sleep(0.6)"))
    result = _trial(config, "browser", tmp_path, timeout=5.0)
    assert not result.ok and "stopped before its web page appeared" in result.headline


# --- Other agents -----------------------------------------------------------------


def test_background_agent_that_keeps_running_passes_and_is_stopped(tmp_path: Path):
    result = _trial(_sleeper(tmp_path), "background", tmp_path)
    assert result.ok and "background" in result.headline
    assert not ProcessService(_sleeper(tmp_path), _store(tmp_path), tmp_path / "x").status().pid


def test_agent_that_stops_straight_away_is_reported_with_its_log(tmp_path: Path):
    config = _process(tmp_path, ("-c", "print('boom: missing config'); raise SystemExit(3)"))
    result = _trial(config, "background", tmp_path)
    assert not result.ok
    # Depending on timing this is noticed while starting or just after; either way
    # the user is told it stopped and shown why.
    assert "could not be started" in result.headline or "stopped again straight away" in result.headline
    assert any("boom: missing config" in line for line in result.log_tail)


def test_agent_that_exits_just_after_starting_is_reported(tmp_path: Path):
    config = _process(tmp_path, ("-c", "import time; time.sleep(0.4)"))
    result = _trial(config, "background", tmp_path, settle=1.5)
    assert not result.ok and "stopped again straight away" in result.headline


def test_missing_program_is_reported_in_plain_words(tmp_path: Path):
    config = ProcessServiceConfig(
        id="agent", display_name="Test agent", executable=tmp_path / "not-here", args=(), cwd=tmp_path,
    )
    result = _trial(config, "background", tmp_path)
    assert not result.ok and "could not be started" in result.headline
    assert "not found" in result.details[0].lower()


def test_terminal_agent_opens_and_is_closed_again(tmp_path: Path):
    config = TerminalServiceConfig(
        id="agent", display_name="Test terminal agent", executable=Path(sys.executable),
        args=("-c", "import time; time.sleep(30)"), cwd=tmp_path,
        terminal_executable=sys.executable,
        terminal_args=("-c", "import os,sys; os.execv(sys.argv[1], sys.argv[1:])"),
        startup_grace=0.1, stop_timeout=1.0,
    )
    result = _trial(config, "terminal", tmp_path)
    assert result.ok and "terminal window" in result.headline
    from ai_control_centre.runtime import RuntimeStore
    from ai_control_centre.terminal_service import TerminalService

    assert TerminalService(config, RuntimeStore(tmp_path / "trial" / "run")).status().pid is None


def test_missing_terminal_program_is_reported(tmp_path: Path):
    config = TerminalServiceConfig(
        id="agent", display_name="Test terminal agent", executable=Path(sys.executable),
        args=(), cwd=tmp_path, terminal_executable="no-such-terminal-emulator",
    )
    result = _trial(config, "terminal", tmp_path)
    assert not result.ok and "Terminal executable not found" in result.details[0]


def test_only_the_agent_is_started_not_its_dependencies(tmp_path: Path):
    config = _process(tmp_path, ("-c", "import time; time.sleep(30)"), dependencies=("llama",))
    assert _trial(config, "background", tmp_path).ok


def test_a_failed_stop_is_never_hidden(tmp_path: Path, monkeypatch):
    original = ProcessService.stop

    def refuse(self):
        raise RuntimeError("would not stop")

    monkeypatch.setattr(ProcessService, "stop", refuse)
    config = _sleeper(tmp_path)
    result = _trial(config, "background", tmp_path)
    monkeypatch.setattr(ProcessService, "stop", original)
    try:
        assert result.ok
        assert result.stop_problem and "may still be running" in result.stop_problem
    finally:  # do not leave the test process running
        original(ProcessService(config, __import__("ai_control_centre.runtime", fromlist=["RuntimeStore"]).RuntimeStore(tmp_path / "trial" / "run"), tmp_path / "trial" / "logs"))
