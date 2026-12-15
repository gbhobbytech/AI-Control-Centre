"""Opening a local web agent with its login address, without keeping it."""

from __future__ import annotations

import socket
import sys
import time
from pathlib import Path

import pytest

from ai_control_centre import process_service
from ai_control_centre.config import ConfigError, load_services
from ai_control_centre.domain import HealthCheckConfig, ProcessServiceConfig
from ai_control_centre.login_link import (
    START_MARKER,
    find_login_url,
    lines_since_last_start,
    redact,
    shown_log_lines,
)
from ai_control_centre.preferences import write_toml_atomic
from ai_control_centre.presets import load_preset
from ai_control_centre.process_service import ProcessService
from ai_control_centre.runtime import RuntimeStore

PLAIN = "http://127.0.0.1:3080"


# --- Finding the address ----------------------------------------------------------------


def test_the_token_address_is_found_and_the_plain_one_is_not_enough():
    lines = ["Listening on http://127.0.0.1:3080/", "Open http://127.0.0.1:3080/auth/abc123?x=1 to sign in."]
    assert find_login_url(lines, PLAIN) == "http://127.0.0.1:3080/auth/abc123?x=1"
    assert find_login_url(["Listening on http://127.0.0.1:3080/"], PLAIN) is None
    assert find_login_url([], PLAIN) is None


def test_the_most_recent_address_wins():
    lines = ["http://127.0.0.1:3080/?token=old", "http://127.0.0.1:3080/?token=new"]
    assert find_login_url(lines, PLAIN) == "http://127.0.0.1:3080/?token=new"


@pytest.mark.parametrize(
    "line",
    [
        "http://127.0.0.1:9999/?token=other-port",
        "https://example.com:3080/?token=elsewhere",
        "http://192.168.1.5:3080/?token=lan",
        "ftp://127.0.0.1:3080/?token=wrong-scheme",
        "http://127.0.0.1:3080@evil.example/?token=trick",
    ],
)
def test_only_a_local_address_on_the_services_own_port_is_accepted(line: str):
    assert find_login_url([line], PLAIN) is None


def test_other_local_hosts_are_rewritten_and_punctuation_is_dropped():
    assert find_login_url(["Open http://0.0.0.0:3080/?token=a."], PLAIN) == "http://127.0.0.1:3080/?token=a"
    assert find_login_url(["Open http://localhost:3080/#/t/abc,"], "http://localhost:3080") == "http://127.0.0.1:3080/#/t/abc"


def test_an_over_long_address_is_ignored():
    assert find_login_url(["http://127.0.0.1:3080/?token=" + "a" * 3000], PLAIN) is None


def test_only_the_current_run_counts():
    lines = ["old http://127.0.0.1:3080/?token=OLD", f"{START_MARKER}Agent at 2026-12-11T10:00:00 ===", "starting up"]
    assert lines_since_last_start(lines) == ["starting up"]
    assert find_login_url(lines_since_last_start(lines), PLAIN) is None
    assert lines_since_last_start(["no marker here"]) == ["no marker here"]


# --- Hiding the address ----------------------------------------------------------------


def test_opted_in_services_show_logs_without_the_address():
    lines = ["Open http://127.0.0.1:3080/auth/SECRET?token=SECRET", "api_key = SECRET"]
    shown = shown_log_lines(True, lines)
    assert "SECRET" not in "\n".join(shown)
    assert shown[0].startswith("(Login addresses are hidden")
    assert shown_log_lines(False, lines) == lines  # other services are shown as they are


def test_tokens_are_redacted():
    assert redact("Open http://127.0.0.1:3080/auth/SECRET") == "Open http://127.0.0.1:3080/…"
    assert redact("Authorization: Bearer abc") == "Authorization: Bearer …"


# --- Opening ------------------------------------------------------------------------------

SERVER = """
import http.server, sys, time
class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(401)
        self.end_headers()
    def log_message(self, *args):
        pass
port, token, delay = int(sys.argv[1]), sys.argv[2], float(sys.argv[3])
time.sleep(delay)
print(f"Open http://127.0.0.1:{port}/auth/{token}", flush=True)
http.server.HTTPServer(("127.0.0.1", port), Handler).serve_forever()
"""


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _Agent:
    """A real local web agent whose token changes every start."""

    def __init__(self, tmp_path: Path, *, from_log: bool, monkeypatch):
        self.port = _free_port()
        self.script = tmp_path / "agent.py"
        self.script.write_text(SERVER, encoding="utf-8")
        self.tmp_path = tmp_path
        self.opened: list[str] = []
        monkeypatch.setattr(process_service.webbrowser, "open", lambda url: self.opened.append(url) or True)
        self.from_log = from_log
        self.store = RuntimeStore(tmp_path / "run")

    def service(self, token: str, delay: float = 0.0) -> ProcessService:
        config = ProcessServiceConfig(
            id="agent", display_name="Test agent", executable=Path(sys.executable),
            args=(str(self.script), str(self.port), token, str(delay)), cwd=self.tmp_path,
            open_url=f"http://127.0.0.1:{self.port}", open_url_from_log=self.from_log, stop_timeout=2,
            health=HealthCheckConfig(
                url=f"http://127.0.0.1:{self.port}/", expected_status=401,
                startup_timeout=10, retry_interval=0.05, request_timeout=0.5,
            ),
        )
        return ProcessService(config, self.store, self.tmp_path / "logs")

    @property
    def plain(self) -> str:
        return f"http://127.0.0.1:{self.port}"


def _port_free(port: int) -> bool:
    end = time.monotonic() + 3
    while time.monotonic() < end:
        with socket.socket() as sock:
            if sock.connect_ex(("127.0.0.1", port)) != 0:
                return True
        time.sleep(0.05)
    return False


def test_open_uses_the_login_address_from_this_run(tmp_path: Path, monkeypatch):
    agent = _Agent(tmp_path, from_log=True, monkeypatch=monkeypatch)
    service = agent.service("TOKEN-ONE")
    try:
        service.start()
        assert service.open() is True
    finally:
        service.stop()
    assert agent.opened == [f"{agent.plain}/auth/TOKEN-ONE"]
    assert service.last_open_note is None


def test_a_login_address_from_an_earlier_run_is_never_used(tmp_path: Path, monkeypatch):
    agent = _Agent(tmp_path, from_log=True, monkeypatch=monkeypatch)
    first = agent.service("TOKEN-ONE")
    first.start()
    first.stop()
    assert _port_free(agent.port)

    second = agent.service("TOKEN-TWO")
    try:
        second.start()
        second.open()
    finally:
        second.stop()
    assert agent.opened == [f"{agent.plain}/auth/TOKEN-TWO"]

    # A run that has not printed its address yet must not fall back to an old token.
    assert _port_free(agent.port)
    slow = agent.service("TOKEN-THREE", delay=1.5)
    agent.opened.clear()
    slow.config = slow.config.__class__(**{**slow.config.__dict__, "health": None})
    try:
        slow.start()
        slow.open()
    finally:
        slow.stop()
    assert agent.opened == [agent.plain]
    assert "TOKEN" not in agent.opened[0]
    assert "has not printed a login address yet" in slow.last_open_note


def test_services_that_do_not_opt_in_open_the_plain_address_and_log_no_marker(tmp_path: Path, monkeypatch):
    agent = _Agent(tmp_path, from_log=False, monkeypatch=monkeypatch)
    service = agent.service("TOKEN-ONE")
    try:
        service.start()
        service.open()
    finally:
        service.stop()
    assert agent.opened == [agent.plain]
    assert START_MARKER not in service.log_path.read_text()


def test_the_token_never_appears_in_what_the_user_is_shown(tmp_path: Path, monkeypatch):
    agent = _Agent(tmp_path, from_log=True, monkeypatch=monkeypatch)
    service = agent.service("TOKEN-ONE")
    try:
        service.start()
        shown = shown_log_lines(True, service.logs(50))
    finally:
        service.stop()
    assert "TOKEN-ONE" not in "\n".join(shown)
    assert any("auth" in line or "Open" in line for line in shown)  # still useful, just hidden


# --- Configuration --------------------------------------------------------------------------


def _load(tmp_path: Path, **extra):
    path = tmp_path / "services.toml"
    table = {"display_name": "A", "type": "process", "executable": "/bin/true", "cwd": "/", **extra}
    write_toml_atomic(path, {"services": {"a": table}})
    return load_services(path)["a"]


def test_the_setting_is_off_by_default_and_needs_an_open_url(tmp_path: Path):
    assert _load(tmp_path).open_url_from_log is False
    assert _load(tmp_path, open_url=PLAIN, open_url_from_log=True).open_url_from_log is True
    with pytest.raises(ConfigError, match="needs an open_url"):
        _load(tmp_path, open_url_from_log=True)
    with pytest.raises(ConfigError, match="true or false"):
        _load(tmp_path, open_url=PLAIN, open_url_from_log="yes")


def test_deepseek_harness_opts_in_and_opencode_does_not(tmp_path: Path):
    deepseek = load_preset("deepseek-harness").render({"executable": "/x/dsh", "workspace": "/w"})
    assert deepseek["open_url_from_log"] is True
    assert "open_url_from_log" not in load_preset("opencode").render({"executable": "/x", "workspace": "/w"})
