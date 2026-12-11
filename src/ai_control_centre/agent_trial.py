"""Try an agent once, so the user learns whether it works before adding it.

A trial starts the agent on its own (without the local model or any other
service), decides in plain language whether it came up, and always stops it
again. It runs in a scratch folder, so it never touches the user's runtime
records or logs.

What counts as "working" depends on how the agent is used:
  browser    - a web page answers. Any HTTP reply counts, including the
               "please log in" replies (401/403) of protected local pages.
  terminal   - a terminal window opens and the agent keeps running.
  background - the agent keeps running.

Web addresses found in an agent's log can carry a login token. They are
reduced to host and port before being shown or returned, and the log lines
shown to the user are redacted the same way.
"""

from __future__ import annotations

import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from pathlib import Path
from urllib.parse import urlsplit

from .domain import ProcessServiceConfig, ServiceState, TerminalServiceConfig
from .process_service import ProcessService
from .runtime import RuntimeStore
from .terminal_service import TerminalService

LOG_LINES_SHOWN = 12

_LOCAL_URL = re.compile(
    r"https?://(?:127\.0\.0\.1|localhost|0\.0\.0\.0|\[::1\]):(\d{2,5})(?:/[^\s\"'<>)\]]*)?"
)
_ANY_URL = re.compile(r"https?://[^\s\"'<>)\]]+")
# name=value / name: value for anything that looks like a credential (api_key, auth-token, ...)
_SECRET_PAIR = re.compile(r"(?i)([\w-]*(?:token|key|secret|password|passwd))(\s*[=:]\s*)(\S+)")
_BEARER = re.compile(r"(?i)\b(bearer\s+)(\S+)")


@dataclass(frozen=True)
class TrialResult:
    ok: bool
    headline: str  # one plain sentence
    details: tuple[str, ...] = ()
    # Host and port of the agent's web page, never a path or token.
    address: str | None = None
    # The HTTP status the page answered with (for example 200, or 401 for a login page).
    status_code: int | None = None
    log_tail: tuple[str, ...] = ()
    # Set when the agent could not be stopped after the test and may still be running.
    stop_problem: str | None = None


def detect_addresses(lines: Iterable[str]) -> list[str]:
    """Local web addresses mentioned in log lines, as http://127.0.0.1:PORT, in order."""
    found: list[str] = []
    for line in lines:
        for match in _LOCAL_URL.finditer(line):
            address = f"http://127.0.0.1:{match.group(1)}"
            if address not in found:
                found.append(address)
    return found


def redact(line: str) -> str:
    """Hide anything in a log line that could be a login token."""

    def shorten(match: re.Match[str]) -> str:
        parts = urlsplit(match.group(0))
        if parts.path in ("", "/") and not parts.query and not parts.fragment:
            return match.group(0)
        return f"{parts.scheme}://{parts.netloc}/…"

    line = _ANY_URL.sub(shorten, line)
    line = _SECRET_PAIR.sub(lambda m: f"{m.group(1)}{m.group(2)}…", line)
    return _BEARER.sub(lambda m: f"{m.group(1)}…", line)


def probe_http(url: str, timeout: float = 2.0) -> int | None:
    """The HTTP status a page answers with, or None if nothing answers."""
    try:
        with urllib.request.urlopen(urllib.request.Request(url, method="GET"), timeout=timeout) as reply:
            return reply.getcode()
    except urllib.error.HTTPError as exc:
        return exc.code  # a login page answers with an error code; it is still a page
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return None


def _origin(url: str) -> str:
    parts = urlsplit(url)
    return f"{parts.scheme}://{parts.netloc}"


def _tail(controller, lines: int = LOG_LINES_SHOWN) -> tuple[str, ...]:
    if not hasattr(controller, "log_path"):
        return ()
    try:
        return tuple(redact(line) for line in controller.logs(lines) if line.strip())
    except OSError:
        return ()


def run_agent_trial(
    config: ProcessServiceConfig | TerminalServiceConfig,
    launch: str,
    *,
    work_dir: Path,
    timeout: float = 30.0,
    settle: float = 3.0,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> TrialResult:
    """Start the agent, judge whether it works, and stop it again.

    ``launch`` is "browser", "terminal" or "background". Blocks for up to the
    service's own start-up timeout plus ``timeout``, so run it off the screen's
    thread.
    """
    name = config.display_name
    store = RuntimeStore(work_dir / "run")
    # Only the agent itself is tried; dependencies such as the local model are not started.
    config = replace(config, dependencies=())
    controller: ProcessService | TerminalService
    if isinstance(config, TerminalServiceConfig):
        controller = TerminalService(config, store)
    else:
        controller = ProcessService(config, store, work_dir / "logs")

    result = _attempt(controller, config, launch, timeout, settle, clock, sleep)
    try:
        controller.stop()
    except Exception as exc:  # noqa: BLE001 - never hide an agent left running
        result = replace(
            result,
            stop_problem=f"{name} could not be stopped after the test and may still be running: {exc}",
        )
    return result


def _attempt(controller, config, launch, timeout, settle, clock, sleep) -> TrialResult:
    name = config.display_name
    try:
        started = controller.start()
    except (OSError, RuntimeError) as exc:
        return TrialResult(False, f"{name} could not be started.", (str(exc),), log_tail=_tail(controller))
    if started.state == ServiceState.ERROR:
        return TrialResult(
            False,
            f"{name} started but did not become ready.",
            (started.detail,),
            log_tail=_tail(controller),
        )

    if launch == "browser":
        return _judge_browser(controller, config, started.detail, timeout, clock, sleep)

    sleep(settle)
    if controller.status().state not in {ServiceState.READY, ServiceState.RUNNING_NOT_READY}:
        return TrialResult(
            False,
            f"{name} started but stopped again straight away.",
            ("Check that it is set up and can run on its own.",),
            log_tail=_tail(controller),
        )
    if launch == "terminal":
        return TrialResult(True, f"{name} opened in a terminal window and kept running.")
    return TrialResult(True, f"{name} started and kept running in the background.")


def _judge_browser(controller, config, ready_detail, timeout, clock, sleep) -> TrialResult:
    name = config.display_name
    if config.health is not None:
        # The service says how to tell it is ready, and start() has just checked.
        address = _origin(config.open_url or config.health.url)
        return TrialResult(
            True,
            f"{name} is running and its web page answered.",
            (ready_detail,),
            address=address,
            status_code=config.health.expected_status,
            log_tail=_tail(controller),
        )

    deadline = clock() + timeout
    while True:
        if config.open_url:
            candidates = [_origin(config.open_url)]
        else:
            candidates = detect_addresses(controller.logs(300))
        for candidate in candidates:
            code = probe_http(candidate)
            if code is not None:
                return TrialResult(
                    True,
                    f"{name} is running and its web page answered.",
                    ("Its page asks for a login, which is normal for a protected local agent.",)
                    if code in (401, 403)
                    else (),
                    address=candidate,
                    status_code=code,
                    log_tail=_tail(controller),
                )
        if controller.status().state not in {ServiceState.READY, ServiceState.RUNNING_NOT_READY}:
            return TrialResult(
                False,
                f"{name} stopped before its web page appeared.",
                log_tail=_tail(controller),
            )
        if clock() >= deadline:
            return TrialResult(
                False,
                f"{name} is running, but I could not find its web page.",
                (
                    "If you know its port, go back and enter it. Otherwise check the lines below.",
                ),
                log_tail=_tail(controller),
            )
        sleep(0.5)
