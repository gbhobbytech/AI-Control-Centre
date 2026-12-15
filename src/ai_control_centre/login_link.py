"""Login links for local web agents.

Some local web agents protect their page with a token. They print the full
address, token included, when they start, and the plain address shows a login
page or an error. For a service that opts in (``open_url_from_log = true``),
Control Centre reads that address from the current run's log and opens it, so
the user does not have to dig it out of the log.

The address is a credential, so:
  * it is only ever used once, in memory, to open the browser;
  * it is never written to configuration, status text or exports;
  * only a local address on the service's own port is accepted;
  * log viewers show it hidden (see shown_log_lines).
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from urllib.parse import urlsplit, urlunsplit

LOCAL_HOSTS = {"127.0.0.1", "localhost", "0.0.0.0", "::1"}
MAX_URL_LENGTH = 2048

# Written to the log of an opted-in service at each start, so the address from
# an earlier run (whose token no longer works) is never picked up.
START_MARKER = "=== AI Control Centre started "

_ANY_URL = re.compile(r"https?://[^\s\"'<>)\]]+")
_SECRET_PAIR = re.compile(r"(?i)([\w-]*(?:token|key|secret|password|passwd))(\s*[=:]\s*)(\S+)")
_BEARER = re.compile(r"(?i)\b(bearer\s+)(\S+)")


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


def start_marker(name: str, when: str) -> str:
    return f"\n{START_MARKER}{name} at {when} ===\n"


def lines_since_last_start(lines: Iterable[str]) -> list[str]:
    """The log lines of the most recent run (everything, if no marker is present)."""
    collected = list(lines)
    for index in range(len(collected) - 1, -1, -1):
        if collected[index].startswith(START_MARKER):
            return collected[index + 1 :]
    return collected


def _local_endpoint(url: str) -> tuple[str, int | None] | None:
    parts = urlsplit(url)
    if parts.scheme not in {"http", "https"} or parts.hostname not in LOCAL_HOSTS:
        return None
    try:
        port = parts.port
    except ValueError:
        return None
    return parts.scheme, port


def find_login_url(lines: Iterable[str], open_url: str) -> str | None:
    """The most recent address in ``lines`` that carries a login token.

    Only an address on the same port as ``open_url`` counts, and only if it
    adds a path, query or fragment (the token) to the plain address. A
    0.0.0.0 or localhost host is rewritten to 127.0.0.1. Returns None when
    there is none, so the caller can fall back to the plain address.
    """
    wanted = _local_endpoint(open_url)
    if wanted is None:
        return None
    found: str | None = None
    for line in lines:
        for match in _ANY_URL.finditer(line):
            candidate = match.group(0).rstrip(".,;:!?")
            if len(candidate) > MAX_URL_LENGTH:
                continue
            endpoint = _local_endpoint(candidate)
            if endpoint is None or endpoint != wanted:
                continue
            parts = urlsplit(candidate)
            if parts.path in ("", "/") and not parts.query and not parts.fragment:
                continue  # the plain address, no token
            port = f":{parts.port}" if parts.port is not None else ""
            found = urlunsplit((parts.scheme, f"127.0.0.1{port}", parts.path, parts.query, parts.fragment))
    return found


def shown_log_lines(opted_in: bool, lines: Iterable[str]) -> list[str]:
    """Log lines for a person to read: login addresses are hidden for opted-in services."""
    shown = list(lines)
    if not opted_in:
        return shown
    return [
        "(Login addresses are hidden here. Use Open to sign in.)",
        *(redact(line) for line in shown),
    ]
