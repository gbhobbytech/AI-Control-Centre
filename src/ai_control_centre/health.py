from __future__ import annotations

import json
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass

from .domain import HealthCheckConfig


@dataclass(frozen=True)
class HealthResult:
    ok: bool
    detail: str
    status_code: int | None = None


def check_http(config: HealthCheckConfig) -> HealthResult:
    request = urllib.request.Request(config.url, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=config.request_timeout) as response:
            status = response.getcode()
            body = response.read(64 * 1024).decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        # A configured authentication challenge can be a valid readiness signal
        # for a protected local web interface. Other HTTP errors remain failures.
        if exc.code != config.expected_status or config.body_contains:
            return HealthResult(False, f"HTTP {exc.code}", exc.code)
        return HealthResult(True, f"HTTP {exc.code} (authentication required)", exc.code)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return HealthResult(False, f"connection failed: {exc}")

    if status != config.expected_status:
        return HealthResult(False, f"expected HTTP {config.expected_status}, got {status}", status)

    if config.body_contains and config.body_contains not in body:
        return HealthResult(False, f"response did not contain {config.body_contains!r}", status)

    return HealthResult(True, f"HTTP {status}", status)


def wait_until_ready(config: HealthCheckConfig, process_is_alive) -> HealthResult:
    deadline = time.monotonic() + config.startup_timeout
    last = HealthResult(False, "not checked")

    while time.monotonic() < deadline:
        if not process_is_alive():
            return HealthResult(False, "process exited before readiness")

        last = check_http(config)
        if last.ok:
            return last
        time.sleep(config.retry_interval)

    return HealthResult(False, f"startup timeout; last health result: {last.detail}")


def served_model_paths(health_url: str, timeout: float = 2.0) -> set[str]:
    """Model files an OpenAI-compatible llama-server at the same address reports.

    Reads GET /v1/models on the host and port of health_url. llama-server
    reports the path given with -m (unless an --alias hides it). Returns an
    empty set when the server cannot be asked; callers then treat the model
    as unknown.
    """
    parsed = urllib.parse.urlsplit(health_url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return set()
    url = f"{parsed.scheme}://{parsed.netloc}/v1/models"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, method="GET"), timeout=timeout) as response:
            payload = json.loads(response.read(256 * 1024).decode("utf-8", errors="replace"))
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return set()
    found: set[str] = set()
    for key, field in (("data", "id"), ("models", "model"), ("models", "name")):
        for item in payload.get(key, []) if isinstance(payload, dict) else []:
            value = item.get(field) if isinstance(item, dict) else None
            if isinstance(value, str) and value:
                found.add(value)
    return found


def url_endpoint(url: str) -> tuple[str, int] | None:
    """Host and port an HTTP(S) URL connects to, or None if it has no host."""
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return None
    try:
        port = parsed.port
    except ValueError:
        return None
    if port is None:
        port = 443 if parsed.scheme == "https" else 80
    return parsed.hostname, port


def port_accepts_connections(host: str, port: int, timeout: float = 0.5) -> bool:
    """True when something is listening on host:port."""
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False
