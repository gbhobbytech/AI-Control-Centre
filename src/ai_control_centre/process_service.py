from __future__ import annotations

import os
import signal
import subprocess
import time
import webbrowser
from datetime import datetime
from dataclasses import replace
from pathlib import Path

from .domain import ProcessServiceConfig, ServiceState
from .login_link import find_login_url, lines_since_last_start, start_marker
from .health import HealthResult, check_http, port_accepts_connections, url_endpoint, wait_until_ready
from .runtime import (
    ProcessRecord,
    RuntimeStore,
    command_hash,
    proc_executable,
    proc_cmdline,
    proc_start_ticks,
    record_matches_process,
)
from .service_base import ServiceStatus


def _reap(pid: int, wait: float = 0.0) -> None:
    """Collect a stopped child's exit status so it does not linger as a zombie.

    Only affects processes this program started in this session; anything
    else raises ChildProcessError and is ignored. A process that is still
    exiting becomes collectable a moment later, so wait briefly when asked.
    """
    deadline = time.monotonic() + wait
    while True:
        try:
            done, _status = os.waitpid(pid, os.WNOHANG)
        except (ChildProcessError, OSError):
            return
        if done == pid or time.monotonic() >= deadline:
            return
        time.sleep(0.01)


class ProcessService:
    def __init__(
        self,
        config: ProcessServiceConfig,
        runtime_store: RuntimeStore,
        log_dir: Path,
        model_id: str | None = None,
        launch_mode: str | None = None,
    ):
        self.config = config
        self.runtime_store = runtime_store
        self.log_dir = log_dir
        self.model_id = model_id
        self.launch_mode = launch_mode
        self.log_dir.mkdir(parents=True, exist_ok=True)
        # Set by open(): a short explanation when the login address could not be used.
        self.last_open_note: str | None = None

    @property
    def id(self) -> str:
        return self.config.id

    @property
    def display_name(self) -> str:
        return self.config.display_name

    @property
    def log_path(self) -> Path:
        return self.log_dir / f"{self.config.id}.log"

    def _owned_record(self) -> ProcessRecord | None:
        record = self.runtime_store.load_process(self.config.id)
        if record is None:
            return None
        if record_matches_process(record):
            return record
        self.runtime_store.delete(self.config.id)
        return None

    def _health(self) -> HealthResult | None:
        if self.config.health is None:
            return None
        return check_http(self.config.health)

    def status(self) -> ServiceStatus:
        record = self._owned_record()
        health = self._health()

        if record is not None:
            if health is None:
                return ServiceStatus(ServiceState.RUNNING_NOT_READY, "owned process is running", record.pid)
            if health.ok:
                return ServiceStatus(ServiceState.READY, health.detail, record.pid)
            return ServiceStatus(ServiceState.RUNNING_NOT_READY, health.detail, record.pid)

        if health is not None and health.ok:
            return ServiceStatus(
                ServiceState.EXTERNAL,
                f"health check passed but process is not launcher-owned: {health.detail}",
            )

        return ServiceStatus(ServiceState.STOPPED, health.detail if health else "no launcher-owned process")

    def _refuse_if_port_taken(self, current: ServiceStatus) -> None:
        """Do not start a second copy when the health port is already in use.

        The health check has already failed at this point (the service is not
        READY or EXTERNAL), so whatever is listening is either another program
        or another copy of this service that is not ready yet. Starting now
        would only fail to bind the port, or duplicate a GPU workload.
        """
        if self.config.health is None:
            return
        endpoint = url_endpoint(self.config.health.url)
        if endpoint is None or not port_accepts_connections(*endpoint):
            return
        host, port = endpoint
        raise RuntimeError(
            f"Port {port} on {host} is already in use, so {self.config.display_name} was not started. "
            f"Another program, or a copy of {self.config.display_name} that was started outside "
            "AI Control Centre and is not ready yet, is using it "
            f"(health check: {current.detail}). Stop that program or choose a different port."
        )

    def _rotate_log_if_needed(self) -> None:
        path = self.log_path
        if not path.exists() or path.stat().st_size <= self.config.log_max_bytes:
            return
        rotated = path.with_suffix(path.suffix + ".1")
        try:
            rotated.unlink()
        except FileNotFoundError:
            pass
        path.replace(rotated)

    def start(self) -> ServiceStatus:
        current = self.status()
        if current.state in {ServiceState.READY, ServiceState.RUNNING_NOT_READY}:
            if self.model_id is not None:
                record = self._owned_record()
                running_model = record.model_id if record is not None else None
                if running_model != self.model_id:
                    raise RuntimeError(
                        f"{self.config.display_name} is already running with model "
                        f"{running_model or 'unknown'}; requested {self.model_id}. "
                        "Stop the service before changing models."
                    )
            record = self._owned_record()
            if record is not None and record.command_sha256 != command_hash(self.config.command):
                raise RuntimeError('Launch settings changed; stop this service before applying them.')
            if current.state == ServiceState.RUNNING_NOT_READY and self.config.health is not None:
                result = wait_until_ready(self.config.health, lambda: self._owned_record() is not None)
                return ServiceStatus(ServiceState.READY if result.ok else ServiceState.ERROR, result.detail, current.pid)
            return current
        if current.state == ServiceState.EXTERNAL:
            raise RuntimeError(
                f"{self.config.display_name} appears to be running externally; refusing to claim ownership"
            )

        if not self.config.executable.exists():
            raise FileNotFoundError(f"Executable not found: {self.config.executable}")
        if not self.config.cwd.is_dir():
            raise FileNotFoundError(f"Working directory not found: {self.config.cwd}")
        self._refuse_if_port_taken(current)

        self._rotate_log_if_needed()
        env = os.environ.copy()
        env.update(self.config.environment)

        log_handle = self.log_path.open("ab", buffering=0)
        try:
            if self.config.open_url_from_log:
                # Lets open() ignore a login address printed by an earlier run.
                log_handle.write(
                    start_marker(self.config.display_name, datetime.now().isoformat(timespec="seconds")).encode()
                )
            process = subprocess.Popen(
                list(self.config.command),
                cwd=self.config.cwd,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                close_fds=True,
            )
        finally:
            log_handle.close()

        deadline = time.monotonic() + 2.0
        record: ProcessRecord | None = None
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(
                    f"{self.config.display_name} exited immediately with code {process.returncode}; see {self.log_path}"
                )
            try:
                record = ProcessRecord(
                    service_id=self.config.id,
                    pid=process.pid,
                    pgid=os.getpgid(process.pid),
                    sid=os.getsid(process.pid),
                    proc_start_ticks=proc_start_ticks(process.pid),
                    executable=proc_executable(process.pid),
                    command_sha256=command_hash(self.config.command),
                    process_command_sha256=command_hash(proc_cmdline(process.pid)),
                    model_id=self.model_id,
                    launch_mode=self.launch_mode,
                )
                break
            except (FileNotFoundError, ProcessLookupError, OSError):
                time.sleep(0.02)

        if record is None:
            process.terminate()
            raise RuntimeError(f"Could not establish safe process identity for {self.config.display_name}")

        if not (record.pid == record.pgid == record.sid):
            try:
                process.terminate()
            finally:
                raise RuntimeError(
                    f"Unsafe process ownership for {self.config.display_name}: "
                    f"pid={record.pid} pgid={record.pgid} sid={record.sid}"
                )

        self.runtime_store.save_process(record)

        if self.config.health is None:
            return ServiceStatus(
                ServiceState.RUNNING_NOT_READY,
                "process started; no health check configured",
                record.pid,
            )

        result = wait_until_ready(self.config.health, lambda: process.poll() is None)
        if result.ok:
            # A script wrapper can exec into an interpreter (e.g. Node.js),
            # changing /proc/<pid>/cmdline after the initial spawn. Once the
            # configured health check succeeds, refresh the live identity while
            # retaining the requested launch-command hash for change detection.
            try:
                record = replace(
                    record,
                    executable=proc_executable(process.pid),
                    process_command_sha256=command_hash(proc_cmdline(process.pid)),
                )
                self.runtime_store.save_process(record)
            except (OSError, ValueError, ProcessLookupError):
                return ServiceStatus(ServiceState.ERROR, "Could not verify process identity after readiness", record.pid)
            return ServiceStatus(ServiceState.READY, result.detail, record.pid)

        code = process.poll()
        detail = result.detail
        if code is not None:
            self.runtime_store.delete(self.config.id)
            detail += f" (exit code {code})"
        detail += f"; see {self.log_path}"
        return ServiceStatus(ServiceState.ERROR, detail, record.pid)

    def stop(self) -> ServiceStatus:
        record = self.runtime_store.load_process(self.config.id)
        if record is None:
            status = self.status()
            if status.state == ServiceState.EXTERNAL:
                raise RuntimeError(
                    f"{self.config.display_name} is externally started; refusing to stop it automatically"
                )
            return ServiceStatus(ServiceState.STOPPED, "no launcher-owned process")

        if not record_matches_process(record):
            self.runtime_store.delete(self.config.id)
            status = self.status()
            if status.state == ServiceState.EXTERNAL:
                raise RuntimeError(
                    "Saved ownership record is stale and a service is still externally reachable; not stopping it"
                )
            return ServiceStatus(ServiceState.STOPPED, "stale ownership record removed")

        if not (record.pid == record.pgid == record.sid):
            raise RuntimeError(
                f"Refusing group stop because ownership is unsafe: "
                f"pid={record.pid} pgid={record.pgid} sid={record.sid}"
            )

        os.killpg(record.pgid, signal.SIGTERM)
        deadline = time.monotonic() + self.config.stop_timeout
        while time.monotonic() < deadline:
            _reap(record.pid)
            if not record_matches_process(record):
                _reap(record.pid, wait=0.5)
                self.runtime_store.delete(self.config.id)
                return ServiceStatus(ServiceState.STOPPED, "stopped gracefully")
            time.sleep(0.1)

        os.killpg(record.pgid, signal.SIGKILL)
        hard_deadline = time.monotonic() + 2.0
        while time.monotonic() < hard_deadline:
            _reap(record.pid)
            if not record_matches_process(record):
                _reap(record.pid, wait=0.5)
                self.runtime_store.delete(self.config.id)
                return ServiceStatus(ServiceState.STOPPED, "forced stop after graceful timeout")
            time.sleep(0.1)

        raise RuntimeError(f"Failed to stop {self.config.display_name}; process group {record.pgid} remains")

    def logs(self, lines: int = 40) -> list[str]:
        if not self.log_path.exists():
            return [f"No log exists yet: {self.log_path}"]
        content = self.log_path.read_text(errors="replace").splitlines()
        return content[-max(lines, 0) :]

    def open(self) -> bool:
        self.last_open_note = None
        if not self.config.open_url:
            return False
        url = self.config.open_url
        if self.config.open_url_from_log:
            login = self._login_url()
            if login is not None:
                url = login  # used once, never stored or shown
            else:
                self.last_open_note = (
                    f"{self.config.display_name} has not printed a login address yet, so its plain page was opened. "
                    "If it asks you to sign in, wait a moment and choose Open again."
                )
        return bool(webbrowser.open(url))

    def _login_url(self) -> str | None:
        if not self.log_path.exists():
            return None
        lines = self.log_path.read_text(errors="replace").splitlines()
        return find_login_url(lines_since_last_start(lines), self.config.open_url or "")
