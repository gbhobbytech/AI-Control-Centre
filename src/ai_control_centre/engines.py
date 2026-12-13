"""llama.cpp inference engines: which installation a model runs with, and what it supports.

The main llama.cpp service names one llama-server: the *default engine*.
Further installations are listed in settings.toml:

    [engines.llama_cpp_qwen4]
    display_name = "llama.cpp-qwen4"
    executable = "~/ai/apps/llama.cpp-qwen4/build/bin/llama-server"

and a model chooses one with ``engine = "llama_cpp_qwen4"`` in models.toml.
A model without ``engine`` (every configuration before v1.3) keeps using the
service's own program.

Capabilities are read from ``llama-server --help`` so that settings an older
build does not understand are refused with a clear message instead of a
failed launch. Unlike installation discovery this does run the program, but
only with --help, with GPUs hidden, and the answer is cached per file.
"""

from __future__ import annotations

import os
import re
import subprocess
import threading
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Mapping

from .domain import DEFAULT_ENGINE_ID, EngineConfig, ModelConfig, ProcessServiceConfig


class EngineError(RuntimeError):
    pass


def default_engine(service: ProcessServiceConfig) -> EngineConfig:
    return EngineConfig(
        id=DEFAULT_ENGINE_ID,
        display_name=engine_label(service.executable),
        executable=service.executable,
        cwd=service.cwd,
    )


def engine_label(executable: Path) -> str:
    """A short name for an installation: its llama.cpp folder name."""
    folder = executable.parent
    if folder.name == "bin" and folder.parent.name == "build":
        return folder.parent.parent.name
    return folder.name or str(executable)


def resolve_engine(
    service: ProcessServiceConfig,
    model: ModelConfig | None,
    engines: Mapping[str, EngineConfig],
) -> EngineConfig:
    """The engine a model runs with on a llama.cpp service."""
    engine_id = model.engine if model is not None else None
    if engine_id in (None, DEFAULT_ENGINE_ID):
        return default_engine(service)
    try:
        return engines[engine_id]
    except KeyError:
        raise EngineError(
            f"{model.display_name} is set to use the inference engine '{engine_id}', which is not configured. "
            "Choose another engine for it in Model tuning."
        ) from None


def with_engine(service: ProcessServiceConfig, engine: EngineConfig) -> ProcessServiceConfig:
    if engine.id == DEFAULT_ENGINE_ID:
        return service
    return replace(service, executable=engine.executable, cwd=engine.cwd)


def engine_problem(engine: EngineConfig) -> str | None:
    """Why an engine cannot be started, or None."""
    from .discovery import portable_path

    if not engine.executable.is_file():
        return f"{engine.display_name}: llama-server not found at {portable_path(engine.executable)}."
    if not os.access(engine.executable, os.X_OK):
        return f"{engine.display_name}: {portable_path(engine.executable)} is not executable."
    if not engine.cwd.is_dir():
        return f"{engine.display_name}: folder not found: {portable_path(engine.cwd)}."
    return None


def new_engine_id(executable: Path, existing: Mapping[str, EngineConfig]) -> str:
    base = re.sub(r"[^a-z0-9]+", "_", engine_label(executable).lower()).strip("_") or "llama_cpp"
    if base == DEFAULT_ENGINE_ID:
        base = "llama_cpp_default"
    candidate, suffix = base, 2
    while candidate in existing:
        candidate = f"{base}_{suffix}"
        suffix += 1
    return candidate


# --- Capabilities ---------------------------------------------------------------


@dataclass(frozen=True)
class EngineCapabilities:
    display_name: str
    flags: frozenset[str] = frozenset()
    known: bool = False
    version: str | None = None
    # True when --flash-attn takes on|off|auto (newer builds); older builds
    # use a bare switch.
    flash_attn_value: bool = True
    detail: str = ""

    def supports(self, flag: str) -> bool:
        """Unknown capabilities never block a launch; llama.cpp reports the error itself."""
        return not self.known or flag in self.flags


_FLAG = re.compile(r"(?<![\w-])(--?[A-Za-z][\w-]*)")
_cache: dict[tuple[str, int, int], EngineCapabilities] = {}
_lock = threading.Lock()


def _option_part(line: str) -> str:
    """The option names and value placeholders at the start of a help line.

    "-tb,   --threads-batch N    number of threads ..." gives
    "-tb, --threads-batch N". Placeholders are upper case (N, FILE) or
    bracketed ([on|off|auto], {none,layer}); the first ordinary word starts
    the description.
    """
    kept: list[str] = []
    for token in line.split():
        bare = token.rstrip(",")
        if (
            token.startswith("-")
            or token.startswith(("[", "{", "<"))
            or (bare and not any(ch.islower() for ch in bare))
            or "," in bare
        ):
            kept.append(token)
            continue
        break
    return " ".join(kept)


def parse_help(text: str, display_name: str = "llama.cpp", version: str | None = None) -> EngineCapabilities:
    """Option names from llama-server --help output."""
    flags: set[str] = set()
    flash_value = True
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped.startswith("-"):
            continue
        options = _option_part(stripped)
        flags.update(_FLAG.findall(options))
        if "--flash-attn" in options:
            flash_value = bool(re.search(r"--flash-attn\s*(\[|[A-Z<]|on\b)", options))
    return EngineCapabilities(
        display_name=display_name,
        flags=frozenset(flags),
        known=bool(flags),
        version=version,
        flash_attn_value=flash_value,
        detail="" if flags else "no options were found in --help",
    )


def _run(executable: Path, argument: str, timeout: float) -> str:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""  # never touch the GPU just to read help
    env["HIP_VISIBLE_DEVICES"] = ""
    completed = subprocess.run(
        [str(executable), argument],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=timeout,
        env=env,
        cwd=str(executable.parent),
        check=False,
    )
    return completed.stdout.decode("utf-8", errors="replace")


def engine_capabilities(engine: EngineConfig, *, timeout: float = 20.0) -> EngineCapabilities:
    """What the engine's llama-server accepts. Cached until the file changes."""
    try:
        stat = engine.executable.stat()
    except OSError as exc:
        return EngineCapabilities(engine.display_name, detail=f"cannot read program: {exc}")
    key = (str(engine.executable.resolve()), stat.st_mtime_ns, stat.st_size)
    with _lock:
        cached = _cache.get(key)
    if cached is not None:
        return replace(cached, display_name=engine.display_name)
    try:
        help_text = _run(engine.executable, "--help", timeout)
    except (OSError, subprocess.SubprocessError) as exc:
        return EngineCapabilities(engine.display_name, detail=f"could not read --help: {exc}")
    version = None
    try:
        version_text = _run(engine.executable, "--version", timeout)
        match = re.search(r"version:\s*(.+)", version_text)
        version = match.group(1).strip() if match else None
    except (OSError, subprocess.SubprocessError):
        pass
    capabilities = parse_help(help_text, engine.display_name, version)
    if capabilities.known:
        with _lock:
            _cache[key] = capabilities
    return capabilities


def clear_capability_cache() -> None:
    with _lock:
        _cache.clear()
