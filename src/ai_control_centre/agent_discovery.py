"""Find agent tools (DeepSeek Harness, OpenCode, ...) that are already installed.

Each agent preset says what its program is called and where it is usually
installed. Discovery looks for that program and reports one of four states for
the agent: already set up in Control Centre, found and ready to add, found but
not usable, or not installed (with the preset's install hint).

Like the llama.cpp and ComfyUI discovery in discovery.py, this only inspects
files. It never runs an agent, never runs the runtime an agent needs (so it
cannot check a Node version), and never installs anything. Looking at an
agent's first line is enough to see which runtime it needs and whether that
runtime is present.
"""

from __future__ import annotations

import glob
import os
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from .discovery import (
    SOURCE_COMMON,
    SOURCE_CONFIGURED,
    SOURCE_PATH,
    SOURCE_USER,
    _expand,
    _is_program,
    _same_place,
    portable_path,
)
from .domain import ProcessServiceConfig, ServiceConfig
from .presets import ServicePreset, list_agent_presets

# Overall state of one agent.
CONFIGURED = "configured"      # already in services.toml
FOUND = "found"                # installed and ready to add
PROBLEM = "problem"            # something was found but cannot be used
NOT_INSTALLED = "not installed"

# Where runtimes such as Node usually live when the desktop launcher's PATH
# does not include them. Folders may use * to match a version.
RUNTIME_FOLDERS: tuple[str, ...] = (
    "/usr/local/bin",
    "/usr/bin",
    "~/.local/bin",
    "~/.volta/bin",
    "~/.nvm/versions/node/*/bin",
    "~/.local/share/fnm/node-versions/*/installation/bin",
    "~/.local/share/*/node-*/bin",
)


@dataclass(frozen=True)
class AgentInstall:
    """One candidate copy of an agent's program."""

    path: Path
    source: str
    problems: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()
    # The runtime the program asks for in its first line (for example "node"),
    # and the folder it was found in. None when the program needs no runtime.
    runtime: str | None = None
    runtime_dir: Path | None = None
    recommended: bool = False

    @property
    def usable(self) -> bool:
        return not self.problems

    def preset_values(self, preset: ServicePreset, home: Path | None = None) -> dict[str, str]:
        """The preset values that discovery can fill in.

        Values it cannot know, such as the folder the agent works in, are left
        out for the user to choose.
        """
        if not self.usable:
            raise ValueError(f"{self.path} cannot be used: {'; '.join(self.problems)}")
        values = {"executable": portable_path(self.path, home)}
        if self.runtime and self.runtime_dir is not None:
            name = f"{self.runtime}_bin_dir"
            if name in preset.variables:
                values[name] = portable_path(self.runtime_dir, home)
        return values


@dataclass(frozen=True)
class AgentDiscovery:
    """What was found for one agent preset."""

    preset: ServicePreset
    configured: bool
    installs: tuple[AgentInstall, ...]

    @property
    def recommended(self) -> AgentInstall | None:
        return next((item for item in self.installs if item.recommended), None)

    @property
    def state(self) -> str:
        if self.configured:
            return CONFIGURED
        if self.recommended is not None:
            return FOUND
        return PROBLEM if self.installs else NOT_INSTALLED


def _home(home: Path | None) -> Path:
    return home if home is not None else Path.home()


def _first_line(path: Path) -> str:
    try:
        with path.open("rb") as fh:
            return fh.readline(256).decode("utf-8", errors="replace").strip()
    except OSError:
        return ""


def script_runtime(path: Path) -> str | None:
    """The runtime named in a '#!/usr/bin/env <runtime>' line, if any."""
    line = _first_line(path)
    if not line.startswith("#!"):
        return None
    words = line[2:].split()
    if not words or Path(words[0]).name != "env":
        return None
    for word in words[1:]:
        if not word.startswith("-") and "=" not in word:
            return word
    return None


def _version_key(path: str) -> list[tuple[int, str]]:
    """Sort v9 before v22: compare the numbers in a path as numbers."""
    return [(int(part), "") if part.isdigit() else (-1, part) for part in re.split(r"(\d+)", path) if part]


def find_runtime(name: str, *, home: Path | None = None, path_env: str | None = None) -> Path | None:
    """The folder that holds a runtime program, looking on PATH first."""
    search_path = os.environ.get("PATH", "") if path_env is None else path_env
    folders: list[Path] = [Path(folder) for folder in search_path.split(os.pathsep) if folder]
    for entry in RUNTIME_FOLDERS:
        expanded = str(_expand(entry, home))
        # Prefer the newest version when several are installed.
        matches = sorted(glob.glob(expanded), key=_version_key, reverse=True) if "*" in expanded else [expanded]
        folders.extend(Path(match) for match in matches)
    for folder in folders:
        candidate = folder / name
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return folder
    return None


def validate_agent_program(
    path: Path | str,
    source: str = SOURCE_USER,
    *,
    home: Path | None = None,
    path_env: str | None = None,
) -> AgentInstall:
    """Check an agent program and explain anything that would stop it starting."""
    program = _expand(path, home)
    problems: list[str] = []
    runtime: str | None = None
    runtime_dir: Path | None = None
    if not program.exists():
        problems.append(f"{program} does not exist")
    elif program.is_dir():
        problems.append(f"{program} is a folder; choose the program inside it")
    elif not os.access(program, os.X_OK):
        problems.append(f"{program} is not executable (check its permissions)")
    elif not _is_program(program):
        problems.append(f"{program} is not a program")
    else:
        runtime = script_runtime(program)
        if runtime is not None:
            runtime_dir = find_runtime(runtime, home=home, path_env=path_env)
            if runtime_dir is None:
                problems.append(
                    f"{program.name} needs {runtime}, which was not found. "
                    f"Install {runtime}, then check again"
                )
    return AgentInstall(
        path=program,
        source=source,
        problems=tuple(problems),
        runtime=runtime,
        runtime_dir=runtime_dir,
    )


def find_agent_installs(
    preset: ServicePreset,
    *,
    home: Path | None = None,
    configured: Iterable[Path] = (),
    path_env: str | None = None,
) -> list[AgentInstall]:
    """Candidates for an agent's program: configured path, then PATH, then known folders.

    A configured path that no longer exists is reported, so the user can see
    why a current setup fails. Other candidates are listed only if they exist.
    """
    if preset.agent is None:
        raise ValueError(f"Preset '{preset.id}' does not describe an agent")
    names = preset.agent.executable_names

    def check(path: Path, source: str) -> AgentInstall:
        return validate_agent_program(path, source, home=home, path_env=path_env)

    found = [check(path, SOURCE_CONFIGURED) for path in configured]

    search_path = os.environ.get("PATH", "") if path_env is None else path_env
    for folder in search_path.split(os.pathsep):
        for name in names:
            candidate = Path(folder) / name if folder else None
            if candidate is not None and candidate.is_file():
                found.append(check(candidate, SOURCE_PATH))

    for entry in preset.agent.search_paths:
        folder = _expand(entry, home)
        for name in names:
            candidate = folder / name
            if candidate.is_file():
                found.append(check(candidate, SOURCE_COMMON))

    unique: list[AgentInstall] = []
    for item in found:
        if not any(_same_place(item.path, seen.path) for seen in unique):
            unique.append(item)
    for index, item in enumerate(unique):
        if item.usable:
            unique[index] = AgentInstall(**{**item.__dict__, "recommended": True})
            break
    return unique


def _configured_program(service: ServiceConfig | None) -> list[Path]:
    return [service.executable] if isinstance(service, ProcessServiceConfig) else []


def discover_agents(
    services: Mapping[str, ServiceConfig] | None = None,
    *,
    home: Path | None = None,
    path_env: str | None = None,
    presets: Mapping[str, ServicePreset] | None = None,
) -> tuple[AgentDiscovery, ...]:
    """Look for every bundled agent. Changes nothing and runs nothing."""
    services = services or {}
    presets = list_agent_presets() if presets is None else presets
    results: list[AgentDiscovery] = []
    for preset in presets.values():
        service = services.get(preset.service_id)
        results.append(
            AgentDiscovery(
                preset=preset,
                configured=service is not None,
                installs=tuple(
                    find_agent_installs(
                        preset,
                        home=home,
                        configured=_configured_program(service),
                        path_env=path_env,
                    )
                ),
            )
        )
    return tuple(results)
