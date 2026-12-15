"""Logic behind "Add an Agent" (no Tk, so it can be tested).

The screens in agent_ui.py show and edit an AddAgentSession; every decision
lives here. The flow is:

  1. choices  - agents found on this machine (from agent presets and
                discovery), agents not yet installed, and "Something else".
  2. details  - the one thing discovery cannot know (the folder the agent works
                in) or, for "Something else", a name, a program and how it is used.
  3. try it   - agent_trial starts the agent once and reports in plain words.
  4. add      - the agent becomes a PendingAgent. Nothing is written until the
                Setup Wizard or Settings is saved, which calls
                apply_pending_agents().

The agent's program, folder and (for "Something else") launch style are the
only things asked. Cloud access, API keys and provider settings are set up
inside the agent itself and never appear here.
"""

from __future__ import annotations

import re
import shlex
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .agent_discovery import (
    CONFIGURED,
    FOUND,
    NOT_INSTALLED,
    PROBLEM,
    AgentDiscovery,
    discover_agents,
    validate_agent_program,
)
from .agent_trial import TrialResult
from .config import load_services
from .discovery import portable_path
from .domain import HarnessConfig, ProcessServiceConfig, ServiceConfig
from .preferences import write_toml_atomic
from .presets import (
    LAUNCH_STYLES,
    PresetError,
    ServicePreset,
    agent_harness_for,
    apply_preset,
    parse_preset,
)

CUSTOM = "custom"

LAUNCH_LABELS = {
    "terminal": "Open it in a terminal window",
    "browser": "Open it in my web browser",
    "background": "Run it in the background (other tools connect to it)",
}


class AgentFlowError(ValueError):
    def __init__(self, issues: Sequence[str]):
        self.issues = tuple(issues)
        super().__init__("; ".join(issues))


@dataclass(frozen=True)
class PendingAgent:
    """An agent the user has chosen to add, waiting for Save."""

    preset: ServicePreset
    values: Mapping[str, str]
    service_id: str
    harness: HarnessConfig

    @property
    def display_name(self) -> str:
        return self.harness.display_name


@dataclass(frozen=True)
class AgentChoice:
    key: str
    title: str
    state: str  # CONFIGURED, FOUND, PROBLEM, NOT_INSTALLED, or CUSTOM
    detail: str
    preset: ServicePreset | None = None
    discovery: AgentDiscovery | None = None

    @property
    def can_continue(self) -> bool:
        return self.state in (FOUND, CUSTOM)


@dataclass
class CustomAgent:
    name: str = ""
    program: str = ""
    arguments: str = ""
    workspace: str = ""
    launch: str = "terminal"
    uses_local_model: bool = True
    port: str = ""
    # What a trial learned about the agent's web page.
    page_status: int | None = None


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_") or "agent"


def local_llm_service_id(services: Mapping[str, ServiceConfig], prompt_service: str | None = None) -> str | None:
    """The service that serves the local model (a process with a {model.*} placeholder)."""
    for service_id, service in services.items():
        if service_id != prompt_service and isinstance(service, ProcessServiceConfig) and service.uses_model:
            return service_id
    return None


def apply_pending_agents(config_dir: Path, pending: Sequence[PendingAgent]) -> None:
    """Add each pending agent's service to services.toml. Harnesses are saved by the caller.

    An existing service with the same id is never changed (see presets.py).
    """
    for agent in pending:
        apply_preset(config_dir, agent.preset, agent.values, agent.service_id)


def load_service_config(
    preset: ServicePreset, values: Mapping[str, str], service_id: str
) -> ServiceConfig:
    """The service an agent preset describes, for trying it before it is added."""
    table = dict(preset.render(values))
    table.pop("dependencies", None)  # a trial starts the agent alone
    with tempfile.TemporaryDirectory(prefix="acc-agent-") as folder:
        path = Path(folder) / "services.toml"
        write_toml_atomic(path, {"services": {service_id: table}})
        try:
            return load_services(path)[service_id]
        except Exception as exc:  # noqa: BLE001 - configuration error shown to the user
            raise AgentFlowError([f"This agent's settings are not valid: {exc}"]) from exc


class AddAgentSession:
    def __init__(
        self,
        services: Mapping[str, ServiceConfig],
        harnesses: Mapping[str, HarnessConfig],
        *,
        pending: Sequence[PendingAgent] = (),
        prompt_service: str | None = None,
        home: Path | None = None,
        path_env: str | None = None,
        presets: Mapping[str, ServicePreset] | None = None,
    ):
        self.services = dict(services)
        self.harnesses = dict(harnesses)
        self.pending = tuple(pending)
        self.home = home
        self.path_env = path_env
        self._presets = presets
        self.llm_service = local_llm_service_id(self.services, prompt_service)
        self.selected: str | None = None
        self.workspace = ""
        self.custom = CustomAgent()
        self.discoveries: tuple[AgentDiscovery, ...] = ()
        self.refresh()

    # --- Step 1: choices ---------------------------------------------------------

    def refresh(self) -> None:
        """Look again for installed agents (the "Check again" button)."""
        known = dict(self.services)
        for agent in self.pending:
            known.setdefault(agent.service_id, _placeholder_service(agent.service_id, agent.values.get("executable", "")))
        self.discoveries = discover_agents(known, home=self.home, path_env=self.path_env, presets=self._presets)

    def choices(self) -> list[AgentChoice]:
        order = {FOUND: 0, CONFIGURED: 1, PROBLEM: 2, NOT_INSTALLED: 3}
        items = [self._choice(item) for item in sorted(self.discoveries, key=lambda d: order[d.state])]
        items.append(
            AgentChoice(
                CUSTOM,
                "Something else…",
                CUSTOM,
                "Add any other agent or tool that runs on this computer.",
            )
        )
        return items

    def _choice(self, item: AgentDiscovery) -> AgentChoice:
        preset = item.preset
        if item.state == CONFIGURED:
            detail = "Already set up. Choose it from the list of agents."
        elif item.state == FOUND:
            detail = "Found at " + portable_path(item.recommended.path, self.home)
        elif item.state == PROBLEM:
            detail = "Found, but: " + item.installs[0].problems[0]
        else:
            detail = "Not installed yet."
        return AgentChoice(preset.id, preset.display_name, item.state, detail, preset, item)

    def choice(self, key: str) -> AgentChoice:
        for item in self.choices():
            if item.key == key:
                return item
        raise KeyError(key)

    def select(self, key: str) -> AgentChoice:
        choice = self.choice(key)
        self.selected = key
        return choice

    def existing_harness(self, key: str) -> str | None:
        """For an agent that is already set up: the harness to use."""
        choice = self.choice(key)
        if choice.preset is None:
            return None
        service_id = choice.preset.service_id
        return next((hid for hid, h in self.harnesses.items() if service_id in h.services), None)

    def configured_harness(self, key: str) -> HarnessConfig:
        """The harness for an agent that is already set up, made if it has none yet."""
        choice = self.choice(key)
        if choice.preset is None:
            raise AgentFlowError(["Choose an agent from the list."])
        existing = self.existing_harness(key)
        if existing is not None:
            return self.harnesses[existing]
        return agent_harness_for(choice.preset, choice.preset.service_id)

    # --- Step 2: details -----------------------------------------------------------

    @property
    def is_custom(self) -> bool:
        return self.selected == CUSTOM

    def _current_choice(self) -> AgentChoice:
        if self.selected is None:
            raise AgentFlowError(["Choose an agent first."])
        return self.choice(self.selected)

    def issues(self, *, for_trial: bool = False) -> list[str]:
        """Plain-language reasons the agent cannot be added (or tried) yet. Empty when ready.

        A web tool's address is only needed to add it: a trial can find it.
        """
        choice = self._current_choice()
        problems: list[str] = []
        if self.is_custom:
            problems.extend(self._custom_issues(for_trial))
        else:
            if not choice.can_continue:
                problems.append(choice.detail)
            problems.extend(self._workspace_issues(self.workspace))
            assert choice.preset is not None
            if choice.preset.agent and choice.preset.agent.uses_local_model:
                problems.extend(self._local_model_issues())
        return problems

    def _workspace_issues(self, text: str) -> list[str]:
        if not text.strip():
            return ["Choose the folder the agent should work in."]
        folder = Path(text).expanduser()
        if not folder.is_dir():
            return [f"The folder {text} does not exist."]
        return []

    def _local_model_issues(self) -> list[str]:
        if self.llm_service is None:
            return [
                "This agent uses your local model, but no llama.cpp server is set up yet. "
                "Set up Coding or Chat first, or choose an agent that manages its own model."
            ]
        return []

    def _custom_issues(self, for_trial: bool = False) -> list[str]:
        c = self.custom
        problems: list[str] = []
        if not c.name.strip():
            problems.append("Give the agent a name.")
        if not c.program.strip():
            problems.append("Choose the agent's program.")
        else:
            problems.extend(validate_agent_program(c.program, home=self.home, path_env=self.path_env).problems)
        problems.extend(self._workspace_issues(c.workspace))
        try:
            arguments = shlex.split(c.arguments)
        except ValueError as exc:
            problems.append(f"The extra options could not be read: {exc}.")
            arguments = []
        if any("{preset." in a or "{model." in a for a in arguments):
            problems.append("The extra options cannot contain {preset. or {model. text.")
        if c.launch not in LAUNCH_STYLES:
            problems.append("Choose how the agent opens.")
        if c.port.strip() and not (c.port.strip().isdigit() and 1 <= int(c.port) <= 65535):
            problems.append("The port must be a number from 1 to 65535.")
        elif c.launch == "browser" and not c.port.strip() and not for_trial:
            problems.append("Try the agent first so its web address can be found, or enter its port.")
        if c.uses_local_model:
            problems.extend(self._local_model_issues())
        return problems

    # --- Building ---------------------------------------------------------------------

    def _unique_id(self, base: str) -> str:
        taken = set(self.services) | set(self.harnesses) | {p.service_id for p in self.pending}
        candidate, suffix = base, 2
        while candidate in taken:
            candidate = f"{base}_{suffix}"
            suffix += 1
        return candidate

    def _custom_preset(self, *, for_trial: bool = False) -> tuple[ServicePreset, str, dict[str, str]]:
        c = self.custom
        service_id = self._unique_id(_slug(c.name))
        values = {"executable": c.program.strip(), "workspace": c.workspace.strip()}
        variables: dict[str, Any] = {
            "executable": {"description": "The agent's program", "kind": "path"},
            "workspace": {"description": "The agent's working folder", "kind": "path"},
        }
        service: dict[str, Any] = {
            "display_name": c.name.strip(),
            "type": "terminal" if c.launch == "terminal" else "process",
            "executable": "{preset.executable}",
            "cwd": "{preset.workspace}",
            "args": shlex.split(c.arguments),
            "stop_timeout": 10,
            "gpu": False,
        }
        if c.uses_local_model and not for_trial:
            variables["llm_service"] = {"description": "The local model server", "default": self.llm_service or "llama"}
            service["dependencies"] = ["{preset.llm_service}"]
        if c.launch == "browser" and c.port.strip():
            variables["port"] = {"description": "The agent's web port", "kind": "port"}
            values["port"] = c.port.strip()
            service["open_url"] = "http://127.0.0.1:{preset.port}"
            if c.page_status is not None:
                service["health"] = {
                    "url": "http://127.0.0.1:{preset.port}/",
                    "expected_status": c.page_status,
                    "retry_interval": 1.0,
                    "startup_timeout": 60.0,
                    "request_timeout": 2.0,
                }
        # Until its address is known, a web tool is tried as a plain program and
        # the trial looks for the page itself.
        launch = "background" if c.launch == "browser" and not c.port.strip() else c.launch
        data = {
            "preset": {
                "id": f"custom-{service_id}",
                "display_name": c.name.strip(),
                "version": 1,
                "service_id": service_id,
                "variables": variables,
            },
            "agent": {"launch": launch, "uses_local_model": c.uses_local_model},
            "service": service,
        }
        try:
            return parse_preset(data, "custom agent"), service_id, values
        except PresetError as exc:
            raise AgentFlowError([str(exc)]) from exc

    def _chosen_preset(self) -> tuple[ServicePreset, str, dict[str, str]]:
        choice = self._current_choice()
        if self.is_custom:
            return self._custom_preset()
        assert choice.preset is not None and choice.discovery is not None
        install = choice.discovery.recommended
        if install is None:
            raise AgentFlowError([choice.detail])
        values = install.preset_values(choice.preset, self.home)
        values["workspace"] = portable_path(Path(self.workspace).expanduser(), self.home)
        if "llm_service" in choice.preset.variables and self.llm_service:
            values["llm_service"] = self.llm_service
        return choice.preset, choice.preset.service_id, values

    def build(self) -> PendingAgent:
        problems = self.issues()
        if problems:
            raise AgentFlowError(problems)
        preset, service_id, values = self._chosen_preset()
        try:
            preset.render(values)  # checks every value before anything is saved
        except PresetError as exc:
            raise AgentFlowError([str(exc)]) from exc
        return PendingAgent(preset, values, service_id, agent_harness_for(preset, service_id))

    # --- Step 3: try it ----------------------------------------------------------------

    def trial_inputs(self) -> tuple[ServiceConfig, str]:
        """The service to try and how it is used, once the details are valid."""
        problems = self.issues(for_trial=True)
        if problems:
            raise AgentFlowError(problems)
        if self.is_custom:
            preset, service_id, values = self._custom_preset(for_trial=True)
            launch = self.custom.launch
        else:
            preset, service_id, values = self._chosen_preset()
            assert preset.agent is not None
            launch = preset.agent.launch
        return load_service_config(preset, values, service_id), launch

    def record_trial(self, result: TrialResult) -> None:
        """Keep what a trial learned about a custom agent's web page."""
        if not self.is_custom or self.custom.launch != "browser" or not result.ok:
            return
        if result.address:
            self.custom.port = result.address.rsplit(":", 1)[-1]
            self.custom.page_status = result.status_code


def _placeholder_service(service_id: str, executable: str) -> ProcessServiceConfig:
    """Stands in for a pending agent's service so discovery treats it as set up."""
    return ProcessServiceConfig(
        id=service_id, display_name=service_id, executable=Path(executable).expanduser(), args=(), cwd=Path("/"),
    )
