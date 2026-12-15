"""Reusable service presets.

A preset is a service definition from services.toml with {preset.NAME}
placeholders for machine-specific values such as installation paths and
ports. Presets ship with the application under ``presets/``.

Agent presets additionally carry an ``[agent]`` table that describes how a
tool is used (in a browser, in a terminal or in the background), whether it
needs the local model, how to recognise and install it. Applying one adds the
service and an Agent harness for it. Presets never contain provider settings,
API keys or other cloud configuration; those belong inside the agent itself.

Merge rule: a preset never changes a service the user already has. Applying
a preset either adds a service that does not exist yet (appended to
services.toml so existing comments and layout survive), or leaves the
existing service untouched and reports how it differs from the preset.
"""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any, Mapping

from .config import ConfigError, load_harnesses, load_services
from .domain import HarnessConfig
from .preferences import append_toml_table

_PLACEHOLDER = re.compile(r"\{preset\.([A-Za-z_][A-Za-z0-9_]*)\}")
_VARIABLE_KINDS = {"text", "path", "port"}

# How a person uses an agent once it is running:
#   browser    - it serves a web page that opens in the browser
#   terminal   - it runs in a terminal window you type into
#   background - it runs quietly and other tools connect to it
LAUNCH_STYLES = ("browser", "terminal", "background")


class PresetError(ValueError):
    pass


@dataclass(frozen=True)
class PresetVariable:
    name: str
    description: str
    kind: str = "text"
    default: str | None = None

    @property
    def required(self) -> bool:
        return self.default is None


@dataclass(frozen=True)
class AgentInfo:
    """Plain-language facts about an agent tool, kept apart from the service."""

    launch: str
    uses_local_model: bool
    summary: str = ""
    executable_names: tuple[str, ...] = ()
    search_paths: tuple[str, ...] = ()
    install_command: str | None = None
    install_hint: str = ""
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class ServicePreset:
    id: str
    display_name: str
    version: int
    service_id: str
    description: str = ""
    variables: Mapping[str, PresetVariable] = field(default_factory=dict)
    service: Mapping[str, Any] = field(default_factory=dict)
    agent: AgentInfo | None = None

    @property
    def is_agent(self) -> bool:
        return self.agent is not None

    def resolve_values(self, values: Mapping[str, str]) -> dict[str, str]:
        unknown = sorted(set(values) - set(self.variables))
        if unknown:
            raise PresetError(f"Preset '{self.id}': unknown value(s): {', '.join(unknown)}")
        resolved: dict[str, str] = {}
        missing: list[str] = []
        for name, variable in self.variables.items():
            value = values.get(name, variable.default)
            if value is None:
                missing.append(f"{name} ({variable.description})")
                continue
            if not isinstance(value, str) or not value.strip() or "\n" in value:
                raise PresetError(
                    f"Preset '{self.id}': {name} must be a non-empty, single-line value"
                )
            if variable.kind == "port":
                if not value.isdigit() or not 1 <= int(value) <= 65535:
                    raise PresetError(
                        f"Preset '{self.id}': {name} must be a port number from 1 to 65535, not {value!r}"
                    )
            resolved[name] = value
        if missing:
            raise PresetError(f"Preset '{self.id}' needs: {'; '.join(missing)}")
        return resolved

    def render(self, values: Mapping[str, str]) -> dict[str, Any]:
        """The service table with every {preset.NAME} filled in."""
        resolved = self.resolve_values(values)
        rendered = _render(self.service, resolved)
        rendered["preset"] = self.id
        rendered["preset_version"] = self.version
        return rendered


def _render(value: Any, values: Mapping[str, str]) -> Any:
    if isinstance(value, str):
        return _PLACEHOLDER.sub(lambda match: values[match.group(1)], value)
    if isinstance(value, list):
        return [_render(item, values) for item in value]
    if isinstance(value, dict):
        return {key: _render(item, values) for key, item in value.items()}
    return value


def _placeholders(value: Any) -> set[str]:
    if isinstance(value, str):
        return set(_PLACEHOLDER.findall(value))
    if isinstance(value, list):
        return set().union(*(_placeholders(item) for item in value)) if value else set()
    if isinstance(value, dict):
        return set().union(*(_placeholders(item) for item in value.values())) if value else set()
    return set()


def parse_preset(data: Mapping[str, Any], source: str) -> ServicePreset:
    meta = data.get("preset")
    service = data.get("service")
    if not isinstance(meta, dict):
        raise PresetError(f"{source}: missing [preset] table")
    if not isinstance(service, dict) or not service.get("type"):
        raise PresetError(f"{source}: missing [service] table with a type")
    for key in ("id", "display_name", "service_id"):
        if not isinstance(meta.get(key), str) or not meta[key].strip():
            raise PresetError(f"{source}: [preset] '{key}' must be a non-empty string")
    version = meta.get("version")
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise PresetError(f"{source}: [preset] 'version' must be a positive integer")

    variables: dict[str, PresetVariable] = {}
    raw_variables = meta.get("variables", {})
    if not isinstance(raw_variables, dict):
        raise PresetError(f"{source}: [preset.variables] must be a table")
    for name, raw in raw_variables.items():
        if not isinstance(raw, dict):
            raise PresetError(f"{source}: variable '{name}' must be a table")
        kind = raw.get("kind", "text")
        if kind not in _VARIABLE_KINDS:
            raise PresetError(f"{source}: variable '{name}' has unknown kind {kind!r}")
        default = raw.get("default")
        if default is not None and not isinstance(default, str):
            raise PresetError(f"{source}: variable '{name}' default must be a string")
        variables[name] = PresetVariable(
            name=name,
            description=str(raw.get("description", name)),
            kind=kind,
            default=default,
        )

    undefined = sorted(_placeholders(service) - set(variables))
    if undefined:
        raise PresetError(f"{source}: undefined placeholder(s): {', '.join(undefined)}")

    agent = _parse_agent(data.get("agent"), service, source)

    return ServicePreset(
        id=meta["id"],
        display_name=meta["display_name"],
        version=version,
        service_id=meta["service_id"],
        description=str(meta.get("description", "")),
        variables=variables,
        service=service,
        agent=agent,
    )


def _string_tuple(raw: Mapping[str, Any], key: str, source: str) -> tuple[str, ...]:
    value = raw.get(key, [])
    if not isinstance(value, list) or not all(isinstance(item, str) and item.strip() for item in value):
        raise PresetError(f"{source}: [agent] '{key}' must be a list of non-empty strings")
    return tuple(value)


def _parse_agent(raw: Any, service: Mapping[str, Any], source: str) -> AgentInfo | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise PresetError(f"{source}: [agent] must be a table")
    launch = raw.get("launch")
    if launch not in LAUNCH_STYLES:
        raise PresetError(f"{source}: [agent] 'launch' must be one of: {', '.join(LAUNCH_STYLES)}")
    uses_local_model = raw.get("uses_local_model")
    if not isinstance(uses_local_model, bool):
        raise PresetError(f"{source}: [agent] 'uses_local_model' must be true or false")
    for key in ("summary", "install_hint"):
        if not isinstance(raw.get(key, ""), str):
            raise PresetError(f"{source}: [agent] '{key}' must be text")
    install_command = raw.get("install_command")
    if install_command is not None and (not isinstance(install_command, str) or "\n" in install_command):
        raise PresetError(f"{source}: [agent] 'install_command' must be a single line of text")

    service_type = service.get("type")
    if launch == "terminal" and service_type != "terminal":
        raise PresetError(f"{source}: a terminal agent needs a service of type 'terminal'")
    if launch == "browser":
        if service_type == "terminal":
            raise PresetError(f"{source}: a browser agent cannot use a terminal service")
        if not isinstance(service.get("open_url"), str) or not service["open_url"].strip():
            raise PresetError(f"{source}: a browser agent needs an open_url in [service]")

    return AgentInfo(
        launch=launch,
        uses_local_model=uses_local_model,
        summary=str(raw.get("summary", "")),
        executable_names=_string_tuple(raw, "executable_names", source),
        search_paths=_string_tuple(raw, "search_paths", source),
        install_command=install_command,
        install_hint=str(raw.get("install_hint", "")),
        warnings=_string_tuple(raw, "warnings", source),
    )


def list_presets() -> dict[str, ServicePreset]:
    """Presets bundled with the application, keyed by preset id."""
    presets: dict[str, ServicePreset] = {}
    directory = resources.files("ai_control_centre").joinpath("presets")
    for entry in sorted(directory.iterdir(), key=lambda item: item.name):
        if not entry.name.endswith(".toml"):
            continue
        try:
            data = tomllib.loads(entry.read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError as exc:
            raise PresetError(f"{entry.name} is not valid TOML: {exc}") from exc
        preset = parse_preset(data, entry.name)
        presets[preset.id] = preset
    return presets


def list_agent_presets() -> dict[str, ServicePreset]:
    """Bundled presets that describe an agent tool, keyed by preset id."""
    return {pid: preset for pid, preset in list_presets().items() if preset.is_agent}


def load_preset(preset_id: str) -> ServicePreset:
    presets = list_presets()
    try:
        return presets[preset_id]
    except KeyError:
        raise PresetError(
            f"Unknown service preset '{preset_id}'. Available: {', '.join(sorted(presets))}"
        ) from None


def _flatten(table: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    items: dict[str, Any] = {}
    for key, value in table.items():
        dotted = f"{prefix}{key}"
        if isinstance(value, dict):
            items.update(_flatten(value, dotted + "."))
        else:
            items[dotted] = value
    return items


@dataclass(frozen=True)
class PresetMergePlan:
    preset_id: str
    service_id: str
    action: str  # "add": service is new; "keep": existing service is left unchanged
    service: Mapping[str, Any]
    missing_keys: tuple[str, ...] = ()
    customised_keys: tuple[str, ...] = ()

    @property
    def changes_configuration(self) -> bool:
        return self.action == "add"


_PRESET_MARKERS = {"preset", "preset_version"}


def plan_service_merge(
    existing_services: Mapping[str, Any],
    preset: ServicePreset,
    values: Mapping[str, str],
    service_id: str | None = None,
) -> PresetMergePlan:
    """Work out what applying a preset would do, without changing anything."""
    service_id = service_id or preset.service_id
    rendered = preset.render(values)
    current = existing_services.get(service_id)
    if current is None:
        return PresetMergePlan(preset.id, service_id, "add", rendered)
    if not isinstance(current, dict):
        raise PresetError(f"service '{service_id}' in services.toml must be a table")

    wanted = {k: v for k, v in _flatten(rendered).items() if k not in _PRESET_MARKERS}
    have = _flatten(current)
    missing = tuple(sorted(key for key in wanted if key not in have))
    customised = tuple(sorted(key for key in wanted if key in have and have[key] != wanted[key]))
    return PresetMergePlan(
        preset.id, service_id, "keep", rendered, missing_keys=missing, customised_keys=customised
    )


def apply_preset(
    config_dir: Path,
    preset: ServicePreset,
    values: Mapping[str, str],
    service_id: str | None = None,
) -> PresetMergePlan:
    """Add the preset's service to services.toml if it is not already there.

    An existing service with the same id is never modified; the returned plan
    lists how it differs so the user can decide what to change.
    """
    path = config_dir / "services.toml"
    data: dict[str, Any] = {}
    if path.exists():
        with path.open("rb") as fh:
            data = tomllib.load(fh)
    services = data.get("services", {})
    if not isinstance(services, dict):
        raise PresetError("services.toml: [services] must be a table")

    plan = plan_service_merge(services, preset, values, service_id)
    if not plan.changes_configuration:
        return plan

    def validate(candidate: Path) -> None:
        try:
            load_services(candidate)
        except ConfigError as exc:
            raise PresetError(f"Preset '{preset.id}' would make services.toml invalid: {exc}") from exc

    append_toml_table(
        path,
        ("services", plan.service_id),
        plan.service,
        comment=f"Added by AI Control Centre from the {preset.display_name} preset (version {preset.version}).",
        validate=validate,
    )
    return plan


# --- Agent presets -----------------------------------------------------------


def agent_harness_for(preset: ServicePreset, service_id: str | None = None) -> HarnessConfig:
    """The Agent harness that goes with an agent preset's service."""
    if preset.agent is None:
        raise PresetError(f"Preset '{preset.id}' does not describe an agent")
    service_id = service_id or preset.service_id
    return HarnessConfig(
        id=service_id,
        display_name=preset.display_name,
        services=(service_id,),
        # A terminal or background agent has no page to open once it is ready.
        open_service=service_id if preset.agent.launch == "browser" else None,
        uses_local_model=preset.agent.uses_local_model,
    )


@dataclass(frozen=True)
class AgentApplyResult:
    service: PresetMergePlan
    harness: HarnessConfig
    harness_added: bool  # False: a harness with this id already existed and was kept


def apply_agent_preset(
    config_dir: Path,
    preset: ServicePreset,
    values: Mapping[str, str],
    service_id: str | None = None,
) -> AgentApplyResult:
    """Add an agent's service to services.toml and its harness to profiles.toml.

    Nothing existing is modified: a service or harness with the same id is kept
    as it is. This does not choose the Agent harness for the Agent task.
    """
    harness = agent_harness_for(preset, service_id)
    profiles_path = config_dir / "profiles.toml"
    profiles: dict[str, Any] = {}
    if profiles_path.exists():
        try:
            profiles = tomllib.loads(profiles_path.read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError as exc:
            raise PresetError(f"profiles.toml is not valid TOML: {exc}") from exc
    raw_harnesses = profiles.get("harnesses", {})
    if not isinstance(raw_harnesses, dict):
        raise PresetError("profiles.toml: [harnesses] must be a table")

    service_plan = apply_preset(config_dir, preset, values, service_id)
    if harness.id in raw_harnesses:
        return AgentApplyResult(service_plan, harness, harness_added=False)

    table: dict[str, Any] = {"display_name": harness.display_name, "services": list(harness.services)}
    if harness.open_service:
        table["open_service"] = harness.open_service
    if not harness.uses_local_model:
        table["uses_local_model"] = False

    def validate(candidate: Path) -> None:
        try:
            load_harnesses(candidate, load_services(config_dir / "services.toml"))
        except ConfigError as exc:
            raise PresetError(f"Preset '{preset.id}' would make profiles.toml invalid: {exc}") from exc

    append_toml_table(
        profiles_path,
        ("harnesses", harness.id),
        table,
        comment=f"Added by AI Control Centre from the {preset.display_name} preset (version {preset.version}).",
        validate=validate,
    )
    return AgentApplyResult(service_plan, harness, harness_added=True)
