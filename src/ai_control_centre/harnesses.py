from __future__ import annotations

import re
from collections.abc import Mapping

from .domain import HarnessConfig, ProcessServiceConfig, ServiceConfig, TerminalServiceConfig

_AGENT_HINTS = (
    "agent",
    "computer",
    "cptr",
    "openhands",
    "open hands",
    "openwebui",
    "open webui",
    "browser-use",
    "browser use",
    "autogen",
    "aider",
    "deepseek",
    "dsh",
)


_LAUNCH_PHRASES = {
    "browser": "opens in your web browser",
    "terminal": "opens in a terminal window",
    "background": "runs in the background",
}
_LAUNCH_ORDER = ("browser", "terminal", "background")


def harness_summary(
    harness: HarnessConfig,
    services: Mapping[str, ServiceConfig],
    pending_launch: Mapping[str, str] | None = None,
) -> str:
    """One plain sentence about an agent, for lists: how it opens and which model it uses.

    ``pending_launch`` maps the service ids of agents that have been added but
    not saved yet to their launch style ("browser", "terminal", "background").
    """
    pending_launch = pending_launch or {}
    missing = [sid for sid in harness.services if sid not in services and sid not in pending_launch]
    parts: list[str] = []
    if missing:
        parts.append("not set up yet (" + ", ".join(missing) + " missing)")
    else:
        launches: set[str] = set()
        for sid in harness.services:
            service = services.get(sid)
            if service is None:
                launches.add(pending_launch[sid])
            elif isinstance(service, TerminalServiceConfig):
                launches.add("terminal")
            elif sid == harness.open_service and service.open_url:
                launches.add("browser")
            else:
                launches.add("background")
        parts.append(_LAUNCH_PHRASES[next(kind for kind in _LAUNCH_ORDER if kind in launches)])
    parts.append("uses your local model" if harness.uses_local_model else "uses its own model")
    text = ", ".join(parts)
    if any(sid in pending_launch for sid in harness.services):
        text += " (not saved yet)"
    return text


def harness_requires_local_inference(harness: HarnessConfig, services: Mapping[str, ServiceConfig]) -> bool:
    """True when a harness service depends on a model-loading service.

    Such a harness (for example one whose service declares
    dependencies = ["llama"]) always starts local inference, so "Harness
    only" is not available for it.
    """
    pending = list(harness.services)
    seen: set[str] = set()
    while pending:
        service_id = pending.pop()
        if service_id in seen or service_id not in services:
            continue
        seen.add(service_id)
        service = services[service_id]
        if _service_is_main_llm(service):
            return True
        pending.extend(service.dependencies)
    return False


def starts_local_inference(harness: HarnessConfig, services: Mapping[str, ServiceConfig]) -> bool:
    """The launch configuration that will really be used for this harness."""
    return harness.uses_local_model or harness_requires_local_inference(harness, services)


def local_inference_endpoint(
    profile_services: tuple[str, ...], services: Mapping[str, ServiceConfig]
) -> str | None:
    """The OpenAI-compatible address of the local model server a profile starts.

    Agents reach the local model through their own provider settings; this is
    the base URL to use there, for example http://127.0.0.1:8080/v1.
    """
    from urllib.parse import urlsplit

    for service_id in profile_services:
        service = services.get(service_id)
        if service is None or not _service_is_main_llm(service) or service.health is None:
            continue
        parsed = urlsplit(service.health.url)
        if parsed.scheme in {"http", "https"} and parsed.netloc:
            return f"{parsed.scheme}://{parsed.netloc}/v1"
    return None


def _slug(text: str) -> str:
    value = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return value or "agent_harness"


def _service_is_main_llm(service: ServiceConfig) -> bool:
    return isinstance(service, ProcessServiceConfig) and service.uses_model


def looks_like_agent_service(service_id: str, service: ServiceConfig) -> bool:
    """Conservative signature check for already configured agent runtimes.

    Harness discovery does not treat every Docker container or process as an
    agent. It only proposes configured services whose identifiers/display names
    look like recognised agent runtimes. Users can always add a custom harness.
    """
    if _service_is_main_llm(service):
        return False
    text = " ".join(
        part for part in (
            service_id,
            service.display_name,
            getattr(service, "container_name", ""),
            service.open_url or "",
        ) if part
    ).lower()
    return any(hint in text for hint in _AGENT_HINTS)


def discover_agent_harnesses(
    services: Mapping[str, ServiceConfig],
    existing: Mapping[str, HarnessConfig] | None = None,
) -> dict[str, HarnessConfig]:
    """Return usable harness suggestions from configured services.

    Existing harnesses are retained. New suggestions are one-service harnesses;
    multi-service/custom combinations are created explicitly in the UI.
    """
    result = dict(existing or {})
    already_covered = {sid for harness in result.values() for sid in harness.services}
    for service_id, service in services.items():
        if service_id in already_covered or not looks_like_agent_service(service_id, service):
            continue
        base = _slug(service.display_name)
        harness_id = base
        suffix = 2
        while harness_id in result:
            harness_id = f"{base}_{suffix}"
            suffix += 1
        result[harness_id] = HarnessConfig(
            id=harness_id,
            display_name=service.display_name,
            services=(service_id,),
            open_service=service_id if service.open_url else None,
        )
    return result


def available_custom_harness_services(
    services: Mapping[str, ServiceConfig],
    *,
    prompt_helper_service: str | None = None,
) -> dict[str, ServiceConfig]:
    """Services that can sensibly be grouped into a custom agent harness."""
    result: dict[str, ServiceConfig] = {}
    for service_id, service in services.items():
        if service_id == prompt_helper_service or _service_is_main_llm(service):
            continue
        result[service_id] = service
    return result


def visible_service_ids(services: Mapping[str, ServiceConfig], harnesses: Mapping[str, HarnessConfig], selected_harness: str | None) -> set[str]:
    """Keep regular services visible and show only the selected agent harness.

    Service status monitoring continues for all configured services. This helper
    controls only GUI rows, never lifecycle ownership or conflict detection.
    """
    harness_services = {sid for harness in harnesses.values() for sid in harness.services}
    selected = harnesses.get(selected_harness) if selected_harness else None
    keep = set(selected.services) if selected else set()
    return {sid for sid in services if sid not in harness_services or sid in keep}
