from __future__ import annotations

import os
import tomllib
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, TypeVar
from urllib.parse import urlparse

from .domain import (
    DEFAULT_ENGINE_ID,
    DockerServiceConfig,
    EngineConfig,
    HealthCheckConfig,
    HarnessConfig,
    ModelConfig,
    ProcessServiceConfig,
    TerminalServiceConfig,
    ProfileConfig,
    PromptWorkshopConfig,
    ServiceConfig,
    SetupState,
    TASK_IDS,
)
from .gguf import ROLE_MODEL, classify_gguf, read_gguf_info
from .models import discover_models
from .tuning import CURRENT_TUNING_SCHEMA, GPU_STRATEGIES


# Schema 3 (v1.3.0) records which task environments the user runs.
CURRENT_SETUP_SCHEMA = 3
# Setups completed with these earlier wizards stay usable without changes.
# The user is offered a review rather than being forced through setup again.
UPGRADE_REVIEW_SETUP_SCHEMAS = frozenset({2})


class ConfigError(ValueError):
    pass


def _expand(text: str) -> str:
    return os.path.expanduser(os.path.expandvars(text))


def _require_table(parent: dict[str, Any], key: str) -> dict[str, Any]:
    value = parent.get(key)
    if not isinstance(value, dict):
        raise ConfigError(f"Expected [{key}] table")
    return value


def _require_str(parent: dict[str, Any], key: str, context: str) -> str:
    value = parent.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{context}: '{key}' must be a non-empty string")
    return value


def _optional_str(parent: dict[str, Any], key: str, context: str) -> str | None:
    value = parent.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(
            f"{context}: '{key}' must be a non-empty string when supplied"
        )
    return value


def _string_list(parent: dict[str, Any], key: str, context: str) -> tuple[str, ...]:
    value = parent.get(key, [])
    if not isinstance(value, list) or not all(
        isinstance(item, str) and item for item in value
    ):
        raise ConfigError(f"{context}: '{key}' must be an array of non-empty strings")
    return tuple(value)


def _optional_int(parent: dict[str, Any], key: str, context: str) -> int | None:
    value = parent.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{context}: '{key}' must be an integer when supplied")
    return value


@dataclass(frozen=True)
class Settings:
    log_dir: Path
    runtime_dir: Path
    llm_model_roots: tuple[Path, ...] = ()
    gpu_backend: str = "auto"
    monitoring_interval: float = 2.0
    window_width: int = 1180
    window_height: int = 900
    setup_completed: bool = False
    setup_schema_version: int = 0
    prompt_workshop: PromptWorkshopConfig = field(default_factory=PromptWorkshopConfig)
    appearance: dict = field(default_factory=dict)
    setup_state: SetupState = SetupState.INCOMPLETE
    # Which task environments the user intends to run. When settings.toml has
    # no [environments] table (every v1.2 configuration) this is inferred from
    # the configured profiles by load_app_config().
    environments: Mapping[str, bool] = field(default_factory=dict)
    environments_explicit: bool = False
    # Fingerprint of the "needs attention" problems the user dismissed.
    dismissed_attention: str | None = None
    # Additional llama.cpp installations ([engines.<id>]). Models choose one
    # with `engine = "<id>"`; without that they use the service's own program.
    engines: Mapping[str, EngineConfig] = field(default_factory=dict)

    @property
    def setup_review_pending(self) -> bool:
        return self.setup_state == SetupState.UPGRADE_REVIEW

    def environment_enabled(self, task_id: str) -> bool:
        return bool(self.environments.get(task_id, False))


@dataclass(frozen=True)
class AppConfig:
    settings: Settings
    services: dict[str, ServiceConfig]
    profiles: dict[str, ProfileConfig]
    harnesses: dict[str, HarnessConfig] = field(default_factory=dict)
    models: dict[str, ModelConfig] = field(default_factory=dict)


def load_settings(path: Path) -> Settings:
    with path.open("rb") as fh:
        data = tomllib.load(fh)

    paths = _require_table(data, "paths")
    log_dir = Path(_expand(_require_str(paths, "log_dir", "[paths]")))
    runtime_dir = Path(_expand(_require_str(paths, "runtime_dir", "[paths]")))

    model_roots_raw = data.get("model_roots", {})
    if model_roots_raw is None:
        model_roots_raw = {}
    if not isinstance(model_roots_raw, dict):
        raise ConfigError("[model_roots] must be a table")
    llm_raw = model_roots_raw.get("llm", [])
    if not isinstance(llm_raw, list) or not all(
        isinstance(item, str) and item for item in llm_raw
    ):
        raise ConfigError("[model_roots]: 'llm' must be an array of non-empty strings")
    llm_model_roots = tuple(Path(_expand(item)) for item in llm_raw)

    monitoring_raw = data.get("monitoring", {})
    if monitoring_raw is None:
        monitoring_raw = {}
    if not isinstance(monitoring_raw, dict):
        raise ConfigError("[monitoring] must be a table")
    gpu_backend = str(monitoring_raw.get("gpu_backend", "auto"))
    monitoring_interval = float(monitoring_raw.get("interval_seconds", 2.0))
    if monitoring_interval < 1.0:
        raise ConfigError("[monitoring]: interval_seconds must be at least 1.0")

    ui_raw = data.get("ui", {})
    if ui_raw is None:
        ui_raw = {}
    if not isinstance(ui_raw, dict):
        raise ConfigError("[ui] must be a table")
    window_width = int(ui_raw.get("window_width", 1180))
    window_height = int(ui_raw.get("window_height", 900))
    if window_width <= 0 or window_height <= 0:
        raise ConfigError("[ui]: window dimensions must be positive")

    setup_raw = data.get("setup", {})
    if setup_raw is None:
        setup_raw = {}
    if not isinstance(setup_raw, dict):
        raise ConfigError("[setup] must be a table")
    setup_schema_version = int(setup_raw.get("schema_version", 0) or 0)
    setup_marked_complete = bool(setup_raw.get("completed", False))
    if setup_marked_complete and setup_schema_version == CURRENT_SETUP_SCHEMA:
        setup_state = SetupState.COMPLETE
    elif setup_marked_complete and setup_schema_version in UPGRADE_REVIEW_SETUP_SCHEMAS:
        setup_state = SetupState.UPGRADE_REVIEW
    else:
        setup_state = SetupState.INCOMPLETE
    setup_completed = setup_state != SetupState.INCOMPLETE

    environments, environments_explicit = _load_environments(data.get("environments"))

    prompt_raw = data.get("prompt_workshop", {})
    if prompt_raw is None:
        prompt_raw = {}
    if not isinstance(prompt_raw, dict):
        raise ConfigError("[prompt_workshop] must be a table")
    defaults = PromptWorkshopConfig()
    context = "[prompt_workshop]"

    port = int(prompt_raw.get("port", defaults.port))
    if not 1 <= port <= 65535:
        raise ConfigError("[prompt_workshop]: port must be between 1 and 65535")
    endpoint_default = f"http://127.0.0.1:{port}/v1/chat/completions"
    endpoint = str(prompt_raw.get("endpoint", endpoint_default)).strip()
    parsed_endpoint = urlparse(endpoint)
    if parsed_endpoint.scheme not in {"http", "https"} or not parsed_endpoint.netloc:
        raise ConfigError("[prompt_workshop]: endpoint must be an http or https URL")
    request_timeout = float(
        prompt_raw.get("request_timeout_seconds", defaults.request_timeout_seconds)
    )
    if request_timeout <= 0:
        raise ConfigError("[prompt_workshop]: request_timeout_seconds must be positive")
    temperature = float(prompt_raw.get("temperature", defaults.temperature))
    if not 0.0 <= temperature <= 2.0:
        raise ConfigError("[prompt_workshop]: temperature must be between 0.0 and 2.0")
    model_strategy = str(prompt_raw.get("model_strategy", defaults.model_strategy)).strip()
    if model_strategy not in {"service_default", "smallest", "manual"}:
        raise ConfigError(
            "[prompt_workshop]: model_strategy must be 'service_default', 'smallest' or 'manual'"
        )
    preferred_model = _optional_str(prompt_raw, "preferred_model", context)
    processing_mode = str(prompt_raw.get("processing_mode", defaults.processing_mode)).strip().lower()
    if processing_mode not in {"cpu", "gpu", "auto"}:
        raise ConfigError("[prompt_workshop]: processing_mode must be cpu, gpu or auto")
    gpu_layers = _optional_int(prompt_raw, "gpu_layers", context)
    if gpu_layers is not None and gpu_layers < 0:
        raise ConfigError("[prompt_workshop]: gpu_layers must be zero or greater")
    context_length = int(prompt_raw.get("context_length", defaults.context_length))
    if context_length < 512:
        raise ConfigError("[prompt_workshop]: context_length must be at least 512")
    helper_startup_timeout = float(
        prompt_raw.get("startup_timeout_seconds", defaults.startup_timeout_seconds)
    )
    if helper_startup_timeout <= 0:
        raise ConfigError("[prompt_workshop]: startup_timeout_seconds must be positive")
    cache_type_k = str(prompt_raw.get("cache_type_k", defaults.cache_type_k)).strip()
    cache_type_v = str(prompt_raw.get("cache_type_v", defaults.cache_type_v)).strip()
    if not cache_type_k or not cache_type_v:
        raise ConfigError("[prompt_workshop]: cache types must not be empty")

    prompt_workshop = PromptWorkshopConfig(
        enabled=bool(prompt_raw.get("enabled", defaults.enabled)),
        service=_require_str(prompt_raw, "service", context)
        if "service" in prompt_raw
        else defaults.service,
        startup_profile=_require_str(prompt_raw, "startup_profile", context)
        if "startup_profile" in prompt_raw
        else defaults.startup_profile,
        endpoint=endpoint,
        request_timeout_seconds=request_timeout,
        temperature=temperature,
        agent_profile=_require_str(prompt_raw, "agent_profile", context)
        if "agent_profile" in prompt_raw
        else defaults.agent_profile,
        image_profile=_require_str(prompt_raw, "image_profile", context)
        if "image_profile" in prompt_raw
        else defaults.image_profile,
        model_strategy=model_strategy,
        preferred_model=preferred_model,
        processing_mode=processing_mode,
        keep_loaded=bool(prompt_raw.get("keep_loaded", defaults.keep_loaded)),
        gpu_layers=gpu_layers,
        context_length=context_length,
        port=port,
        startup_timeout_seconds=helper_startup_timeout,
        cache_type_k=cache_type_k,
        cache_type_v=cache_type_v,
        system_instruction=_require_str(prompt_raw, "system_instruction", context)
        if "system_instruction" in prompt_raw
        else defaults.system_instruction,
    )

    return Settings(
        log_dir=log_dir,
        runtime_dir=runtime_dir,
        llm_model_roots=llm_model_roots,
        gpu_backend=gpu_backend,
        monitoring_interval=monitoring_interval,
        window_width=window_width,
        window_height=window_height,
        setup_completed=setup_completed,
        setup_schema_version=setup_schema_version,
        prompt_workshop=prompt_workshop,
        appearance=_load_appearance(data.get("appearance", {})),
        setup_state=setup_state,
        environments=environments,
        environments_explicit=environments_explicit,
        dismissed_attention=_load_dismissed_attention(data.get("ui")),
        engines=_load_engines(data.get("engines")),
    )


def engine_working_directory(executable: Path) -> Path:
    """The llama.cpp folder for build/bin/llama-server, else the program's folder."""
    folder = executable.parent
    if folder.name == "bin" and folder.parent.name == "build":
        return folder.parent.parent
    return folder


def _load_engines(raw: Any) -> dict[str, EngineConfig]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ConfigError("[engines] must be a table of inference engines")
    engines: dict[str, EngineConfig] = {}
    for engine_id, table in raw.items():
        context = f"[engines.{engine_id}]"
        if engine_id == DEFAULT_ENGINE_ID:
            raise ConfigError(f"{context}: '{DEFAULT_ENGINE_ID}' is reserved for the service's own llama-server")
        if not isinstance(table, dict):
            raise ConfigError(f"{context} must be a table")
        executable = Path(_expand(_require_str(table, "executable", context)))
        cwd_raw = _optional_str(table, "cwd", context)
        cwd = Path(_expand(cwd_raw)) if cwd_raw else engine_working_directory(executable)
        display_name = _optional_str(table, "display_name", context) or engine_id
        engines[engine_id] = EngineConfig(engine_id, display_name, executable, cwd)
    return engines


def _load_dismissed_attention(raw: Any) -> str | None:
    if not isinstance(raw, dict):
        return None
    value = raw.get("dismissed_attention")
    return value if isinstance(value, str) and value else None


def _load_environments(raw: Any) -> tuple[dict[str, bool], bool]:
    """Parse the optional [environments] table.

    Returns the selections and whether the table was present. A task missing
    from a present table is disabled. Unknown keys are ignored so a newer
    configuration still loads in this version.
    """
    if raw is None:
        return {}, False
    if not isinstance(raw, dict):
        raise ConfigError("[environments] must be a table of true/false values")
    environments: dict[str, bool] = {}
    for task_id in TASK_IDS:
        value = raw.get(task_id, False)
        if not isinstance(value, bool):
            raise ConfigError(
                f"[environments]: '{task_id}' must be true or false, not {value!r}"
            )
        environments[task_id] = value
    return environments, True


def _load_appearance(raw) -> dict:
    from .theme import validate_appearance
    try:
        return validate_appearance(raw)
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc


def _parse_health(service_id: str, raw: Any) -> HealthCheckConfig | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ConfigError(f"service '{service_id}': health must be a table")

    url = _require_str(raw, "url", f"service '{service_id}' health")
    body_contains = _optional_str(
        raw, "body_contains", f"service '{service_id}' health"
    )

    return HealthCheckConfig(
        url=url,
        expected_status=int(raw.get("expected_status", 200)),
        body_contains=body_contains,
        retry_interval=float(raw.get("retry_interval", 1.0)),
        startup_timeout=float(raw.get("startup_timeout", 120.0)),
        request_timeout=float(raw.get("request_timeout", 2.0)),
    )


def _common_kwargs(service_id: str, raw: dict[str, Any]) -> dict[str, Any]:
    context = f"service '{service_id}'"
    return {
        "id": service_id,
        "display_name": _require_str(raw, "display_name", context),
        "health": _parse_health(service_id, raw.get("health")),
        "open_url": _optional_str(raw, "open_url", context),
        "stop_timeout": float(raw.get("stop_timeout", 10.0)),
        "gpu": bool(raw.get("gpu", False)),
        "conflict_groups": _string_list(raw, "conflict_groups", context),
        "dependencies": _string_list(raw, "dependencies", context),
    }


def load_services(path: Path) -> dict[str, ServiceConfig]:
    with path.open("rb") as fh:
        data = tomllib.load(fh)

    services_raw = _require_table(data, "services")
    services: dict[str, ServiceConfig] = {}

    for service_id, raw in services_raw.items():
        if not isinstance(raw, dict):
            raise ConfigError(f"service '{service_id}' must be a table")

        service_type = raw.get("type")
        common = _common_kwargs(service_id, raw)

        if service_type in {"process", "terminal"}:
            executable = Path(
                _expand(_require_str(raw, "executable", f"service '{service_id}'"))
            )
            cwd = Path(_expand(_require_str(raw, "cwd", f"service '{service_id}'")))

            args_raw = raw.get("args", [])
            if not isinstance(args_raw, list) or not all(
                isinstance(item, str) for item in args_raw
            ):
                raise ConfigError(
                    f"service '{service_id}': args must be an array of strings"
                )
            args = tuple(_expand(item) for item in args_raw)

            env_raw = raw.get("environment", {})
            if not isinstance(env_raw, dict) or not all(
                isinstance(k, str) and isinstance(v, str) for k, v in env_raw.items()
            ):
                raise ConfigError(
                    f"service '{service_id}': environment must be a string table"
                )
            environment = {key: _expand(value) for key, value in env_raw.items()}

            defaults_raw = raw.get("model_defaults", {})
            if not isinstance(defaults_raw, dict):
                raise ConfigError(
                    f"service '{service_id}': model_defaults must be a table"
                )
            model_defaults: dict[str, str] = {}
            for key, value in defaults_raw.items():
                if not isinstance(key, str) or isinstance(value, (dict, list)):
                    raise ConfigError(
                        f"service '{service_id}': model_defaults values must be scalar values"
                    )
                model_defaults[key] = str(value)

            open_url_from_log = raw.get("open_url_from_log", False)
            if not isinstance(open_url_from_log, bool):
                raise ConfigError(f"service '{service_id}': open_url_from_log must be true or false")
            if open_url_from_log and not common.get("open_url"):
                raise ConfigError(f"service '{service_id}': open_url_from_log needs an open_url")

            process_kwargs = dict(
                **common,
                open_url_from_log=open_url_from_log,
                executable=executable,
                args=args,
                cwd=cwd,
                environment=environment,
                log_max_bytes=int(raw.get("log_max_bytes", 2_000_000)),
                default_model=_optional_str(
                    raw, "default_model", f"service '{service_id}'"
                ),
                model_defaults=model_defaults,
            )
            if service_type == "terminal":
                if common["health"] is not None:
                    raise ConfigError(
                        f"service '{service_id}': terminal services do not use HTTP health checks"
                    )
                terminal_args_raw = raw.get("terminal_args", ["-e"])
                if not isinstance(terminal_args_raw, list) or not all(
                    isinstance(item, str) for item in terminal_args_raw
                ):
                    raise ConfigError(
                        f"service '{service_id}': terminal_args must be an array of strings"
                    )
                startup_grace = float(raw.get("startup_grace", 0.75))
                if startup_grace < 0:
                    raise ConfigError(
                        f"service '{service_id}': startup_grace must be zero or greater"
                    )
                services[service_id] = TerminalServiceConfig(
                    **process_kwargs,
                    terminal_executable=_expand(
                        str(raw.get("terminal_executable", "x-terminal-emulator"))
                    ),
                    terminal_args=tuple(_expand(item) for item in terminal_args_raw),
                    startup_grace=startup_grace,
                )
            else:
                services[service_id] = ProcessServiceConfig(**process_kwargs)
        elif service_type == "docker":
            services[service_id] = DockerServiceConfig(
                **common,
                container_name=_require_str(
                    raw, "container_name", f"service '{service_id}'"
                ),
                docker_executable=_expand(str(raw.get("docker_executable", "docker"))),
            )
        else:
            raise ConfigError(
                f"service '{service_id}': supported types are 'process', 'terminal' and 'docker'; got {service_type!r}"
            )

    for service_id, service in services.items():
        for dependency in service.dependencies:
            if dependency not in services:
                raise ConfigError(
                    f"service '{service_id}': unknown dependency '{dependency}'"
                )
            if dependency == service_id:
                raise ConfigError(
                    f"service '{service_id}': service cannot depend on itself"
                )

    return services



def _replace_cli_flag(args: tuple[str, ...], flag: str, value: str) -> tuple[str, ...]:
    items = list(args)
    try:
        index = items.index(flag)
    except ValueError:
        items.extend([flag, value])
    else:
        if index + 1 >= len(items):
            items.append(value)
        else:
            items[index + 1] = value
    return tuple(items)


def _apply_prompt_helper_settings(
    services: dict[str, ServiceConfig],
    workshop: PromptWorkshopConfig,
) -> dict[str, ServiceConfig]:
    service = services.get(workshop.service)
    if not isinstance(service, ProcessServiceConfig):
        return services

    args = service.args
    args = _replace_cli_flag(args, "--ctx-size", str(workshop.context_length))
    args = _replace_cli_flag(args, "--cache-type-k", workshop.cache_type_k)
    args = _replace_cli_flag(args, "--cache-type-v", workshop.cache_type_v)
    args = _replace_cli_flag(args, "--port", str(workshop.port))

    health = service.health
    if health is not None:
        parsed = urlparse(health.url)
        host = parsed.hostname or "127.0.0.1"
        scheme = parsed.scheme or "http"
        path = parsed.path or "/health"
        health = replace(
            health,
            url=f"{scheme}://{host}:{workshop.port}{path}",
            startup_timeout=workshop.startup_timeout_seconds,
        )

    updated = dict(services)
    updated[workshop.service] = replace(
        service,
        args=args,
        health=health,
        gpu=workshop.processing_mode == "gpu",
    )
    return updated

def _normal_path(path: Path) -> Path:
    try:
        return path.expanduser().resolve(strict=False)
    except OSError:
        return path.expanduser().absolute()


def load_models(path: Path, roots: tuple[Path, ...]) -> dict[str, ModelConfig]:
    models = discover_models(roots)
    if not path.exists():
        return models

    with path.open("rb") as fh:
        data = tomllib.load(fh)
    models_raw = data.get("models", {})
    if not isinstance(models_raw, dict):
        raise ConfigError("Expected [models] table")

    by_path = {_normal_path(model.path): model for model in models.values()}

    for model_id, raw in models_raw.items():
        if not isinstance(raw, dict):
            raise ConfigError(f"model '{model_id}' must be a table")
        context = f"model '{model_id}'"
        configured_path = Path(_expand(_require_str(raw, "path", context)))
        base = by_path.get(_normal_path(configured_path))
        if base is None:
            base = ModelConfig(
                id=model_id,
                display_name=configured_path.stem,
                path=configured_path,
                shard_paths=(configured_path,),
                expected_shards=1,
                complete=configured_path.is_file(),
                warning=None
                if configured_path.is_file()
                else "configured model file was not found",
                discovered=False,
            )
        else:
            models.pop(base.id, None)

        if not base.discovered and configured_path.is_file():
            # A configured entry must still be a model, not a supporting file.
            role, reason = classify_gguf(configured_path, read_gguf_info(configured_path))
            if role != ROLE_MODEL:
                base = replace(
                    base,
                    complete=False,
                    warning=f"{configured_path.name} is {reason}, not a model that can run on its own",
                )

        projector_raw = _optional_str(raw, "projector_path", context)
        projector = (
            Path(_expand(projector_raw)) if projector_raw else base.projector_path
        )
        projector_auto = base.projector_auto and not projector_raw
        if "vision" in raw and not isinstance(raw["vision"], bool):
            raise ConfigError(f"{context}: 'vision' must be true or false")

        extra_args_raw = raw.get("extra_args", [])
        if not isinstance(extra_args_raw, list) or not all(isinstance(item, str) for item in extra_args_raw):
            raise ConfigError(f"{context}: 'extra_args' must be an array of strings")
        gpu_strategy = _optional_str(raw, "gpu_strategy", context)
        if gpu_strategy is not None and gpu_strategy not in GPU_STRATEGIES:
            raise ConfigError(f"{context}: 'gpu_strategy' must be one of: {', '.join(GPU_STRATEGIES)}")

        display_name = raw.get("display_name", base.display_name)
        if not isinstance(display_name, str) or not display_name.strip():
            raise ConfigError(f"{context}: 'display_name' must be a non-empty string")

        models[model_id] = replace(
            base,
            id=model_id,
            display_name=display_name,
            path=configured_path
            if base.path != configured_path and not base.discovered
            else base.path,
            family=_optional_str(raw, "family", context) or base.family,
            quant=_optional_str(raw, "quant", context) or base.quant,
            architecture=_optional_str(raw, "architecture", context)
            or base.architecture,
            recommended_gpu_layers=_optional_int(raw, "recommended_gpu_layers", context)
            if "recommended_gpu_layers" in raw
            else base.recommended_gpu_layers,
            recommended_context_length=_optional_int(
                raw, "recommended_context_length", context
            )
            if "recommended_context_length" in raw
            else base.recommended_context_length,
            cache_type_k=_optional_str(raw, "cache_type_k", context)
            or base.cache_type_k,
            cache_type_v=_optional_str(raw, "cache_type_v", context)
            or base.cache_type_v,
            # A projector chosen by hand implies vision unless vision is set.
            vision=raw["vision"] if "vision" in raw else (True if projector_raw else base.vision),
            projector_path=projector,
            estimated_vram_mib=_optional_int(raw, "estimated_vram_mib", context)
            if "estimated_vram_mib" in raw
            else base.estimated_vram_mib,
            notes=_optional_str(raw, "notes", context) or base.notes,
            tuning_reviewed=(raw.get("tuning_reviewed", False) is True
                             and int(raw.get("tuning_schema_version", 0) or 0) == CURRENT_TUNING_SCHEMA),
            tuning_source=str(raw.get("tuning_source", "unreviewed")),
            tuning_schema_version=int(raw.get("tuning_schema_version", 0) or 0),
            flash_attention=_optional_str(raw, "flash_attention", context),
            max_output_tokens=_optional_int(raw, "max_output_tokens", context),
            startup_timeout_seconds=_optional_int(raw, "startup_timeout_seconds", context),
            projector_auto=projector_auto,
            engine=_optional_str(raw, "engine", context),
            gpu_strategy=gpu_strategy,
            fit_target_mib=_optional_int(raw, "fit_target_mib", context),
            threads=_optional_int(raw, "threads", context),
            threads_batch=_optional_int(raw, "threads_batch", context),
            extra_args=tuple(extra_args_raw),
        )

    from .tuning import model_values, validate_values
    for model in models.values():
        if model.tuning_reviewed:
            try:
                validate_values(model_values(model))
            except ValueError as exc:
                raise ConfigError(f"Model '{model.id}': {exc}") from exc
    return dict(sorted(models.items()))


def load_harnesses(path: Path, services: dict[str, ServiceConfig]) -> dict[str, HarnessConfig]:
    if not path.exists():
        return {}
    with path.open("rb") as fh:
        data = tomllib.load(fh)
    raw_harnesses = data.get("harnesses", {})
    if raw_harnesses is None:
        raw_harnesses = {}
    if not isinstance(raw_harnesses, dict):
        raise ConfigError("[harnesses] must be a table")
    harnesses: dict[str, HarnessConfig] = {}
    if not raw_harnesses:
        # V0.x stored the agent runtime directly in the Agent profile. Expose the
        # non-model services as a synthetic harness so V1 setup can migrate it
        # without silently losing a working environment.
        profiles_raw = data.get("profiles", {})
        agent_raw = profiles_raw.get("agent", {}) if isinstance(profiles_raw, dict) else {}
        legacy_services = agent_raw.get("services", []) if isinstance(agent_raw, dict) else []
        if isinstance(legacy_services, list):
            harness_services = []
            kept_main_model_service = False
            for service_id in legacy_services:
                cfg = services.get(service_id)
                if (not kept_main_model_service and isinstance(cfg, ProcessServiceConfig) and cfg.uses_model):
                    kept_main_model_service = True
                    continue
                if service_id in services:
                    harness_services.append(service_id)
            if harness_services:
                open_service = agent_raw.get("open_service") if isinstance(agent_raw, dict) else None
                if open_service not in harness_services:
                    open_service = harness_services[-1]
                harnesses["legacy_agent"] = HarnessConfig(
                    id="legacy_agent",
                    display_name="Existing Agent Harness",
                    services=tuple(harness_services),
                    open_service=open_service,
                )
    for harness_id, raw in raw_harnesses.items():
        if not isinstance(raw, dict):
            raise ConfigError(f"harness '{harness_id}' must be a table")
        context = f"harness '{harness_id}'"
        harness_services = _string_list(raw, "services", context)
        if not harness_services:
            raise ConfigError(f"{context}: services must not be empty")
        for service_id in harness_services:
            if service_id not in services:
                raise ConfigError(f"{context}: unknown service '{service_id}'")
        open_service = _optional_str(raw, "open_service", context)
        if open_service is not None and open_service not in harness_services:
            raise ConfigError(f"{context}: open_service must be one of the harness services")
        uses_local_model = raw.get("uses_local_model", True)
        if not isinstance(uses_local_model, bool):
            raise ConfigError(f"{context}: 'uses_local_model' must be true or false")
        harnesses[harness_id] = HarnessConfig(
            id=harness_id,
            display_name=_require_str(raw, "display_name", context),
            services=harness_services,
            uses_local_model=uses_local_model,
            open_service=open_service,
        )
    return harnesses


def load_profiles(
    path: Path,
    services: dict[str, ServiceConfig],
    models: dict[str, ModelConfig],
    harnesses: dict[str, HarnessConfig],
) -> dict[str, ProfileConfig]:
    if not path.exists():
        return {}

    with path.open("rb") as fh:
        data = tomllib.load(fh)

    profiles_raw = _require_table(data, "profiles")
    profiles: dict[str, ProfileConfig] = {}

    for profile_id, raw in profiles_raw.items():
        if not isinstance(raw, dict):
            raise ConfigError(f"profile '{profile_id}' must be a table")
        context = f"profile '{profile_id}'"
        profile_services = _string_list(raw, "services", context)
        if not profile_services:
            raise ConfigError(f"{context}: services must not be empty")
        for service_id in profile_services:
            if service_id not in services:
                raise ConfigError(f"{context}: unknown service '{service_id}'")

        # V1 Agent harnesses own the runtime/interface to open. Older V0.x
        # configurations may still contain a profile-level open_service that
        # points at the old agent runtime (for example computer_dmz) even after
        # that service has moved behind a harness. Do not let that stale field
        # invalidate an otherwise valid harness-based Agent profile.
        harness = _optional_str(raw, "harness", context)
        if harness is not None and harness not in harnesses:
            raise ConfigError(f"{context}: unknown harness '{harness}'")

        open_service = _optional_str(raw, "open_service", context)
        if profile_id == "agent" and harness is not None:
            open_service = None
        elif open_service is not None and open_service not in profile_services:
            raise ConfigError(
                f"{context}: open_service must be one of the profile services"
            )

        selected_model = _optional_str(raw, "default_model", context)
        if selected_model is None:
            selected_model = _optional_str(raw, "selected_model", context)
        # An unknown model is not a load error: the model file may have been
        # moved or a model root removed. The profile keeps its selection so
        # nothing is lost, and the task reports the missing model instead.

        profiles[profile_id] = ProfileConfig(
            id=profile_id,
            display_name=_require_str(raw, "display_name", context),
            services=profile_services,
            open_service=open_service,
            selected_model=selected_model,
            harness=harness,
        )

    return profiles


_T = TypeVar("_T")


def _load_file(path: Path, loader: Callable[..., _T], *args: Any, required: bool = True) -> _T:
    """Run a loader and make its errors name the file the user needs to fix."""
    if required and not path.is_file():
        raise ConfigError(
            f"Configuration file not found: {path}. "
            "Re-run the installer to create the starter configuration."
        )
    try:
        return loader(path, *args)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"{path.name} is not valid TOML: {exc}") from exc
    except ConfigError as exc:
        raise ConfigError(f"{path.name}: {exc}") from exc


def _service_closure(
    roots: tuple[str, ...] | list[str], services: Mapping[str, ServiceConfig]
) -> set[str]:
    """Services in roots plus everything they depend on."""
    seen: set[str] = set()
    pending = list(roots)
    while pending:
        service_id = pending.pop()
        if service_id in seen or service_id not in services:
            continue
        seen.add(service_id)
        pending.extend(services[service_id].dependencies)
    return seen


def profile_base_services(
    profile: ProfileConfig, harnesses: Mapping[str, HarnessConfig]
) -> tuple[str, ...]:
    """The profile's own services (normally the local LLM server).

    A harness that manages its own model or provider (uses_local_model is
    false) replaces them: only the harness's services start. The profile keeps
    its base services in the configuration, so choosing a different harness
    later brings the local model back.
    """
    harness = harnesses.get(profile.harness) if profile.harness else None
    if harness is not None and not harness.uses_local_model:
        return ()
    return profile.services


def environment_services(
    profile: ProfileConfig,
    services: Mapping[str, ServiceConfig],
    harnesses: Mapping[str, HarnessConfig],
) -> set[str]:
    """Every service a task environment would start, including dependencies."""
    roots = list(profile_base_services(profile, harnesses))
    harness = harnesses.get(profile.harness) if profile.harness else None
    if harness is not None:
        roots.extend(harness.services)
    return _service_closure(roots, services)


def resolve_environments(
    settings: Settings, profiles: Mapping[str, ProfileConfig]
) -> dict[str, bool]:
    """Selections from [environments], or inferred from profiles when absent.

    Inference reproduces v1.2 behaviour: a task is offered when its profile
    exists, and its availability then depends on configuration completeness.
    """
    if settings.environments_explicit:
        return {task_id: bool(settings.environments.get(task_id, False)) for task_id in TASK_IDS}
    return {task_id: task_id in profiles for task_id in TASK_IDS}


def load_app_config(config_dir: Path) -> AppConfig:
    settings = _load_file(config_dir / "settings.toml", load_settings)
    services = _load_file(config_dir / "services.toml", load_services)
    services = _apply_prompt_helper_settings(services, settings.prompt_workshop)
    models = _load_file(
        config_dir / "models.toml", load_models, settings.llm_model_roots, required=False
    )

    for service_id, service in services.items():
        if (
            isinstance(service, ProcessServiceConfig)
            and service.default_model is not None
            and service.default_model not in models
        ):
            raise ConfigError(
                f"services.toml: service '{service_id}': unknown default_model '{service.default_model}'"
            )

    profile_path = config_dir / "profiles.toml"
    harnesses = _load_file(profile_path, load_harnesses, services, required=False)
    profiles = _load_file(
        profile_path, load_profiles, services, models, harnesses, required=False
    )

    environments = resolve_environments(settings, profiles)
    settings = replace(settings, environments=environments)
    workshop = settings.prompt_workshop

    # Only services that an enabled environment (or an enabled Prompt Helper)
    # would start need a GGUF model. An Image-only setup has none to offer.
    model_service_ids: set[str] = set()
    for task_id, enabled in environments.items():
        profile = profiles.get(task_id)
        if enabled and profile is not None:
            model_service_ids |= environment_services(profile, services, harnesses)
    if workshop.enabled:
        model_service_ids |= _service_closure([workshop.service], services)
    if settings.setup_completed and not models:
        for service_id in sorted(model_service_ids):
            service = services[service_id]
            if (
                isinstance(service, ProcessServiceConfig)
                and service.uses_model
                and service.default_model is None
            ):
                raise ConfigError(
                    f"service '{service_id}' uses model placeholders but no models are configured or discovered. "
                    "Add a GGUF model folder in Settings, or turn off the environments that need a model."
                )

    if workshop.enabled:
        if workshop.model_strategy == "manual":
            if workshop.preferred_model is None:
                raise ConfigError("[prompt_workshop]: manual model strategy requires preferred_model")
            if workshop.preferred_model not in models:
                raise ConfigError(
                    f"[prompt_workshop]: unknown preferred_model '{workshop.preferred_model}'"
                )
        if workshop.service not in services:
            raise ConfigError(f"[prompt_workshop]: unknown service '{workshop.service}'")
        for key, profile_id in (
            ("startup_profile", workshop.startup_profile),
            ("agent_profile", workshop.agent_profile),
            ("image_profile", workshop.image_profile),
        ):
            # Hand-off targets for a task environment that is turned off are
            # not needed; the GUI reports that hand-off as unavailable.
            if key != "startup_profile" and profile_id in TASK_IDS and not environments[profile_id]:
                continue
            if profile_id not in profiles:
                raise ConfigError(
                    f"[prompt_workshop]: {key} refers to unknown profile '{profile_id}'"
                )
    # When Prompt Helper is disabled, its service/profile bindings are optional.
    # The main GUI independently derives whether Agent/Image dispatch is available.
    return AppConfig(
        settings=settings, services=services, profiles=profiles, harnesses=harnesses, models=models
    )
