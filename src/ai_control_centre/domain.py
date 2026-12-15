from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

DEFAULT_PROMPT_INSTRUCTION = (
    "Rewrite the user's request into a clear, effective prompt. Preserve intent. "
    "Improve specificity, clarity, subject description, style, composition and useful "
    "constraints. Do not add unnecessary complexity. Return only the refined prompt."
)


# Task environments shown on the main window, in display order. Each one is
# backed by the profile with the same identifier.
TASK_IDS: tuple[str, ...] = ("coding", "chat", "agent", "image")


class SetupState(str, Enum):
    """How far the user's saved setup matches the current Setup Wizard."""

    INCOMPLETE = "incomplete"
    # Completed with an earlier, still-supported wizard. Everything keeps
    # working; the user is offered a review of the newer setup options.
    UPGRADE_REVIEW = "upgrade_review"
    COMPLETE = "complete"


class ServiceState(str, Enum):
    STOPPED = "Stopped"
    STARTING = "Starting"
    READY = "Ready"
    RUNNING_NOT_READY = "Running, not ready"
    EXTERNAL = "External"
    ERROR = "Error"
    UNKNOWN = "Unknown"


@dataclass(frozen=True)
class HealthCheckConfig:
    url: str
    expected_status: int = 200
    body_contains: str | None = None
    retry_interval: float = 1.0
    startup_timeout: float = 120.0
    request_timeout: float = 2.0


@dataclass(frozen=True)
class ModelConfig:
    id: str
    display_name: str
    path: Path
    shard_paths: tuple[Path, ...] = ()
    expected_shards: int = 1
    complete: bool = True
    warning: str | None = None
    discovered: bool = True
    family: str | None = None
    quant: str | None = None
    architecture: str | None = None
    recommended_gpu_layers: int | None = None
    recommended_context_length: int | None = None
    cache_type_k: str | None = None
    cache_type_v: str | None = None
    vision: bool = False
    projector_path: Path | None = None
    estimated_vram_mib: int | None = None
    notes: str | None = None
    tuning_reviewed: bool = False
    tuning_source: str = "unreviewed"
    tuning_schema_version: int = 0
    flash_attention: str | None = None
    max_output_tokens: int | None = None
    startup_timeout_seconds: int | None = None
    # v1.3: True when discovery paired projector_path with this model from
    # matching GGUF metadata (rather than the user choosing it).
    projector_auto: bool = False
    # Transformer layer count from the GGUF header, when readable.
    block_count: int | None = None
    # general.name from the GGUF header; used to pair vision projectors.
    gguf_name: str | None = None
    # Inference engine id from settings.toml [engines]; None uses the
    # service's own llama-server (the default engine).
    engine: str | None = None
    # "manual" (fixed GPU layers) or "fit" (llama.cpp fits layers to free VRAM).
    gpu_strategy: str | None = None
    fit_target_mib: int | None = None
    threads: int | None = None
    threads_batch: int | None = None
    # Further llama-server arguments, passed as separate process arguments.
    extra_args: tuple[str, ...] = ()

    @property
    def split(self) -> bool:
        return self.expected_shards > 1


# Engine id that always means "the service's own llama-server".
DEFAULT_ENGINE_ID = "default"


@dataclass(frozen=True)
class EngineConfig:
    """One llama.cpp installation that models can be launched with."""

    id: str
    display_name: str
    executable: Path
    cwd: Path


@dataclass(frozen=True)
class CommonServiceConfig:
    id: str
    display_name: str
    health: HealthCheckConfig | None = None
    open_url: str | None = None
    stop_timeout: float = 10.0
    gpu: bool = False
    conflict_groups: tuple[str, ...] = ()
    dependencies: tuple[str, ...] = ()


@dataclass(frozen=True)
class ProcessServiceConfig(CommonServiceConfig):
    executable: Path = Path()
    args: tuple[str, ...] = ()
    cwd: Path = Path()
    environment: Mapping[str, str] = field(default_factory=dict)
    log_max_bytes: int = 2_000_000
    default_model: str | None = None
    model_defaults: Mapping[str, str] = field(default_factory=dict)
    # The page needs a login token that the service prints when it starts;
    # Open then uses that address (see login_link.py).
    open_url_from_log: bool = False

    @property
    def command(self) -> Sequence[str]:
        return (str(self.executable), *self.args)

    @property
    def uses_model(self) -> bool:
        return any("{model." in arg for arg in self.args)


@dataclass(frozen=True)
class TerminalServiceConfig(ProcessServiceConfig):
    """Interactive CLI service launched inside a desktop terminal."""

    terminal_executable: str = "x-terminal-emulator"
    terminal_args: tuple[str, ...] = ("-e",)
    startup_grace: float = 0.75

    @property
    def command(self) -> Sequence[str]:
        return (
            self.terminal_executable,
            *self.terminal_args,
            str(self.executable),
            *self.args,
        )


@dataclass(frozen=True)
class DockerServiceConfig(CommonServiceConfig):
    container_name: str = ""
    docker_executable: str = "docker"


ServiceConfig = ProcessServiceConfig | TerminalServiceConfig | DockerServiceConfig


@dataclass(frozen=True)
class HarnessConfig:
    id: str
    display_name: str
    services: tuple[str, ...]
    open_service: str | None = None
    # False for a harness that manages its own model or provider. The Agent
    # task then starts only the harness's own services, not the local LLM.
    uses_local_model: bool = True


@dataclass(frozen=True)
class ProfileConfig:
    id: str
    display_name: str
    services: tuple[str, ...]
    open_service: str | None = None
    selected_model: str | None = None
    harness: str | None = None

    @property
    def default_model(self) -> str | None:
        """Preferred task model. selected_model is retained for config compatibility."""
        return self.selected_model


@dataclass(frozen=True)
class PromptWorkshopConfig:
    enabled: bool = True
    service: str = "prompt_helper"
    startup_profile: str = "prompt_helper"
    endpoint: str = "http://127.0.0.1:8081/v1/chat/completions"
    request_timeout_seconds: float = 120.0
    temperature: float = 0.2
    agent_profile: str = "agent"
    image_profile: str = "image"
    model_strategy: str = "service_default"
    preferred_model: str | None = None
    processing_mode: str = "auto"
    keep_loaded: bool = True
    gpu_layers: int | None = None
    context_length: int = 4096
    port: int = 8081
    startup_timeout_seconds: float = 60.0
    cache_type_k: str = "q8_0"
    cache_type_v: str = "q8_0"
    system_instruction: str = DEFAULT_PROMPT_INSTRUCTION
