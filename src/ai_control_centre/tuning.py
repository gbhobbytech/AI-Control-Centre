"""Per-model llama.cpp settings and read-only import of local launch arguments."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

from .domain import ModelConfig, ProcessServiceConfig

# A starting point, not a claim that every model fits system RAM.
BASELINE = {
    'recommended_gpu_layers': 0,
    'recommended_context_length': 4096,
    'cache_type_k': 'f16',
    'cache_type_v': 'f16',
    'flash_attention': 'auto',
    'max_output_tokens': 2048,
    'startup_timeout_seconds': 180,
}
# v1.3 settings are optional additions to schema 1: every model tuned with an
# earlier version keeps working unchanged (manual GPU layers, engine defaults).
CURRENT_TUNING_SCHEMA = 1

GPU_STRATEGIES = ('manual', 'fit')
DEFAULT_FIT_TARGET_MIB = 1024
EXTENDED_DEFAULTS = {
    'gpu_strategy': 'manual',
    'fit_target_mib': DEFAULT_FIT_TARGET_MIB,
    'threads': None,          # None leaves llama.cpp's own default
    'threads_batch': None,
    'extra_args': (),
}

CONTEXT_TOKEN_STEPS = (
    512, 1024, 2048, 4096, 8192, 16384, 32768, 65536,
    131072, 262144, 524288, 1048576, 2097152,
)
REPLY_TOKEN_STEPS = (
    256, 512, 1024, 2048, 4096, 8192, 16384, 32768,
    65536, 131072, 262144, 524288, 1048576,
)


def format_token_count(value: int) -> str:
    """Return a compact binary-token label while keeping the exact value available."""
    value = int(value)
    if value >= 1024 and value % 1024 == 0:
        return f'{value // 1024}K'
    return f'{value:,}'


def nearest_step_index(value: int, steps: Sequence[int]) -> int:
    """Return the index of the nearest discrete tuning step."""
    value = int(value)
    return min(range(len(steps)), key=lambda index: abs(steps[index] - value))


def linked_reply_tokens(context_tokens: int) -> int:
    """Use half the context as a simple reply ceiling, bounded to supported steps."""
    target = max(REPLY_TOKEN_STEPS[0], int(context_tokens) // 2)
    candidates = [step for step in REPLY_TOKEN_STEPS if step <= target]
    return candidates[-1] if candidates else REPLY_TOKEN_STEPS[0]


def reply_tokens_are_linked(context_tokens: int, reply_tokens: int) -> bool:
    return int(reply_tokens) == linked_reply_tokens(int(context_tokens))


CACHE_TYPES = ('f16', 'q8_0', 'q4_0', 'q4_1', 'q5_0', 'q5_1', 'iq4_nl', 'bf16', 'f32')
FLAGS = {
    'recommended_gpu_layers': ('-ngl', '--gpu-layers', '--n-gpu-layers'),
    'recommended_context_length': ('--ctx-size', '-c'),
    'cache_type_k': ('--cache-type-k', '-ctk'),
    'cache_type_v': ('--cache-type-v', '-ctv'),
    'flash_attention': ('--flash-attn', '-fa'),
    'max_output_tokens': ('--n-predict', '--predict', '-n'),
}
# Flags AI Control Centre sets itself from the v1.3 settings.
EXTENDED_FLAGS = {
    'fit': ('--fit', '-fit'),
    'fit_target_mib': ('--fit-target', '-fitt'),
    'threads': ('--threads', '-t'),
    'threads_batch': ('--threads-batch', '-tb'),
    'projector': ('--mmproj', '-mm'),
}
# Projector switches without a value; removed whenever the projector is managed.
_PROJECTOR_SWITCHES = ('--no-mmproj', '--mmproj-auto', '--no-mmproj-auto')
# Set by the service definition; Advanced arguments must not override them.
_SERVICE_FLAGS = ('-m', '--model', '--host', '--port')


def managed_flags() -> frozenset[str]:
    """Every flag that has its own control and so is not allowed in Advanced arguments."""
    flags = {alias for aliases in FLAGS.values() for alias in aliases}
    flags |= {alias for aliases in EXTENDED_FLAGS.values() for alias in aliases}
    flags |= set(_PROJECTOR_SWITCHES) | set(_SERVICE_FLAGS)
    return frozenset(flags)


class EngineSupportError(RuntimeError):
    """The chosen llama.cpp build does not offer a setting the model needs."""


class SupportingFileMissing(RuntimeError):
    """A file the model needs besides its weights, such as a vision projector, is missing."""

@dataclass(frozen=True)
class TuningPreset:
    id: str
    display_name: str
    values: dict[str, object]
    summary: str


def _approx_gpu_layers(model_size_mib: float | None, gpu_total_mib: int | None, *, reserve_mib: int) -> int:
    """Return a cautious layer-count starting point from size/VRAM only.

    GGUF files do not expose a universal layer-count relationship here, so this is
    deliberately a rough starting heuristic. 999 is used only when the model file
    itself comfortably fits the usable VRAM budget.
    """
    if not model_size_mib or model_size_mib <= 0 or not gpu_total_mib or gpu_total_mib <= reserve_mib:
        return 0
    usable = max(0.0, float(gpu_total_mib - reserve_mib))
    fraction = min(1.0, usable / model_size_mib)
    if fraction >= 0.95:
        return 999
    # Forty is a deliberately conservative reference span rather than a claim
    # about the selected architecture's real transformer-layer count.
    return max(0, min(64, int(40 * fraction)))


def suggested_tuning_presets(
    *,
    model_size_bytes: int | None,
    gpu_total_mib: int | None,
    host_total_mib: float | None,
) -> dict[str, TuningPreset]:
    """Build practical, hardware-aware starting presets.

    These values are intentionally framed as starting points. They use only model
    file size and detected memory, not architecture-specific benchmarking.
    """
    model_size_mib = model_size_bytes / (1024 ** 2) if model_size_bytes else None
    balanced_layers = _approx_gpu_layers(model_size_mib, gpu_total_mib, reserve_mib=3072)
    max_layers = _approx_gpu_layers(model_size_mib, gpu_total_mib, reserve_mib=1536)
    if max_layers != 999 and balanced_layers != 999:
        max_layers = max(max_layers, balanced_layers)

    timeout = 180
    if model_size_mib and model_size_mib >= 16384:
        timeout = 240
    if model_size_mib and model_size_mib >= 32768:
        timeout = 300

    conservative = {
        **BASELINE,
        'startup_timeout_seconds': timeout,
    }
    balanced = {
        **BASELINE,
        'recommended_gpu_layers': balanced_layers,
        'recommended_context_length': 8192,
        'max_output_tokens': 4096,
        'cache_type_k': 'q8_0',
        'cache_type_v': 'q8_0',
        'flash_attention': 'auto',
        'startup_timeout_seconds': timeout,
    }
    maximum = {
        **BASELINE,
        'recommended_gpu_layers': max_layers,
        'recommended_context_length': 8192,
        'max_output_tokens': 4096,
        'cache_type_k': 'q8_0',
        'cache_type_v': 'q8_0',
        'flash_attention': 'auto',
        'startup_timeout_seconds': timeout,
    }

    if not gpu_total_mib:
        gpu_note = 'No supported GPU memory reading was detected, so this keeps model layers on the CPU.'
        balanced['recommended_gpu_layers'] = 0
        maximum['recommended_gpu_layers'] = 0
    elif model_size_mib and model_size_mib <= max(0, gpu_total_mib - 3072):
        gpu_note = 'The GGUF file fits comfortably inside the detected VRAM budget; full GPU offload is a reasonable starting test.'
    else:
        gpu_note = 'GPU-layer counts are approximate because architectures differ. Start here, confirm the model loads, then tune upward if desired.'

    ram_note = ''
    if model_size_mib and host_total_mib and model_size_mib > host_total_mib * 0.80:
        ram_note = ' The model file is close to the detected system-RAM capacity, so even CPU-first loading may fail.'

    return {
        'conservative': TuningPreset(
            'conservative', 'Conservative', conservative,
            'Best chance of a first successful launch. CPU-first, 4K context and compatibility-oriented caches.' + ram_note,
        ),
        'balanced': TuningPreset(
            'balanced', 'Balanced', balanced,
            'Uses detected VRAM for a cautious amount of GPU offload while keeping useful headroom. ' + gpu_note + ram_note,
        ),
        'maximum': TuningPreset(
            'maximum', 'Maximum GPU', maximum,
            'Prioritises GPU acceleration while retaining some VRAM headroom. It is a test starting point, not a fit guarantee. ' + gpu_note + ram_note,
        ),
    }



def is_llama_service(service: ProcessServiceConfig) -> bool:
    return 'llama-server' in service.executable.name or any(
        '{model.recommended_gpu_layers}' in arg or '{model.cache_type_k}' in arg
        for arg in service.args
    )


def model_values(model: ModelConfig) -> dict:
    values = {key: getattr(model, key, None) if getattr(model, key, None) is not None else default
              for key, default in BASELINE.items()}
    for key, default in EXTENDED_DEFAULTS.items():
        value = getattr(model, key, None)
        values[key] = default if value is None else value
    values['extra_args'] = tuple(values['extra_args'] or ())
    return values


def _optional_count(value, label: str, maximum: int) -> int | None:
    if value is None or (isinstance(value, str) and value.strip().lower() in {'', 'auto'}):
        return None
    if isinstance(value, bool):
        raise ValueError(f'{label} must be a whole number or Auto')
    try:
        number = int(str(value).strip())
    except ValueError:
        raise ValueError(f'{label} must be a whole number or Auto') from None
    if not 1 <= number <= maximum:
        raise ValueError(f'{label} must be between 1 and {maximum}, or Auto')
    return number


def validate_extra_args(args) -> tuple[str, ...]:
    """Check Advanced arguments: separate strings, none that another control sets."""
    if isinstance(args, str) or not all(isinstance(item, str) for item in args):
        raise ValueError('Advanced arguments must be a list of separate arguments')
    managed = managed_flags()
    clean: list[str] = []
    for item in args:
        if not item.strip():
            continue
        if '\n' in item or '\0' in item:
            raise ValueError('Advanced arguments must not contain line breaks')
        head = item.split('=', 1)[0]
        if head in managed:
            raise ValueError(
                f'{head} is set by its own control (or by the service) and cannot be added as an advanced argument.'
            )
        clean.append(item)
    return tuple(clean)


def _validate_extended(values: Mapping) -> dict:
    result = {}
    strategy = values.get('gpu_strategy', EXTENDED_DEFAULTS['gpu_strategy']) or 'manual'
    if strategy not in GPU_STRATEGIES:
        raise ValueError('GPU allocation must be manual layers or automatic fit')
    result['gpu_strategy'] = strategy
    target = values.get('fit_target_mib', DEFAULT_FIT_TARGET_MIB)
    if target is None or (isinstance(target, str) and not target.strip()):
        target = DEFAULT_FIT_TARGET_MIB
    try:
        target = int(str(target).strip())
    except ValueError:
        raise ValueError('VRAM reserve must be a whole number of MiB') from None
    if not 0 <= target <= 262144:
        raise ValueError('VRAM reserve must be between 0 and 262144 MiB')
    result['fit_target_mib'] = target
    result['threads'] = _optional_count(values.get('threads'), 'Generation threads', 1024)
    result['threads_batch'] = _optional_count(values.get('threads_batch'), 'Batch threads', 1024)
    result['extra_args'] = validate_extra_args(tuple(values.get('extra_args') or ()))
    return result


def validate_values(values: Mapping) -> dict:
    """Validate launch settings. Returns the v1.2 keys plus any v1.3 keys supplied."""
    extended = _validate_extended(values) if any(key in values for key in EXTENDED_DEFAULTS) else {}
    result = dict(values)
    labels = {'recommended_gpu_layers': 'GPU layers', 'recommended_context_length': 'Context tokens', 'max_output_tokens': 'Maximum reply tokens', 'startup_timeout_seconds': 'Startup timeout'}
    for key, minimum, maximum in (
        ('recommended_gpu_layers', 0, 999),
        ('recommended_context_length', 512, 2097152),
        ('max_output_tokens', 1, 2097152),
        ('startup_timeout_seconds', 1, 3600),
    ):
        value = result.get(key)
        if isinstance(value, bool):
            raise ValueError(f'{labels[key]} must be a whole number')
        try:
            number = int(str(value))
        except (ValueError, TypeError):
            raise ValueError(f'{labels[key]} must be a whole number') from None
        if not minimum <= number <= maximum:
            raise ValueError(f'{labels[key]} must be between {minimum} and {maximum}')
        result[key] = number
    for key in ('cache_type_k', 'cache_type_v'):
        if result.get(key) not in CACHE_TYPES:
            raise ValueError(f'Unsupported {key}: {result.get(key)}')
    if result.get('flash_attention') not in ('auto', 'on', 'off'):
        raise ValueError('Flash attention must be auto, on or off')
    if result['max_output_tokens'] > result['recommended_context_length']:
        raise ValueError('Output limit must not exceed the context length; leave room for your prompt.')
    if result['flash_attention'] == 'off' and result['cache_type_v'] not in ('f16', 'f32', 'bf16'):
        raise ValueError('Quantised V cache requires flash attention. Use auto/on or an unquantised V cache.')
    return {**{key: result[key] for key in BASELINE}, **extended}


def replace_flag(args: Sequence[str], aliases: Sequence[str], value: str) -> tuple[str, ...]:
    """Remove all aliases and duplicates, including --flag=value; preserve unrelated args."""
    result = []
    index = 0
    while index < len(args):
        token = args[index]
        if token.split('=', 1)[0] in aliases:
            if '=' not in token and index + 1 < len(args):
                # Flash attention can be a bare flag in older launch commands.
                if not args[index + 1].startswith('-') or args[index + 1].lstrip('-').isdigit():
                    index += 1
        else:
            result.append(token)
        index += 1
    result.extend((aliases[0], str(value)))
    return tuple(result)


def remove_flags(args: Sequence[str], aliases: Sequence[str]) -> tuple[str, ...]:
    """Drop every occurrence of the flags (and their values), keeping other arguments."""
    result = []
    index = 0
    while index < len(args):
        token = args[index]
        if token.split('=', 1)[0] in aliases:
            if '=' not in token and index + 1 < len(args):
                if not args[index + 1].startswith('-') or args[index + 1].lstrip('-').isdigit():
                    index += 1
        else:
            result.append(token)
        index += 1
    return tuple(result)


def apply_values(args: Sequence[str], model: ModelConfig) -> tuple[str, ...]:
    """v1.2 behaviour, kept for callers that do not know the engine's capabilities."""
    return build_llama_args(args, model, None)


def build_llama_args(args: Sequence[str], model: ModelConfig, capabilities=None) -> tuple[str, ...]:
    """The llama-server arguments for a model's launch settings.

    Each managed flag appears exactly once: any copy in the service's own
    arguments (including aliases and --flag=value forms) is removed first.
    capabilities (engines.EngineCapabilities) says which flags the chosen
    llama-server accepts; None means unknown, and nothing is refused.

    Manual GPU allocation passes -ngl and leaves llama.cpp's own --fit
    default alone, exactly as v1.2 did. Automatic fit passes --fit on with a
    VRAM reserve and no -ngl, so llama.cpp chooses the layer split.
    """
    values = validate_values(model_values(model))

    def supports(flag: str) -> bool:
        return capabilities is None or capabilities.supports(flag)

    engine_name = getattr(capabilities, 'display_name', None) or 'This llama.cpp build'

    def require(flag: str, feature: str, alternative: str) -> None:
        if not supports(flag):
            raise EngineSupportError(
                f'{engine_name} does not support {feature} ({flag}). {alternative}'
            )

    stripped = tuple(args)
    for aliases in (*FLAGS.values(), *EXTENDED_FLAGS.values(), _PROJECTOR_SWITCHES):
        stripped = remove_flags(stripped, aliases)
    result = list(stripped)

    if values['gpu_strategy'] == 'fit':
        require('--fit', 'automatic GPU fitting', 'Choose manual GPU layers, or a newer llama.cpp for this model.')
        result += ['--fit', 'on']
        if supports('--fit-target'):
            result += ['--fit-target', str(values['fit_target_mib'])]
    else:
        result += ['-ngl', str(values['recommended_gpu_layers'])]

    # Same order as v1.2, so an unchanged model keeps the same launch command.
    result += [
        '--ctx-size', str(values['recommended_context_length']),
        '--cache-type-k', values['cache_type_k'],
        '--cache-type-v', values['cache_type_v'],
    ]
    flash = values['flash_attention']
    if capabilities is None or getattr(capabilities, 'flash_attn_value', True):
        result += ['--flash-attn', flash]
    elif flash == 'on':
        result += ['-fa']  # older builds: a switch that turns flash attention on
    result += ['--n-predict', str(values['max_output_tokens'])]

    if values['threads'] is not None:
        require('--threads', 'a generation thread count', 'Set Generation threads to Auto.')
        result += ['--threads', str(values['threads'])]
    if values['threads_batch'] is not None:
        require('--threads-batch', 'a batch thread count', 'Set Batch threads to Auto.')
        result += ['--threads-batch', str(values['threads_batch'])]

    # Before v1.3 `vision` only described a model, so vision without a
    # projector simply means there is nothing to load.
    projector = model.projector_path if model.vision else None
    if projector is not None:
        if not projector.is_file():
            raise SupportingFileMissing(
                f'Vision projector for {model.display_name} not found: {projector}. '
                'Choose it again in Model tuning, or turn vision off.'
            )
        require('--mmproj', 'vision projectors', 'Turn vision off for this model, or use a newer llama.cpp.')
        result += ['--mmproj', str(projector)]

    result += list(values['extra_args'])
    return tuple(result)


def parse_launch(args: Sequence[str]) -> tuple[str | None, dict[str, object]]:
    """Import only recognised fields; do not expose the full command or environment."""
    lookup = {alias: key for key, aliases in FLAGS.items() for alias in aliases}
    lookup.update({'-m': 'path', '--model': 'path'})
    # v1.3 settings: threads, automatic fitting and the vision projector.
    lookup.update({alias: key for key in ('fit_target_mib', 'threads', 'threads_batch') for alias in EXTENDED_FLAGS[key]})
    lookup.update({alias: 'gpu_strategy' for alias in EXTENDED_FLAGS['fit']})
    lookup.update({alias: 'projector_path' for alias in EXTENDED_FLAGS['projector']})
    values = {}
    index = 0
    while index < len(args):
        token = args[index]
        flag, equals, inline = token.partition('=')
        key = lookup.get(flag)
        if key:
            if equals:
                value = inline
            elif index + 1 < len(args) and (not args[index + 1].startswith('-') or args[index + 1].lstrip('-').isdigit()):
                index += 1
                value = args[index]
            elif key in ('flash_attention', 'gpu_strategy'):
                value = 'on'  # a bare --flash-attn or --fit switch
            else:
                index += 1
                continue
            values[key] = value
        index += 1
    path = values.pop('path', None)
    if 'gpu_strategy' in values:
        values['gpu_strategy'] = 'fit' if str(values['gpu_strategy']).lower() in ('on', 'true', '1') else 'manual'
    return path, values


@dataclass(frozen=True)
class RunningSettings:
    pid: int
    values: dict


def running_settings(model: ModelConfig, executable: Path) -> list[RunningSettings]:
    """Read same-user, exact-executable, exact-model matches. Never claim ownership."""
    from .runtime import proc_cmdline, proc_executable, proc_start_ticks
    candidates = []
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit():
            continue
        try:
            if entry.stat().st_uid != os.getuid():
                continue
            pid = int(entry.name)
            ticks = proc_start_ticks(pid)
            if Path(proc_executable(pid)).resolve() != executable.resolve():
                continue
            path, values = parse_launch(proc_cmdline(pid)[1:])
            if not path:
                continue
            model_path = Path(path).expanduser()
            if not model_path.is_absolute():
                model_path = (entry / 'cwd').resolve() / model_path
            if model_path.resolve() != model.path.resolve() or proc_start_ticks(pid) != ticks:
                continue
            candidates.append(RunningSettings(pid, values))
        except (OSError, ValueError):
            continue
    return candidates
