"""v1.3 llama-server command construction from per-model launch settings."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from ai_control_centre.config import load_models
from ai_control_centre.domain import ModelConfig
from ai_control_centre.engines import parse_help
from ai_control_centre.preferences import save_model_tuning, write_toml_atomic
from ai_control_centre.tuning import (
    BASELINE,
    EngineSupportError,
    SupportingFileMissing,
    build_llama_args,
    model_values,
    validate_values,
)

SERVICE_ARGS = (
    "-m", "/models/m.gguf",
    "-ngl", "{model.recommended_gpu_layers}",  # rendered value replaced below
    "--ctx-size", "999", "--n-predict", "8192",
    "--cache-type-k", "f16", "--cache-type-v", "f16",
    "--flash-attn", "on", "--temp", "0.2",
    "--host", "127.0.0.1", "--port", "8080",
)

NEW_HELP = """
-t,    --threads N                      number of CPU threads to use during generation (default: -1)
-tb,   --threads-batch N                number of threads to use during batch and prompt processing
-c,    --ctx-size N                     size of the prompt context (default: 0, 0 = loaded from model)
-n,    --predict, --n-predict N         number of tokens to predict (default: -1, -1 = infinity)
-fa,   --flash-attn [on|off|auto]       set Flash Attention use ('on', 'off', or 'auto', default: 'auto')
-ctk,  --cache-type-k TYPE              KV cache data type for K
-ctv,  --cache-type-v TYPE              KV cache data type for V
-ngl,  --gpu-layers, --n-gpu-layers N   max. number of layers to store in VRAM, either an exact number,
-fit,  --fit [on|off]                   whether to adjust unset arguments to fit in device memory ('on' or
-fitt, --fit-target MiB0,MiB1,MiB2,...
                                        target margin per device for --fit, comma-separated list of values,
-mm,   --mmproj FILE                    path to a multimodal projector file. see tools/mtmd/README.md
--mmproj-auto, --no-mmproj, --no-mmproj-auto
-m,    --model FNAME                    model path to load
"""
# An older build: bare flash-attention switch, no --fit, no projector, no batch threads.
OLD_HELP = """
-t,    --threads N                      number of threads to use during generation (default: 8)
-c,    --ctx-size N                     size of the prompt context (default: 4096)
-n,    --predict, --n-predict N         number of tokens to predict (default: -1)
-fa,   --flash-attn                     enable Flash Attention (default: disabled)
-ctk,  --cache-type-k TYPE              KV cache data type for K (default: f16)
-ctv,  --cache-type-v TYPE              KV cache data type for V (default: f16)
-ngl,  --gpu-layers, --n-gpu-layers N   number of layers to store in VRAM
-m,    --model FNAME                    model path
"""
NEW = parse_help(NEW_HELP, "llama.cpp-qwen4")
OLD = parse_help(OLD_HELP, "llama.cpp-old")


def _model(**changes) -> ModelConfig:
    base = ModelConfig(
        id="m", display_name="Model", path=Path("/models/m.gguf"),
        recommended_gpu_layers=22, recommended_context_length=16384, max_output_tokens=4096,
        cache_type_k="q8_0", cache_type_v="q8_0", flash_attention="auto",
        startup_timeout_seconds=240, tuning_reviewed=True, tuning_schema_version=1,
    )
    return replace(base, **changes)


def _flag_counts(args) -> Counter:
    return Counter(token for token in args if token.startswith("-") and not token.lstrip("-").isdigit())


def _value(args, flag):
    return args[args.index(flag) + 1]


def test_manual_gpu_layers_keep_v12_command_shape():
    args = build_llama_args(SERVICE_ARGS, _model(), NEW)
    assert _value(args, "-ngl") == "22"
    assert "--fit" not in args and "--fit-target" not in args  # llama.cpp's own default is left alone
    assert _value(args, "--ctx-size") == "16384" and _value(args, "--n-predict") == "4096"
    assert _value(args, "--flash-attn") == "auto"
    # Every managed flag appears exactly once; unrelated flags survive.
    counts = _flag_counts(args)
    assert all(count == 1 for count in counts.values()), counts
    assert ("--temp", "0.2") == (args[args.index("--temp")], _value(args, "--temp"))
    assert _value(args, "--port") == "8080"


def test_automatic_fit_replaces_gpu_layers_with_fit_and_reserve():
    args = build_llama_args(SERVICE_ARGS, _model(gpu_strategy="fit", fit_target_mib=1024), NEW)
    assert "-ngl" not in args and "--gpu-layers" not in args
    assert _value(args, "--fit") == "on" and _value(args, "--fit-target") == "1024"
    assert all(count == 1 for count in _flag_counts(args).values())


def test_reference_workstation_configuration(tmp_path):
    """The known-working Qwen4 launch from the development workstation."""
    projector = tmp_path / "mmproj-Qwen4-35B-A3B-Q8_0.gguf"
    projector.write_bytes(b"GGUF")
    model = _model(
        path=tmp_path / "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf", gpu_strategy="fit", fit_target_mib=1024,
        recommended_context_length=16384, threads=8, threads_batch=16, vision=True, projector_path=projector,
    )
    args = build_llama_args(("-m", str(model.path), "--host", "127.0.0.1", "--port", "8081", "--temp", "0.2"), model, NEW)
    for flag, value in (
        ("--mmproj", str(projector)), ("--ctx-size", "16384"), ("--threads", "8"), ("--threads-batch", "16"),
        ("--cache-type-k", "q8_0"), ("--cache-type-v", "q8_0"), ("--flash-attn", "auto"),
        ("--fit", "on"), ("--fit-target", "1024"), ("--port", "8081"), ("--temp", "0.2"),
    ):
        assert _value(args, flag) == value, flag
    assert "-ngl" not in args


def test_aliases_and_equals_forms_in_service_args_are_not_duplicated():
    service = ("-m", "x", "-c", "512", "--n-gpu-layers=5", "-fa", "--fit", "off", "-t", "4", "--mmproj", "/old.gguf", "--no-mmproj")
    args = build_llama_args(service, _model(threads=6), NEW)
    assert "-c" not in args and "--n-gpu-layers=5" not in args and "-fa" not in args
    assert "--mmproj" not in args and "--no-mmproj" not in args and "/old.gguf" not in args
    assert "--fit" not in args and _value(args, "--threads") == "6"
    assert all(count == 1 for count in _flag_counts(args).values())


def test_vision_off_or_unsupported_omits_projector_arguments(tmp_path):
    projector = tmp_path / "mmproj.gguf"
    projector.write_bytes(b"GGUF")
    on = build_llama_args(SERVICE_ARGS, _model(vision=True, projector_path=projector), NEW)
    assert _value(on, "--mmproj") == str(projector)
    off = build_llama_args(SERVICE_ARGS + ("--mmproj", str(projector)), _model(vision=False, projector_path=projector), NEW)
    assert "--mmproj" not in off and str(projector) not in off
    # v1.2 used `vision` only as a description: vision without a projector loads nothing.
    assert "--mmproj" not in build_llama_args(SERVICE_ARGS, _model(vision=True), NEW)


def test_missing_projector_is_reported_before_launch(tmp_path):
    with pytest.raises(SupportingFileMissing, match="Vision projector .* not found"):
        build_llama_args(SERVICE_ARGS, _model(vision=True, projector_path=tmp_path / "gone.gguf"), NEW)


def test_older_engine_refuses_unsupported_settings_with_a_clear_message(tmp_path):
    with pytest.raises(EngineSupportError, match="llama.cpp-old does not support automatic GPU fitting"):
        build_llama_args(SERVICE_ARGS, _model(gpu_strategy="fit"), OLD)
    with pytest.raises(EngineSupportError, match="batch thread count"):
        build_llama_args(SERVICE_ARGS, _model(threads_batch=16), OLD)
    projector = tmp_path / "p.gguf"
    projector.write_bytes(b"GGUF")
    with pytest.raises(EngineSupportError, match="vision projectors"):
        build_llama_args(SERVICE_ARGS, _model(vision=True, projector_path=projector), OLD)


def test_older_engine_stays_usable_with_manual_settings():
    args = build_llama_args(SERVICE_ARGS, _model(flash_attention="on", threads=8), OLD)
    assert _value(args, "-ngl") == "22" and "-fa" in args and "--flash-attn" not in args
    assert _value(args, "--threads") == "8"
    auto = build_llama_args(SERVICE_ARGS, _model(flash_attention="auto"), OLD)
    assert "-fa" not in auto and "--flash-attn" not in auto  # older builds have no "auto"


def test_unknown_capabilities_never_block_a_launch():
    args = build_llama_args(SERVICE_ARGS, _model(gpu_strategy="fit", threads_batch=16), None)
    assert _value(args, "--fit") == "on" and _value(args, "--threads-batch") == "16"


def test_advanced_arguments_are_separate_process_arguments():
    model = _model(extra_args=("--jinja", "--reasoning-budget", "0", "--chat-template-kwargs", '{"a": "b; rm -rf ~"}'))
    args = build_llama_args(SERVICE_ARGS, model, NEW)
    assert args[-5:] == ("--jinja", "--reasoning-budget", "0", "--chat-template-kwargs", '{"a": "b; rm -rf ~"}')


@pytest.mark.parametrize("bad", [("--port", "9000"), ("-ngl", "99"), ("--mmproj=/x",), ("-m", "other.gguf"), ("--fit", "on"), ("bad\narg",)])
def test_advanced_arguments_cannot_override_managed_settings(bad):
    with pytest.raises(ValueError):
        validate_values({**BASELINE, "extra_args": bad})


@pytest.mark.parametrize("changes, message", [
    ({"gpu_strategy": "magic"}, "GPU allocation"),
    ({"fit_target_mib": -1}, "VRAM reserve"),
    ({"threads": 0}, "Generation threads"),
    ({"threads_batch": "lots"}, "Batch threads"),
])
def test_invalid_extended_settings_are_rejected(changes, message):
    with pytest.raises(ValueError, match=message):
        validate_values({**BASELINE, **changes})


def test_auto_threads_mean_llama_cpp_default():
    values = validate_values({**BASELINE, "threads": "Auto", "threads_batch": ""})
    assert values["threads"] is None and values["threads_batch"] is None


def test_extended_settings_round_trip_through_models_toml(tmp_path):
    model_file = tmp_path / "m.gguf"
    model_file.write_bytes(b"GGUF" + b"\0" * 64)
    projector = tmp_path / "other" / "mmproj.gguf"
    projector.parent.mkdir()
    projector.write_bytes(b"GGUF")
    write_toml_atomic(tmp_path / "models.toml", {"models": {"m": {"path": str(model_file), "notes": "keep"}}})
    model = load_models(tmp_path / "models.toml", (tmp_path,))["m"]
    values = {
        **model_values(model), "gpu_strategy": "fit", "fit_target_mib": 1536, "threads": 8, "threads_batch": 16,
        "extra_args": ("--jinja",), "engine": "qwen4", "vision": True, "projector_path": projector,
    }
    save_model_tuning(tmp_path, model, values)
    saved = load_models(tmp_path / "models.toml", (tmp_path,))["m"]
    assert (saved.gpu_strategy, saved.fit_target_mib, saved.threads, saved.threads_batch) == ("fit", 1536, 8, 16)
    assert saved.extra_args == ("--jinja",) and saved.engine == "qwen4"
    assert saved.vision and saved.projector_path == projector and saved.notes == "keep"

    save_model_tuning(tmp_path, saved, {**model_values(saved), "threads": None, "extra_args": (), "engine": "default",
                                        "projector_path": None, "vision": False})
    again = load_models(tmp_path / "models.toml", (tmp_path,))["m"]
    assert again.threads is None and again.extra_args == () and again.engine is None
    assert again.projector_path is None and not again.vision
