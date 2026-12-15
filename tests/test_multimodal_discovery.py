"""v1.3 GGUF discovery: primary models versus vision projectors and other supporting files."""

from __future__ import annotations

from pathlib import Path

from ai_control_centre.config import load_models
from ai_control_centre.gguf import (
    ROLE_AUXILIARY,
    ROLE_MODEL,
    ROLE_PROJECTOR,
    classify_gguf,
    comparable_name,
    read_gguf_info,
)
from ai_control_centre.models import discover_models, scan_gguf, smallest_complete_model
from ai_control_centre.preferences import write_toml_atomic


def _model(gguf, path: Path, name: str, arch: str = "qwen4exp", **extra) -> Path:
    return gguf(path, {"general.architecture": arch, "general.type": "model", "general.name": name,
                       f"{arch}.block_count": 40, **extra})


def _projector(gguf, path: Path, name: str) -> Path:
    return gguf(path, {"general.architecture": "clip", "general.type": "mmproj", "general.name": name,
                       "clip.has_vision_encoder": True})


def _qwen4_folder(gguf, root: Path) -> Path:
    """The reference layout: a three-part split model and its projector."""
    folder = root / "Qwen4-35B-A3B"
    _model(gguf, folder / "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf", "Qwen4-35B-A3B", tensors=0,
           **{"split.count": 3})
    for index in (2, 3):
        gguf(folder / f"Qwen4-35B-A3B-Q4_K_M-0000{index}-of-00003.gguf", {"split.no": index - 1})
    _projector(gguf, folder / "mmproj-Qwen4-35B-A3B-Q8_0.gguf", "Qwen4-35B-A3B")
    return folder


# --- Header reading ----------------------------------------------------------


def test_header_is_read_without_tokeniser_tables(gguf, tmp_path):
    path = gguf(tmp_path / "m.gguf", {
        "general.architecture": "llama", "general.name": "Tiny", "llama.block_count": 22,
        "tokenizer.ggml.tokens": ["a"] * 10, "general.type": "model",
    })
    info = read_gguf_info(path)
    assert info.architecture == "llama" and info.name == "Tiny" and info.block_count == 22
    # Reading stops at the tokeniser, so keys after it are not seen.
    assert info.file_type is None


def test_unreadable_files_are_not_gguf(tmp_path):
    bad = tmp_path / "bad.gguf"
    bad.write_bytes(b"NOPE" + b"\0" * 32)
    truncated = tmp_path / "short.gguf"
    truncated.write_bytes(b"GGUF\x03\0")
    assert read_gguf_info(bad) is None and read_gguf_info(truncated) is None


# --- Classification ----------------------------------------------------------


def test_projectors_adapters_and_heads_are_supporting_files(gguf, tmp_path):
    cases = {
        "mmproj by metadata": ({"general.type": "mmproj", "general.architecture": "clip"}, ROLE_PROJECTOR),
        "clip without type": ({"general.architecture": "clip"}, ROLE_PROJECTOR),
        "lora": ({"general.type": "adapter", "general.architecture": "llama"}, ROLE_AUXILIARY),
        "imatrix": ({"general.type": "imatrix"}, ROLE_AUXILIARY),
        "eagle head": ({"general.architecture": "eagle3"}, ROLE_AUXILIARY),
        "mtp head": ({"general.architecture": "qwen4_mtp"}, ROLE_AUXILIARY),
        "model": ({"general.type": "model", "general.architecture": "llama"}, ROLE_MODEL),
    }
    for label, (metadata, expected) in cases.items():
        path = gguf(tmp_path / f"{label.replace(' ', '-')}.gguf", metadata)
        assert classify_gguf(path, read_gguf_info(path))[0] == expected, label


def test_vocabulary_only_file_is_not_a_model_but_a_first_shard_is(gguf, tmp_path):
    vocab = gguf(tmp_path / "ggml-vocab-llama.gguf", {"general.architecture": "llama"}, tensors=0)
    assert classify_gguf(vocab, read_gguf_info(vocab))[0] == ROLE_AUXILIARY
    shard = gguf(tmp_path / "x-00001-of-00002.gguf", {"general.architecture": "llama"}, tensors=0)
    assert classify_gguf(shard, read_gguf_info(shard), split=True)[0] == ROLE_MODEL


def test_file_names_are_used_only_when_the_header_says_nothing(tmp_path):
    for name, expected in (
        ("mmproj-model-f16.gguf", ROLE_PROJECTOR),
        ("Qwen3-30B-MTP.gguf", ROLE_AUXILIARY),
        ("my-lora-adapter.gguf", ROLE_AUXILIARY),
        ("Eagle-7B.Q4_K_M.gguf", ROLE_MODEL),  # RWKV Eagle is a real model
        ("plain.gguf", ROLE_MODEL),
    ):
        path = tmp_path / name
        path.write_bytes(b"GGUF" + b"\0" * 64)
        assert classify_gguf(path, read_gguf_info(path))[0] == expected, name


def test_comparable_names_ignore_quantisation_split_and_mmproj_marker():
    assert comparable_name("mmproj-Qwen4-35B-A3B-Q8_0") == "qwen4-35b-a3b"
    assert comparable_name("Qwen4-35B-A3B-Q4_K_M-00001-of-00003") == "qwen4-35b-a3b"
    assert comparable_name("Qwen4-35B-A3B-UD-Q4_K_XL") == "qwen4-35b-a3b"
    assert comparable_name("gemma-3-27b-it-IQ4_XS") == "gemma-3-27b-it"
    assert comparable_name("mmproj-model-f16") == ""


# --- Discovery -----------------------------------------------------------------


def test_split_model_is_found_and_its_projector_is_excluded_and_paired(gguf, tmp_path):
    folder = _qwen4_folder(gguf, tmp_path)
    scan = scan_gguf([tmp_path])

    assert list(scan.models) == ["qwen4_35b_a3b_q4_k_m"]
    model = scan.models["qwen4_35b_a3b_q4_k_m"]
    assert model.split and model.complete and len(model.shard_paths) == 3
    assert model.block_count == 40 and model.gguf_name == "Qwen4-35B-A3B"
    assert model.projector_path == folder / "mmproj-Qwen4-35B-A3B-Q8_0.gguf"
    assert model.projector_auto and model.vision
    assert [p.path.name for p in scan.projectors] == ["mmproj-Qwen4-35B-A3B-Q8_0.gguf"]


def test_projector_is_never_the_lightest_prompt_helper_model(gguf, tmp_path):
    _qwen4_folder(gguf, tmp_path)
    small = _model(gguf, tmp_path / "small" / "SmolLM3-3B.Q8_0.gguf", "SmolLM3 3B", arch="smollm3")
    # Make the projector by far the smallest file on disk.
    (tmp_path / "Qwen4-35B-A3B" / "Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf").write_bytes(b"GGUF" + b"\0" * 4096)
    small.write_bytes(small.read_bytes() + b"\0" * 2048)
    models = discover_models([tmp_path])
    assert all("mmproj" not in model.path.name for model in models.values())
    assert smallest_complete_model(models).path == small


def test_auxiliary_files_are_reported_but_not_offered(gguf, tmp_path):
    gguf(tmp_path / "base" / "adapter.gguf", {"general.type": "adapter", "general.architecture": "llama"})
    gguf(tmp_path / "base" / "Qwen-MTP.gguf", {"general.type": "model", "general.architecture": "qwen4_mtp"})
    _model(gguf, tmp_path / "base" / "Qwen-Base.gguf", "Qwen Base", arch="llama")
    scan = scan_gguf([tmp_path])
    assert list(scan.models) == ["qwen_base"]
    assert sorted(item.path.name for item in scan.auxiliary) == ["Qwen-MTP.gguf", "adapter.gguf"]


def test_ambiguous_projectors_are_not_paired(gguf, tmp_path):
    folder = tmp_path / "vision"
    _model(gguf, folder / "Model-A.Q4_K_M.gguf", "Model A", arch="llama")
    _projector(gguf, folder / "mmproj-Model-A-f16.gguf", "Model A")
    _projector(gguf, folder / "mmproj-Model-A-Q8_0.gguf", "Model A")
    _model(gguf, folder / "Other.Q4_K_M.gguf", "Other", arch="llama")
    _projector(gguf, tmp_path / "elsewhere" / "mmproj-Other-f16.gguf", "Other")

    models = scan_gguf([tmp_path]).models
    assert models["model_a_q4_k_m"].projector_path is None  # two candidates: choose by hand
    assert models["other_q4_k_m"].projector_path is None  # different folder: not certain
    assert not models["model_a_q4_k_m"].vision


def test_model_without_vision_has_no_projector(gguf, tmp_path):
    _model(gguf, tmp_path / "Coder.Q4_K_M.gguf", "Coder", arch="qwen3moe")
    model = discover_models([tmp_path])["coder_q4_k_m"]
    assert model.projector_path is None and not model.vision and not model.projector_auto


def test_hidden_folders_such_as_download_caches_are_skipped(gguf, tmp_path):
    _model(gguf, tmp_path / "Real.gguf", "Real", arch="llama")
    _model(gguf, tmp_path / ".cache" / "huggingface" / "blob.gguf", "Blob", arch="llama")
    assert list(discover_models([tmp_path])) == ["real"]


def test_incomplete_split_model_stays_listed_but_incomplete(gguf, tmp_path):
    gguf(tmp_path / "Big-00002-of-00002.gguf", {"split.no": 1})
    model = discover_models([tmp_path])["big"]
    assert not model.complete and model.warning == "missing shard(s): 00001 of 00002"


# --- Configuration -------------------------------------------------------------


def test_configured_projector_vision_and_manual_choice(gguf, tmp_path):
    folder = _qwen4_folder(gguf, tmp_path / "models")
    chosen = _projector(gguf, tmp_path / "other" / "mmproj-custom.gguf", "Qwen4-35B-A3B")
    models_toml = tmp_path / "models.toml"
    write_toml_atomic(models_toml, {"models": {
        "qwen4": {"path": str(folder / "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"),
                  "projector_path": str(chosen)},
    }})
    model = load_models(models_toml, (tmp_path / "models",))["qwen4"]
    assert model.projector_path == chosen and model.vision and not model.projector_auto

    write_toml_atomic(models_toml, {"models": {
        "qwen4": {"path": str(folder / "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"), "vision": False},
    }})
    model = load_models(models_toml, (tmp_path / "models",))["qwen4"]
    assert not model.vision and model.projector_auto  # paired, but turned off by the user


def test_a_configured_projector_entry_cannot_be_used_as_a_model(gguf, tmp_path):
    projector = _projector(gguf, tmp_path / "outside" / "mmproj-x.gguf", "X")
    models_toml = tmp_path / "models.toml"
    write_toml_atomic(models_toml, {"models": {"x": {"path": str(projector)}}})
    model = load_models(models_toml, ())["x"]
    assert not model.complete and "vision projector" in model.warning


def test_existing_v12_vision_flag_without_projector_still_loads(tmp_path):
    model_file = tmp_path / "Coder.gguf"
    model_file.write_bytes(b"GGUF" + b"\0" * 64)
    models_toml = tmp_path / "models.toml"
    write_toml_atomic(models_toml, {"models": {"coder": {"path": str(model_file), "vision": False}}})
    model = load_models(models_toml, (tmp_path,))["coder"]
    assert model.complete and not model.vision and model.projector_path is None
