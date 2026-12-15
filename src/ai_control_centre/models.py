from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable, Mapping

from .domain import ModelConfig
from .gguf import ROLE_MODEL, ROLE_PROJECTOR, GgufInfo, classify_gguf, comparable_name, read_gguf_info

_SPLIT_RE = re.compile(
    r"^(?P<base>.+)-(?P<index>\d{5})-of-(?P<total>\d{5})\.gguf$",
    re.IGNORECASE,
)
_QUANT_RE = re.compile(r"(?i)(?:^|[-_.])((?:Q|IQ)\d(?:_[A-Z0-9]+)+|Q\d_[A-Z0-9]+|F16|BF16)(?:$|[-_.])")
_MODEL_TOKEN_RE = re.compile(r"\{model\.([a-zA-Z0-9_]+)\}")


def _slug(text: str) -> str:
    value = re.sub(r"[^a-zA-Z0-9]+", "_", text).strip("_").lower()
    return value or "model"


def _unique_id(base: str, path: Path, used: set[str]) -> str:
    candidate = _slug(base)
    if candidate not in used:
        used.add(candidate)
        return candidate
    suffix = hashlib.sha1(str(path).encode("utf-8")).hexdigest()[:8]
    candidate = f"{candidate}_{suffix}"
    used.add(candidate)
    return candidate


def _infer_quant(name: str) -> str | None:
    match = _QUANT_RE.search(name)
    return match.group(1).upper() if match else None


@dataclass(frozen=True)
class SupportingFile:
    """A GGUF file that is not a model on its own, such as a vision projector."""

    path: Path
    role: str  # gguf.ROLE_PROJECTOR or gguf.ROLE_AUXILIARY
    reason: str
    gguf_name: str | None = None

    @property
    def comparable(self) -> str:
        return comparable_name(self.path.stem)


@dataclass(frozen=True)
class GgufScan:
    models: dict[str, ModelConfig]
    projectors: tuple[SupportingFile, ...] = ()
    auxiliary: tuple[SupportingFile, ...] = ()


def _gguf_files(root: Path) -> list[Path]:
    """Every *.gguf below root, skipping hidden folders such as download caches."""
    found: list[Path] = []
    for folder, dirs, files in os.walk(root, followlinks=True):
        dirs[:] = sorted(name for name in dirs if not name.startswith("."))
        for name in files:
            if name.lower().endswith(".gguf"):
                path = Path(folder) / name
                if path.is_file():
                    found.append(path)
    return sorted(found)


def _metadata_fields(info: GgufInfo | None) -> dict:
    if info is None:
        return {}
    return {
        "architecture": info.architecture,
        "block_count": info.block_count,
        "gguf_name": info.name,
    }


def _same_model_name(a: str | None, b: str | None) -> bool:
    return bool(a and b and comparable_name(a) == comparable_name(b))


def associate_projector(model: ModelConfig, projectors: Iterable[SupportingFile]) -> SupportingFile | None:
    """The one vision projector that clearly belongs to model, or None.

    A projector qualifies only when it is in the model's own folder and its
    GGUF metadata name (or, without metadata, its file name) matches the
    model. When that is not certain, nothing is paired and the projector
    can be chosen by hand.
    """
    split = _SPLIT_RE.match(model.path.name)
    model_name = comparable_name(split.group("base") if split else model.path.stem)
    matches = []
    for projector in projectors:
        if projector.role != ROLE_PROJECTOR or projector.path.parent != model.path.parent:
            continue
        if model.gguf_name and projector.gguf_name:
            same = _same_model_name(model.gguf_name, projector.gguf_name)
        else:
            same = bool(model_name) and projector.comparable == model_name
        if same:
            matches.append(projector)
    return matches[0] if len(matches) == 1 else None


def discover_models(roots: Iterable[Path]) -> dict[str, ModelConfig]:
    return scan_gguf(roots).models


def scan_gguf(roots: Iterable[Path]) -> GgufScan:
    """Find GGUF models below roots and set supporting files apart.

    Split models are grouped by their -00001-of-0000N names. Vision
    projectors, adapters and speculative-decoding heads are reported
    separately and never offered as models.
    """
    singles: list[Path] = []
    split_groups: dict[tuple[Path, str, int], dict[int, Path]] = {}

    for root in roots:
        root = root.expanduser()
        if not root.is_dir():
            continue
        for path in _gguf_files(root):
            match = _SPLIT_RE.match(path.name)
            if match:
                total = int(match.group("total"))
                index = int(match.group("index"))
                key = (path.parent, match.group("base"), total)
                split_groups.setdefault(key, {})[index] = path
            else:
                singles.append(path)

    models: dict[str, ModelConfig] = {}
    supporting: list[SupportingFile] = []
    used: set[str] = set()

    for path in sorted(singles):
        info = read_gguf_info(path)
        role, reason = classify_gguf(path, info)
        if role != ROLE_MODEL:
            supporting.append(SupportingFile(path, role, reason or "a supporting file", info.name if info else None))
            continue
        model_id = _unique_id(path.stem, path, used)
        models[model_id] = ModelConfig(
            id=model_id,
            display_name=path.stem,
            path=path,
            shard_paths=(path,),
            expected_shards=1,
            complete=True,
            quant=_infer_quant(path.stem),
            **_metadata_fields(info),
        )

    for (parent, base, total), indexed in sorted(
        split_groups.items(), key=lambda item: str(item[0][0] / item[0][1])
    ):
        expected = set(range(1, total + 1))
        present = set(indexed)
        missing = sorted(expected - present)
        shard_paths = tuple(indexed[index] for index in sorted(indexed))
        launch_path = indexed.get(1, shard_paths[0])
        complete = not missing and 1 in indexed
        warning = None
        if missing:
            preview = ", ".join(f"{index:05d}" for index in missing[:8])
            if len(missing) > 8:
                preview += ", ..."
            warning = f"missing shard(s): {preview} of {total:05d}"
        elif 1 not in indexed:
            warning = "first shard is missing"

        # The first shard carries the metadata of a split file.
        info = read_gguf_info(indexed[1]) if 1 in indexed else None
        role, reason = classify_gguf(launch_path, info, split=True)
        if role != ROLE_MODEL:
            supporting.append(SupportingFile(launch_path, role, reason or "a supporting file", info.name if info else None))
            continue

        model_id = _unique_id(base, launch_path, used)
        models[model_id] = ModelConfig(
            id=model_id,
            display_name=base,
            path=launch_path,
            shard_paths=shard_paths,
            expected_shards=total,
            complete=complete,
            warning=warning,
            quant=_infer_quant(base),
            **_metadata_fields(info),
        )

    projectors = tuple(item for item in supporting if item.role == ROLE_PROJECTOR)
    for model_id, model in list(models.items()):
        projector = associate_projector(model, projectors)
        if projector is not None:
            models[model_id] = replace(model, projector_path=projector.path, projector_auto=True, vision=True)

    return GgufScan(
        models=models,
        projectors=projectors,
        auxiliary=tuple(item for item in supporting if item.role != ROLE_PROJECTOR),
    )


def model_field_value(model: ModelConfig, field: str, defaults: Mapping[str, str]) -> str:
    if field == "path":
        return str(model.path)
    if field == "id":
        return model.id
    if field == "display_name":
        return model.display_name

    if not hasattr(model, field):
        raise ValueError(f"Unknown model template field: {field}")

    value = getattr(model, field)
    if value is None:
        if field in defaults:
            return str(defaults[field])
        raise ValueError(
            f"Model '{model.id}' has no value for '{field}' and the service has no model default"
        )
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def render_model_args(
    args: tuple[str, ...],
    model: ModelConfig,
    defaults: Mapping[str, str],
) -> tuple[str, ...]:
    if not model.complete:
        raise ValueError(f"Model '{model.id}' is incomplete: {model.warning or 'missing files'}")

    def replace_token(match: re.Match[str]) -> str:
        return model_field_value(model, match.group(1), defaults)

    return tuple(_MODEL_TOKEN_RE.sub(replace_token, arg) for arg in args)


def apply_model_overrides(base: ModelConfig, **overrides) -> ModelConfig:
    values = {key: value for key, value in overrides.items() if value is not None}
    return replace(base, **values)


def model_total_size_bytes(model: ModelConfig) -> int | None:
    """Return total on-disk GGUF size, summing split shards when present."""
    paths = model.shard_paths or (model.path,)
    total = 0
    try:
        for path in paths:
            total += path.stat().st_size
    except OSError:
        return None
    return total


def smallest_complete_model(models: Mapping[str, ModelConfig]) -> ModelConfig | None:
    """Choose the lightest complete local GGUF model with a measurable file size."""
    candidates: list[tuple[int, str, ModelConfig]] = []
    for model in models.values():
        if not model.complete:
            continue
        size = model_total_size_bytes(model)
        if size is None:
            continue
        candidates.append((size, model.id, model))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1]))
    return candidates[0][2]
