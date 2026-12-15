"""Read the descriptive header of a GGUF file.

Only the key/value metadata at the start of the file is read, and reading
stops as soon as the descriptive keys have been seen (before the tokeniser
tables, which can be several megabytes). Tensor data is never touched, so
reading even a 30 GB model takes milliseconds.

The result is used to tell primary models apart from supporting files such
as vision projectors (mmproj), LoRA adapters and speculative-decoding heads,
and to pair a projector with the model it belongs to.
"""

from __future__ import annotations

import re
import struct
from dataclasses import dataclass
from pathlib import Path

_MAGIC = b"GGUF"
# Byte sizes of the fixed-width GGUF value types.
_FIXED = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_FORMAT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
_STRING = 8
_ARRAY = 9
# Never read more than this from a header, whatever the file claims.
_MAX_HEADER_BYTES = 16 * 1024 * 1024
_MAX_STRING = 1024 * 1024


@dataclass(frozen=True)
class GgufInfo:
    version: int
    tensor_count: int
    kv_count: int
    architecture: str | None = None
    file_type: str | None = None  # general.type: "model", "mmproj", "adapter", ...
    name: str | None = None
    basename: str | None = None
    block_count: int | None = None
    split_count: int | None = None

    @property
    def has_metadata(self) -> bool:
        return self.kv_count > 0


class _Reader:
    def __init__(self, fh):
        self.fh = fh
        self.used = 0

    def read(self, size: int) -> bytes:
        self.used += size
        if self.used > _MAX_HEADER_BYTES:
            raise ValueError("GGUF header is unexpectedly large")
        data = self.fh.read(size)
        if len(data) != size:
            raise ValueError("GGUF header is truncated")
        return data

    def skip(self, size: int) -> None:
        self.used += size
        if self.used > _MAX_HEADER_BYTES:
            raise ValueError("GGUF header is unexpectedly large")
        self.fh.seek(size, 1)

    def unpack(self, fmt: str):
        return struct.unpack(fmt, self.read(struct.calcsize(fmt)))[0]

    def string(self) -> str:
        length = self.unpack("<Q")
        if length > _MAX_STRING:
            raise ValueError("GGUF string is unexpectedly long")
        return self.read(length).decode("utf-8", errors="replace")

    def value(self, kind: int):
        if kind == _STRING:
            return self.string()
        if kind == _ARRAY:
            item_kind = self.unpack("<I")
            count = self.unpack("<Q")
            if item_kind == _STRING:
                for _ in range(count):
                    self.skip(self.unpack("<Q"))
            elif item_kind in _FIXED:
                self.skip(_FIXED[item_kind] * count)
            else:
                raise ValueError(f"unsupported GGUF array type {item_kind}")
            return None
        if kind in _FORMAT:
            return self.unpack(_FORMAT[kind])
        raise ValueError(f"unsupported GGUF value type {kind}")


def read_gguf_info(path: Path) -> GgufInfo | None:
    """Descriptive metadata of a GGUF file, or None when it is not readable GGUF."""
    try:
        with Path(path).open("rb") as fh:
            reader = _Reader(fh)
            if reader.read(4) != _MAGIC:
                return None
            version = reader.unpack("<I")
            if version < 2:
                # Version 1 used 32-bit counts; such files predate everything
                # this application supports. Report the bare minimum.
                return GgufInfo(version=version, tensor_count=0, kv_count=0)
            tensor_count = reader.unpack("<Q")
            kv_count = reader.unpack("<Q")
            values: dict[str, object] = {}
            block_key = None
            for _ in range(kv_count):
                key = reader.string()
                kind = reader.unpack("<I")
                if key.startswith("tokenizer."):
                    break  # descriptive keys come first; the rest is not needed
                value = reader.value(kind)
                if key in {"general.architecture", "general.type", "general.name", "general.basename", "split.count"}:
                    values[key] = value
                    if key == "general.architecture" and isinstance(value, str):
                        block_key = f"{value}.block_count"
                elif block_key is not None and key == block_key:
                    values["block_count"] = value
    except (OSError, ValueError, struct.error):
        return None

    def text(key: str) -> str | None:
        value = values.get(key)
        return value.strip() if isinstance(value, str) and value.strip() else None

    def number(key: str) -> int | None:
        value = values.get(key)
        return int(value) if isinstance(value, int) and not isinstance(value, bool) else None

    return GgufInfo(
        version=version,
        tensor_count=tensor_count,
        kv_count=kv_count,
        architecture=text("general.architecture"),
        file_type=text("general.type"),
        name=text("general.name"),
        basename=text("general.basename"),
        block_count=number("block_count"),
        split_count=number("split.count"),
    )


# --- Roles -------------------------------------------------------------------

ROLE_MODEL = "model"
ROLE_PROJECTOR = "projector"
ROLE_AUXILIARY = "auxiliary"

# general.type values that are never a model you can run on its own.
_AUXILIARY_TYPES = {
    "adapter": "a LoRA adapter",
    "lora": "a LoRA adapter",
    "imatrix": "an importance matrix",
    "vocab": "a vocabulary file",
    "control_vector": "a control vector",
}
# Architectures used only by supporting files.
_AUXILIARY_ARCHITECTURES = {
    "eagle": "a speculative-decoding head",
    "eagle3": "a speculative-decoding head",
    "medusa": "a speculative-decoding head",
}
_NAME_TOKENS = re.compile(r"[^a-z0-9]+")


def _tokens(name: str) -> list[str]:
    return [token for token in _NAME_TOKENS.split(name.lower()) if token]


def classify_gguf(path: Path, info: GgufInfo | None, *, split: bool = False) -> tuple[str, str | None]:
    """Whether a GGUF file is a primary model, a vision projector or another supporting file.

    Returns (role, reason); reason explains a non-model role in plain words.
    Metadata is trusted first. The file name is only used for conventions
    that are unambiguous (mmproj, mtp) or when the header cannot be read.
    """
    tokens = _tokens(Path(path).stem)
    if info is not None and info.has_metadata:
        file_type = (info.file_type or "").lower()
        architecture = (info.architecture or "").lower()
        if file_type == "mmproj" or architecture == "clip":
            return ROLE_PROJECTOR, "a vision projector (mmproj)"
        if file_type in _AUXILIARY_TYPES:
            return ROLE_AUXILIARY, _AUXILIARY_TYPES[file_type]
        if architecture in _AUXILIARY_ARCHITECTURES:
            return ROLE_AUXILIARY, _AUXILIARY_ARCHITECTURES[architecture]
        if architecture.endswith(("_mtp", "-mtp")) or "mtp" in tokens:
            return ROLE_AUXILIARY, "a multi-token prediction (speculative decoding) head"
        if info.tensor_count == 0 and not split and not info.split_count:
            return ROLE_AUXILIARY, "a vocabulary-only file with no model weights"
        return ROLE_MODEL, None
    # Header unreadable or empty: fall back to naming conventions.
    if "mmproj" in tokens:
        return ROLE_PROJECTOR, "a vision projector (mmproj)"
    if "lora" in tokens:
        return ROLE_AUXILIARY, "a LoRA adapter"
    if "mtp" in tokens:
        return ROLE_AUXILIARY, "a multi-token prediction (speculative decoding) head"
    return ROLE_MODEL, None


_QUANT_TOKEN = re.compile(r"^(?:i?q\d(?:_[a-z0-9]+)*|f16|f32|bf16|fp16|fp32|q\d+)$")


def comparable_name(text: str) -> str:
    """A file or model name reduced to what identifies the model.

    Drops the mmproj marker, quantisation labels and split suffixes, so
    "mmproj-Qwen4-35B-A3B-Q8_0" and "Qwen4-35B-A3B-Q4_K_M-00001-of-00003"
    both become "qwen4-35b-a3b".
    """
    text = re.sub(r"-\d{5}-of-\d{5}$", "", text, flags=re.IGNORECASE)
    parts = [part for part in re.split(r"[-_. ]+", text.lower()) if part]
    kept: list[str] = []
    index = 0
    while index < len(parts):
        part = parts[index]
        # Quantisation labels such as Q4_K_M are split by "_" into q4/k/m.
        if part == "mmproj" or part in {"model", "gguf"}:
            index += 1
            continue
        joined = part
        lookahead = index + 1
        while lookahead < len(parts) and len(parts[lookahead]) <= 2 and parts[lookahead].isalnum() and _QUANT_TOKEN.match(joined):
            candidate = f"{joined}_{parts[lookahead]}"
            if not _QUANT_TOKEN.match(candidate):
                break
            joined = candidate
            lookahead += 1
        if _QUANT_TOKEN.match(joined) or joined in {"ud", "imat", "imatrix"}:
            index = lookahead
            continue
        kept.append(part)
        index += 1
    return "-".join(kept)
