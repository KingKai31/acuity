"""Deterministic PNG/JSON writers and readers (CONTRACTS C8)."""

import hashlib
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image as PILImage

from acuity.core.errors import ValidationError
from acuity.core.types import Image


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def encode_png(image: Image) -> bytes:
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValidationError(f"expected uint8 HxWx3 image, got {image.dtype} {image.shape}")
    buffer = io.BytesIO()
    PILImage.fromarray(image).save(buffer, format="PNG", compress_level=6, optimize=False)
    return buffer.getvalue()


def read_png(path: Path) -> Image:
    try:
        with PILImage.open(path) as handle:
            return np.array(handle.convert("RGB"), dtype=np.uint8)
    except OSError as exc:
        raise ValidationError(f"cannot read image {path}: {exc}") from exc


def dumps_json(obj: Any) -> bytes:
    text = json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)
    return (text + "\n").encode("utf-8")


def dumps_jsonl(rows: list[dict[str, Any]]) -> bytes:
    return "".join(
        json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n" for row in rows
    ).encode("utf-8")


def write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_bytes().decode("utf-8"))
    except (OSError, ValueError) as exc:
        raise ValidationError(f"cannot read JSON {path}: {exc}") from exc
