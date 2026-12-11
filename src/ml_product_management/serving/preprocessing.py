import io
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from PIL import Image, UnidentifiedImageError

from ml_product_management.config import PipelineError
from ml_product_management.serving.config import read_json

FloatArray = npt.NDArray[np.float32]


def read_stats(path: Path) -> dict[str, Any]:
    stats = read_json(path)
    mean = np.asarray(stats["mean"], dtype=np.float32)
    std = np.asarray(stats["std"], dtype=np.float32)
    if (
        stats.get("source") != "train"
        or mean.shape != (3,)
        or std.shape != (3,)
        or not np.isfinite(mean).all()
        or not np.isfinite(std).all()
        or not (std > 0).all()
    ):
        raise PipelineError("stats.json requires finite RGB train mean and positive std")
    return stats


def preprocess(payload: bytes, stats: dict[str, Any]) -> FloatArray:
    if not payload:
        raise ValueError("The image is empty")
    try:
        with Image.open(io.BytesIO(payload)) as source:
            if source.format not in {"PNG", "JPEG"}:
                raise ValueError("Only PNG and JPEG images are supported")
            image = source.convert("RGB")
            if image.size != (32, 32):
                image = image.resize((32, 32), Image.Resampling.BILINEAR)
            pixels = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / np.float32(255)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise ValueError("Cannot decode PNG/JPEG image") from error
    mean = np.asarray(stats["mean"], dtype=np.float32).reshape(3, 1, 1)
    std = np.asarray(stats["std"], dtype=np.float32).reshape(3, 1, 1)
    return np.ascontiguousarray(((pixels - mean) / std)[None], dtype=np.float32)
