import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ml_product_management.config import PipelineError
from ml_product_management.training.config import read_yaml, safe_name, safe_relative

DEFAULT_CONFIG = Path("configs/serving.yaml")


@dataclass(frozen=True)
class ServingConfig:
    model_s3_path: str
    model_name: str = "cifar_cnn"
    model_version: str = "1"
    repository: str = "model_repository"
    artifacts: str = "artifacts/serving"
    cache: str = "data/processed/serving"
    max_batch_size: int = 64
    instances: int = 2
    queue_delay_us: int = 500
    intra_op_threads: int = 2
    workers: int = 16
    triton_url: str = "triton:8000"
    service_url: str = "http://localhost:8080"
    timeout: float = 30

    @classmethod
    def load(cls, path: Path = DEFAULT_CONFIG) -> "ServingConfig":
        try:
            config = cls(**read_yaml(path))
            safe_relative(config.model_s3_path)
            safe_name(config.model_name)
            if not isinstance(config.model_version, str) or not config.model_version.isdecimal():
                raise ValueError("model_version must be a positive integer string")
            if int(config.model_version) < 1:
                raise ValueError("model_version must be positive")
            for name in ("max_batch_size", "instances", "intra_op_threads", "workers"):
                value = getattr(config, name)
                if type(value) is not int or value < 1:
                    raise ValueError(f"{name} must be a positive integer")
            if config.max_batch_size < 2 or type(config.queue_delay_us) is not int:
                raise ValueError("max_batch_size must exceed 1; queue_delay_us must be an integer")
            if (
                config.queue_delay_us < 0
                or not math.isfinite(config.timeout)
                or config.timeout <= 0
            ):
                raise ValueError("invalid queue delay or timeout")
            return config
        except (TypeError, ValueError, AttributeError) as error:
            raise PipelineError(f"Invalid serving config: {error}") from error

    @property
    def prefix(self) -> str:
        return self.model_s3_path.rstrip("/") + "/"

    @property
    def artifact_dir(self) -> Path:
        return Path(self.artifacts)


def read_json(path: Path) -> dict[str, Any]:
    value: Any = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise PipelineError(f"Expected a JSON object: {path}")
    return value


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
