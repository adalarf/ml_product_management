import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from ml_product_management.config import PipelineError
from ml_product_management.data.dataset import Annotation, ImageRecord, read_annotation
from ml_product_management.s3.storage import S3Storage
from ml_product_management.serving.config import ServingConfig, read_json
from ml_product_management.training.config import RunConfig
from ml_product_management.training.data import fetch_checked


def download_test(
    config: ServingConfig, storage: S3Storage
) -> tuple[Path, Annotation, dict[str, Any]]:
    identity = hashlib.sha256(
        f"{storage.endpoint_url}|{storage.uri(config.prefix)}".encode()
    ).hexdigest()[:16]
    cache = Path(config.cache) / identity
    cache.mkdir(parents=True, exist_ok=True)
    for name in ("config.yaml", "metrics.json"):
        storage.download_file(config.prefix + name, cache / name)
    run = RunConfig.load(cache / "config.yaml")
    metrics = read_json(cache / "metrics.json")
    if (
        config.prefix != f"models/{run.experiment_name}/{run.run_name}/"
        or metrics["config"] != run.to_dict()
        or metrics["model_uri"] != storage.uri(config.prefix)
    ):
        raise PipelineError("S3 run artifacts do not match the requested model")
    prefix = run.data.s3_path.rstrip("/") + "/"
    root = cache / "dataset"
    storage.download_file(prefix + "manifest.json", root / "manifest.json")
    manifest = read_json(root / "manifest.json")
    info = manifest["files"]["annotations/test.json"]
    fetch_checked(storage, prefix, root, "annotations/test.json", info["sha256"], info["size"])
    annotation = read_annotation(root / "annotations/test.json", "")
    records = annotation["images"]
    if (
        not annotation["classes"]
        or not records
        or len(records) != manifest["num_images"]["test"]
        or len({record["image_id"] for record in records}) != len(records)
    ):
        raise PipelineError("Invalid or incomplete test annotation")

    def fetch(record: ImageRecord) -> None:
        label = record["label"]
        if not 0 <= label < len(annotation["classes"]):
            raise PipelineError("Test label is out of range")
        if record["label_name"] != annotation["classes"][label]:
            raise PipelineError("Test class names disagree with labels")
        fetch_checked(storage, prefix, root, record["file_name"], record["sha256"])

    with ThreadPoolExecutor(max_workers=config.workers) as pool:
        list(pool.map(fetch, records))
    return root, annotation, metrics
