import argparse
import asyncio
import math
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from ml_product_management.config import PipelineError
from ml_product_management.data.dataset import Annotation
from ml_product_management.s3.storage import S3Storage
from ml_product_management.serving.client import check_health, validate_prediction
from ml_product_management.serving.config import DEFAULT_CONFIG, ServingConfig, write_json
from ml_product_management.serving.dataset import download_test
from ml_product_management.training.config import safe_relative
from ml_product_management.training.metrics import Metrics, from_confusion


async def evaluate_service(
    config: ServingConfig,
    root: Path,
    annotation: Annotation,
    client: httpx.AsyncClient,
) -> Metrics:
    await check_health(client, config)
    classes = annotation["classes"]
    matrix = np.zeros((len(classes), len(classes)), dtype=np.int64)
    loss_sum = 0.0
    for index, record in enumerate(annotation["images"], 1):
        payload = (root / safe_relative(record["file_name"])).read_bytes()
        response = await client.post(
            "/predict", files={"file": ("image.png", payload, "image/png")}
        )
        response.raise_for_status()
        probabilities = validate_prediction(response.json(), config, classes)
        label = record["label"]
        loss_sum -= math.log(max(float(probabilities[label]), np.finfo(np.float64).tiny))
        matrix[label, int(probabilities.argmax())] += 1
        if index % 1000 == 0:
            print(f"Verified {index}/{len(annotation['images'])} images", flush=True)
    return from_confusion(loss_sum, matrix)


def compare(
    actual: Metrics, expected: dict[str, float], tolerances: dict[str, float]
) -> tuple[str, bool]:
    lines = [
        "| Metric | Training | Service | Absolute difference | Tolerance |",
        "|---|---:|---:|---:|---:|",
    ]
    passed = True
    for name, value in actual.to_dict().items():
        reference, tolerance = float(expected[name]), tolerances[name]
        if not math.isfinite(reference) or not math.isfinite(tolerance) or tolerance < 0:
            raise PipelineError("Metrics and tolerances must be finite; tolerances nonnegative")
        difference = abs(value - reference)
        passed &= math.isfinite(value) and difference <= tolerance
        lines.append(
            f"| {name} | {reference:.10f} | {value:.10f} | {difference:.10g} | {tolerance:g} |"
        )
    return "\n".join(lines) + "\n", passed


async def verify(
    config: ServingConfig, tolerances: dict[str, float], output: Path, url: str | None = None
) -> bool:
    root, annotation, reference = download_test(config, S3Storage.from_env(config.workers))
    async with httpx.AsyncClient(
        base_url=url or config.service_url, timeout=config.timeout, trust_env=False
    ) as client:
        actual = await evaluate_service(config, root, annotation, client)
    table, passed = compare(actual, reference["test"], tolerances)
    print(table, flush=True)
    output.mkdir(parents=True, exist_ok=True)
    (output / "verification.md").write_text(table, encoding="utf-8")
    result: dict[str, Any] = {
        "model_uri": reference["model_uri"],
        "data_s3_path": reference["config"]["data"]["s3_path"],
        "num_images": len(annotation["images"]),
        "training": reference["test"],
        "service": actual.to_dict(),
        "tolerances": tolerances,
        "passed": passed,
    }
    write_json(output / "verification.json", result)
    return passed


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify every test image through POST /predict")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--url")
    parser.add_argument("--output", type=Path, default=Path("artifacts/serving"))
    for name in ("loss", "accuracy", "macro-f1"):
        parser.add_argument(f"--{name}-tolerance", type=float, default=1e-4)
    args = parser.parse_args()
    tolerances = {
        "loss": args.loss_tolerance,
        "accuracy": args.accuracy_tolerance,
        "macro_f1": args.macro_f1_tolerance,
    }
    try:
        if any(not math.isfinite(value) or value < 0 for value in tolerances.values()):
            raise PipelineError("Tolerances must be finite and nonnegative")
        passed = asyncio.run(
            verify(ServingConfig.load(args.config), tolerances, args.output, args.url)
        )
    except (PipelineError, OSError, ValueError, KeyError, httpx.HTTPError) as error:
        raise SystemExit(str(error)) from None
    if not passed:
        raise SystemExit("Service metrics exceed tolerances")


if __name__ == "__main__":
    main()
