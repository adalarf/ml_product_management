import argparse
import asyncio
import csv
import os
import platform
import random
import re
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from ml_product_management.config import PipelineError
from ml_product_management.s3.storage import S3Storage
from ml_product_management.serving.client import check_health, validate_prediction
from ml_product_management.serving.config import DEFAULT_CONFIG, ServingConfig, write_json
from ml_product_management.serving.dataset import download_test
from ml_product_management.training.config import safe_relative


@dataclass(frozen=True)
class Sample:
    workers: int
    worker: int
    request: int
    image: int
    milliseconds: float
    success: bool
    error: str


async def phase(
    client: httpx.AsyncClient,
    config: ServingConfig,
    classes: list[str],
    payloads: list[bytes],
    indices: list[int],
    workers: int,
) -> tuple[list[Sample], float]:
    async def worker(number: int) -> list[Sample]:
        samples = []
        for request in range(number, len(indices), workers):
            image = indices[request]
            start = time.perf_counter()
            error = ""
            try:
                response = await client.post(
                    "/predict", files={"file": ("image.png", payloads[image], "image/png")}
                )
                response.raise_for_status()
                elapsed = (time.perf_counter() - start) * 1000
                validate_prediction(response.json(), config, classes)
            except (httpx.HTTPError, PipelineError, ValueError, KeyError, TypeError) as failure:
                elapsed = (time.perf_counter() - start) * 1000
                error = str(failure) or type(failure).__name__
            samples.append(Sample(workers, number, request, image, elapsed, not error, error))
        return samples

    started = time.perf_counter()
    groups = await asyncio.gather(*(worker(number) for number in range(workers)))
    elapsed = time.perf_counter() - started
    return sorted(
        (sample for group in groups for sample in group), key=lambda s: s.request
    ), elapsed


def summarize(samples: list[Sample], elapsed: float) -> dict[str, Any]:
    successful = [sample.milliseconds for sample in samples if sample.success]
    result: dict[str, Any] = {
        "workers": samples[0].workers,
        "requests": len(samples),
        "errors": len(samples) - len(successful),
        "rps": len(successful) / elapsed,
        "seconds": elapsed,
    }
    for name, value in zip(
        ("mean", "median", "p90", "p95"),
        (
            [float(np.mean(successful)), *np.percentile(successful, [50, 90, 95]).tolist()]
            if successful
            else [None] * 4
        ),
        strict=True,
    ):
        result[name] = value
    return result


def inference_counters(payload: str, config: ServingConfig) -> dict[str, float]:
    counters: dict[str, float] = {}
    for line in payload.splitlines():
        match = re.fullmatch(r"(nv_inference_\w+)\{([^}]+)\}\s+(\S+)", line)
        if (
            match
            and f'model="{config.model_name}"' in match[2].split(",")
            and f'version="{config.model_version}"' in match[2].split(",")
        ):
            counters[match[1]] = counters.get(match[1], 0.0) + float(match[3])
    return counters


def report(rows: list[dict[str, Any]], conditions: dict[str, Any]) -> str:
    instances = sum(group["count"] for group in conditions.get("Model instances", []))
    batching = conditions.get("Dynamic batching", {})
    preferred = ", ".join(str(size) for size in batching.get("preferred_batch_size", []))
    lines = [
        "# Нагрузочный тест",
        "",
        "## Условия",
        "",
        f"- Процессор: {conditions.get('CPU', 'не указан')}, "
        f"ядер: {conditions.get('Physical cores', 'не указано')}, "
        f"потоков: {conditions.get('Logical CPUs visible to client', 'не указано')}.",
        f"- ОС клиента: {conditions.get('Client OS', 'не указана')}.",
        f"- Размещение: {conditions.get('Placement', 'не указано')}.",
        f"- Triton: {conditions.get('Triton version', 'не указана')}; "
        f"экземпляров модели на CPU: {instances}.",
        f"- `dynamic_batching`: ожидание до "
        f"{batching.get('max_queue_delay_microseconds', 'не указано')} мкс"
        + (f", предпочтительный размер батча — {preferred}." if preferred else "."),
    ]
    lines.extend(
        [
            "",
            "## Результаты",
            "",
            "| Workers | Запросов | Ошибок | RPS | Среднее, мс | Медиана, мс | "
            "p90, мс | p95, мс |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in rows:
        cells = [str(row[name]) for name in ("workers", "requests", "errors")]
        cells.extend(
            "—" if row[name] is None else f"{row[name]:.3f}"
            for name in ("rps", "mean", "median", "p90", "p95")
        )
        lines.append("| " + " | ".join(cells) + " |")
    first, last = rows[0], rows[-1]
    peak = max(rows, key=lambda row: row["rps"])
    plateau = next(
        (
            right["workers"]
            for left, right in zip(rows, rows[1:], strict=False)
            if right["rps"] < left["rps"] * 1.05
        ),
        None,
    )
    lines.extend(["", "## Выводы", ""])
    if any(row["errors"] for row in rows):
        lines.append("В тесте были ошибки; их причины сохранены в CSV с замерами.")
    lines.append(f"Максимальный RPS — {peak['rps']:.3f} при {peak['workers']} workers.")
    if first["p95"] is not None and last["p95"] is not None:
        lines.append(
            f"При увеличении workers с {first['workers']} до {last['workers']} "
            f"задержка p95 меняется с {first['p95']:.3f} до {last['p95']:.3f} мс."
        )
    lines.append(
        f"Заметный рост RPS прекращается при {plateau} workers."
        if plateau is not None
        else "В проверенном диапазоне рост RPS не прекращается."
    )
    if plateau is not None:
        stable_triton = (
            first.get("queue_us") is not None
            and last.get("queue_us") is not None
            and first.get("inference_us") is not None
            and last.get("inference_us") is not None
            and last["queue_us"] + last["inference_us"]
            <= 1.2 * (first["queue_us"] + first["inference_us"])
        )
        lines.append(
            "Время очереди и вычислений в Triton почти не растёт, поэтому вероятная "
            "причина ограничения RPS — обработка HTTP-запросов и общая нагрузка на CPU."
            if stable_triton
            else "Возможные причины ограничения RPS — очередь запросов и нагрузка на CPU."
        )
    return "\n".join(lines) + "\n"


async def benchmark(config: ServingConfig, args: argparse.Namespace) -> bool:
    root, annotation, reference = download_test(config, S3Storage.from_env(config.workers))
    payloads = [
        (root / safe_relative(record["file_name"])).read_bytes() for record in annotation["images"]
    ]
    rows = []
    raw: list[Sample] = []
    async with httpx.AsyncClient(
        base_url=args.url or config.service_url,
        timeout=config.timeout,
        limits=httpx.Limits(max_connections=max(args.workers), max_keepalive_connections=32),
        trust_env=False,
    ) as client:
        await check_health(client, config)
        async with httpx.AsyncClient(timeout=config.timeout, trust_env=False) as triton:
            server = await triton.get(args.triton_http_url.rstrip("/") + "/v2")
            server.raise_for_status()
            model = await triton.get(
                args.triton_http_url.rstrip("/")
                + f"/v2/models/{config.model_name}/versions/{config.model_version}/config"
            )
            model.raise_for_status()
        actual_config = model.json()
        for workers in args.workers:
            rng = random.Random(args.seed)
            indices = [rng.randrange(len(payloads)) for _ in range(args.warmup + args.requests)]
            warmup, _ = await phase(
                client, config, annotation["classes"], payloads, indices[: args.warmup], workers
            )
            if any(not sample.success for sample in warmup):
                raise PipelineError(
                    "Warmup failed: " + next(s.error for s in warmup if not s.success)
                )
            before_response = await client.get(args.triton_metrics_url)
            before_response.raise_for_status()
            before = inference_counters(before_response.text, config)
            samples, elapsed = await phase(
                client, config, annotation["classes"], payloads, indices[args.warmup :], workers
            )
            raw.extend(samples)
            row = summarize(samples, elapsed)
            after_response = await client.get(args.triton_metrics_url)
            after_response.raise_for_status()
            after = inference_counters(after_response.text, config)
            count = after.get("nv_inference_count", 0) - before.get("nv_inference_count", 0)
            executions = after.get("nv_inference_exec_count", 0) - before.get(
                "nv_inference_exec_count", 0
            )
            queue = after.get("nv_inference_queue_duration_us", 0) - before.get(
                "nv_inference_queue_duration_us", 0
            )
            row["queue_us"] = queue / count if count > 0 else None
            inference = after.get("nv_inference_compute_infer_duration_us", 0) - before.get(
                "nv_inference_compute_infer_duration_us", 0
            )
            row["inference_us"] = inference / count if count > 0 else None
            row["batch_size"] = count / executions if executions > 0 else None
            rows.append(row)
            print(f"Workers={workers}: {row}", flush=True)
    args.raw.parent.mkdir(parents=True, exist_ok=True)
    with args.raw.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(asdict(raw[0])))
        writer.writeheader()
        writer.writerows(asdict(sample) for sample in raw)
    conditions = {
        "Measured at (UTC)": datetime.now(UTC).isoformat(),
        "Model": reference["model_uri"],
        "Dataset": reference["config"]["data"]["s3_path"],
        "Client OS": f"{platform.system()} {platform.release()}",
        "CPU": args.cpu or platform.processor() or "unknown (supply --cpu)",
        "Physical cores": args.physical_cores or "unknown (supply --physical-cores)",
        "Logical CPUs visible to client": os.cpu_count(),
        "Placement": args.placement,
        "Triton version": server.json()["version"],
        "Model instances": actual_config["instance_group"],
        "Dynamic batching": actual_config["dynamic_batching"],
        "ORT parameters": actual_config.get("parameters", {}),
        "Seed": args.seed,
        "Warmup requests per step": args.warmup,
        "Measured requests per step": args.requests,
        "Raw samples": args.raw.as_posix(),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(report(rows, conditions), encoding="utf-8")
    write_json(args.raw.with_suffix(".json"), {"conditions": conditions, "results": rows})
    return all(row["errors"] == 0 for row in rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Closed-loop POST /predict load test")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--url")
    parser.add_argument("--triton-http-url", default="http://localhost:8000")
    parser.add_argument("--triton-metrics-url", default="http://localhost:8002/metrics")
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 2, 5, 10])
    parser.add_argument("--requests", type=int, default=1000)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu")
    parser.add_argument("--physical-cores", type=int)
    parser.add_argument(
        "--placement",
        default="клиент на хосте, сервис в Linux-контейнерах Docker на той же машине",
    )
    parser.add_argument("--raw", type=Path, default=Path("artifacts/serving/load_test.csv"))
    parser.add_argument("--report", type=Path, default=Path("reports/load_test.md"))
    args = parser.parse_args()
    if args.requests < 1000 or args.warmup < 1 or any(n < 1 for n in args.workers):
        parser.error("requests must be >= 1000; warmup and workers must be positive")
    if len(set(args.workers)) != len(args.workers):
        parser.error("worker counts must be unique")
    try:
        passed = asyncio.run(benchmark(ServingConfig.load(args.config), args))
    except (PipelineError, OSError, ValueError, KeyError, httpx.HTTPError) as error:
        raise SystemExit(str(error)) from None
    if not passed:
        raise SystemExit("Load test recorded failed requests; see raw samples")


if __name__ == "__main__":
    main()
