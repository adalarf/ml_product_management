import argparse
import shutil
import tempfile
from dataclasses import asdict
from pathlib import Path
from string import Template
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

from ml_product_management.config import PipelineError
from ml_product_management.data.dataset import read_annotation
from ml_product_management.s3.storage import S3Storage
from ml_product_management.serving.config import (
    DEFAULT_CONFIG,
    ServingConfig,
    read_json,
    write_json,
)
from ml_product_management.serving.preprocessing import read_stats
from ml_product_management.training.config import RunConfig
from ml_product_management.training.data import fetch_checked
from ml_product_management.training.models import build_model


def export_onnx(model: nn.Module, path: Path, maximum: int) -> dict[str, float]:
    model.eval()
    torch.set_num_threads(2)
    generator = torch.Generator().manual_seed(42)
    sample = torch.randn(2, 3, 32, 32, generator=generator)
    torch.onnx.export(
        model,
        (sample,),
        str(path),
        input_names=["input"],
        output_names=["logits"],
        opset_version=18,
        dynamo=True,
        verbose=False,
        dynamic_shapes=({0: torch.export.Dim("batch", min=1, max=maximum)},),
        external_data=False,
    )
    onnx.checker.check_model(str(path))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    if isinstance(session.get_inputs()[0].shape[0], int):
        raise PipelineError("ONNX batch dimension is static")
    differences = {}
    for batch in sorted({1, 2, maximum}):
        tensor = torch.randn(batch, 3, 32, 32, generator=generator)
        with torch.no_grad():
            expected = model(tensor).numpy()
        actual = session.run(["logits"], {"input": tensor.numpy()})[0]
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
        differences[str(batch)] = float(np.max(np.abs(actual - expected)))
    return differences


def export(config: ServingConfig, storage: S3Storage) -> dict[str, Any]:
    destination = Path(config.repository) / config.model_name
    destination.mkdir(parents=True, exist_ok=True)
    config.artifact_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=config.artifact_dir) as temporary:
        root = Path(temporary)
        for name in ("model.pt", "config.yaml", "metrics.json"):
            storage.download_file(config.prefix + name, root / name)
        run = RunConfig.load(root / "config.yaml")
        metrics = read_json(root / "metrics.json")
        checkpoint = torch.load(root / "model.pt", map_location="cpu", weights_only=True)
        if (
            config.prefix != f"models/{run.experiment_name}/{run.run_name}/"
            or checkpoint["config"] != run.to_dict()
            or metrics["config"] != run.to_dict()
            or checkpoint["model"] != run.to_dict()["model"]
            or checkpoint["best_epoch"] != metrics["best_epoch"]
            or metrics["model_uri"] != storage.uri(config.prefix)
        ):
            raise PipelineError("Checkpoint, config and metrics refer to different runs")
        data_prefix = run.data.s3_path.rstrip("/") + "/"
        if checkpoint["data_uri"].rstrip("/") != storage.uri(data_prefix).rstrip("/"):
            raise PipelineError("Checkpoint data URI does not match the selected dataset")
        storage.download_file(data_prefix + "manifest.json", root / "manifest.json")
        manifest = read_json(root / "manifest.json")
        info = manifest["files"]["stats.json"]
        fetch_checked(storage, data_prefix, root, "stats.json", info["sha256"], info["size"])
        stats = read_stats(root / "stats.json")
        if stats != checkpoint["normalization"]:
            raise PipelineError("Dataset statistics differ from checkpoint normalization")
        classes = checkpoint["classes"]
        if not classes or len(set(classes)) != len(classes):
            raise PipelineError("Invalid checkpoint classes")
        info = manifest["files"]["annotations/test.json"]
        fetch_checked(
            storage, data_prefix, root, "annotations/test.json", info["sha256"], info["size"]
        )
        annotation = read_annotation(root / "annotations/test.json", "")
        if annotation["classes"] != classes:
            raise PipelineError("Test classes differ from checkpoint classes")
        examples = []
        labels: set[int] = set()
        for record in annotation["images"]:
            label = record["label"]
            if not 0 <= label < len(classes) or record["label_name"] != classes[label]:
                raise PipelineError("Invalid test class label")
            if label in labels:
                continue
            fetch_checked(storage, data_prefix, root, record["file_name"], record["sha256"])
            name = "examples/" + Path(record["file_name"]).name
            target = config.artifact_dir / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / record["file_name"], target)
            examples.append({"file_name": name, "label": label})
            labels.add(label)
            if len(examples) == 5:
                break
        if len(examples) != 5:
            raise PipelineError("Test dataset must contain at least five classes for the demo")
        model = build_model(run.model, len(classes))
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        differences = export_onnx(model, root / "model.onnx", config.max_batch_size)
        template = Template(Path("configs/triton/config.pbtxt.template").read_text("utf-8"))
        rendered = template.substitute(**asdict(config), num_classes=len(classes))
        metadata = {
            "model_name": config.model_name,
            "model_version": config.model_version,
            "model_uri": storage.uri(config.prefix),
            "experiment_name": run.experiment_name,
            "run_name": run.run_name,
            "data_s3_path": run.data.s3_path,
            "classes": classes,
            "examples": examples,
            "best_epoch": checkpoint["best_epoch"],
            "export_max_abs_diff": differences,
            "serving_config": asdict(config),
        }
        version = destination / config.model_version
        version.mkdir(parents=True, exist_ok=True)

        partial = version / "model.onnx.part"
        shutil.copyfile(root / "model.onnx", partial)
        partial.replace(version / "model.onnx")

        (destination / "config.pbtxt").write_text(rendered, encoding="utf-8")
        for name in ("config.yaml", "metrics.json", "stats.json", "manifest.json"):
            (root / name).replace(config.artifact_dir / name)
        write_json(config.artifact_dir / "metadata.json", metadata)
        return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Export the selected S3 checkpoint for Triton")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    try:
        metadata = export(ServingConfig.load(args.config), S3Storage.from_env())
        print(f"Exported {metadata['model_uri']}; parity: {metadata['export_max_abs_diff']}")
    except (PipelineError, OSError, ValueError, KeyError, RuntimeError) as error:
        raise SystemExit(str(error)) from None


if __name__ == "__main__":
    main()
