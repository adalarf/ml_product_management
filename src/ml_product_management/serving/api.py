import asyncio
import os
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Protocol

import numpy as np
import tritonclient.http as triton_http
import tritonclient.http.aio as triton_aio
from fastapi import FastAPI, HTTPException, UploadFile
from pydantic import BaseModel

from ml_product_management.config import PipelineError
from ml_product_management.serving.config import DEFAULT_CONFIG, ServingConfig, read_json
from ml_product_management.serving.preprocessing import FloatArray, preprocess, read_stats


class Prediction(BaseModel):
    class_id: int
    class_name: str
    probabilities: list[float]
    model_name: str
    model_version: str


class Backend(Protocol):
    async def ready(self) -> bool: ...

    async def infer(self, tensor: FloatArray) -> FloatArray: ...

    async def close(self) -> None: ...


class TritonBackend:
    def __init__(self, config: ServingConfig) -> None:
        self.config = config
        self.client = triton_aio.InferenceServerClient(
            url=os.environ.get("MLPM_TRITON_URL", config.triton_url),
            conn_limit=32,
            conn_timeout=config.timeout,
        )

    async def ready(self) -> bool:
        async with asyncio.timeout(min(5, self.config.timeout)):
            return bool(
                await self.client.is_server_ready()
                and await self.client.is_model_ready(
                    self.config.model_name, self.config.model_version
                )
            )

    async def infer(self, tensor: FloatArray) -> FloatArray:
        inputs = triton_http.InferInput("input", list(tensor.shape), "FP32")
        inputs.set_data_from_numpy(tensor)
        async with asyncio.timeout(self.config.timeout):
            result = await self.client.infer(
                self.config.model_name,
                [inputs],
                model_version=self.config.model_version,
                outputs=[triton_http.InferRequestedOutput("logits")],
            )
        return np.asarray(result.as_numpy("logits"), dtype=np.float32)

    async def close(self) -> None:
        await self.client.close()


def create_app(
    config_path: Path | None = None,
    backend_factory: Callable[[ServingConfig], Backend] = TritonBackend,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        config = ServingConfig.load(
            config_path or Path(os.environ.get("MLPM_SERVING_CONFIG", str(DEFAULT_CONFIG)))
        )
        metadata = read_json(config.artifact_dir / "metadata.json")
        if (
            metadata["model_name"] != config.model_name
            or metadata["model_version"] != config.model_version
            or metadata["model_uri"].split("/", 3)[-1].rstrip("/")
            != config.model_s3_path.rstrip("/")
        ):
            raise PipelineError("Serving configuration does not match the exported model")
        stats_path = Path(
            os.environ.get("MLPM_STATS_PATH", str(config.artifact_dir / "stats.json"))
        )
        app.state.stats = read_stats(stats_path)
        app.state.metadata = metadata
        app.state.config = config
        app.state.backend = backend_factory(config)
        try:
            yield
        finally:
            await app.state.backend.close()

    app = FastAPI(title="CIFAR classification", lifespan=lifespan)

    @app.get("/health")
    async def health() -> dict[str, str]:
        try:
            if not await app.state.backend.ready():
                raise RuntimeError("Model is not ready")
        except Exception as error:
            raise HTTPException(503, "Triton model is unavailable") from error
        return {
            "status": "ready",
            "model_name": app.state.config.model_name,
            "model_version": app.state.config.model_version,
            "run_name": app.state.metadata["run_name"],
        }

    @app.post("/predict", response_model=Prediction)
    async def predict(file: UploadFile) -> Prediction:
        try:
            payload = await file.read(10 * 1024 * 1024 + 1)
        finally:
            await file.close()
        if len(payload) > 10 * 1024 * 1024:
            raise HTTPException(413, "Image exceeds 10 MiB")
        try:
            tensor = preprocess(payload, app.state.stats)
        except ValueError as error:
            raise HTTPException(400, str(error)) from error
        classes = app.state.metadata["classes"]
        try:
            logits = await app.state.backend.infer(tensor)
            if logits.shape != (1, len(classes)) or not np.isfinite(logits).all():
                raise ValueError("Invalid logits from Triton")
        except Exception as error:
            raise HTTPException(503, "Triton inference failed") from error
        values = logits[0].astype(np.float64)
        probabilities = np.exp(values - values.max())
        probabilities /= probabilities.sum()
        class_id = int(probabilities.argmax())
        return Prediction(
            class_id=class_id,
            class_name=classes[class_id],
            probabilities=probabilities.tolist(),
            model_name=app.state.config.model_name,
            model_version=app.state.config.model_version,
        )

    return app
