from typing import Any

import httpx
import numpy as np
import numpy.typing as npt

from ml_product_management.config import PipelineError
from ml_product_management.serving.config import ServingConfig


def validate_prediction(
    value: dict[str, Any], config: ServingConfig, classes: list[str]
) -> npt.NDArray[np.float64]:
    probabilities = np.asarray(value["probabilities"], dtype=np.float64)
    if (
        probabilities.shape != (len(classes),)
        or not np.isfinite(probabilities).all()
        or (probabilities < 0).any()
        or (probabilities > 1).any()
        or not np.isclose(probabilities.sum(), 1, atol=1e-6, rtol=0)
    ):
        raise PipelineError("Service returned invalid probabilities")
    label = int(probabilities.argmax())
    if (
        value["class_id"] != label
        or value["class_name"] != classes[label]
        or value["model_name"] != config.model_name
        or value["model_version"] != config.model_version
    ):
        raise PipelineError("Service returned inconsistent model/class metadata")
    return probabilities


async def check_health(client: httpx.AsyncClient, config: ServingConfig) -> None:
    response = await client.get("/health")
    response.raise_for_status()
    health = response.json()
    if (
        health["model_name"] != config.model_name
        or health["model_version"] != config.model_version
        or health["run_name"] != config.prefix.rstrip("/").rsplit("/", 1)[-1]
    ):
        raise PipelineError("The service is serving a different model run")
