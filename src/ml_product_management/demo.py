import io
import math
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import gradio as gr
import httpx
from PIL import Image

from ml_product_management.config import PipelineError
from ml_product_management.serving.client import validate_prediction
from ml_product_management.serving.config import DEFAULT_CONFIG, ServingConfig, read_json
from ml_product_management.training.config import safe_relative


def predict_image(
    image: Image.Image | None,
    config: ServingConfig,
    classes: list[str],
    url: str,
    timeout: float,
) -> tuple[dict[str, float], str]:
    if image is None:
        raise gr.Error("Загрузите картинку PNG или JPEG.")
    stream = io.BytesIO()
    try:
        image.save(stream, format="PNG")
    except (OSError, ValueError) as error:
        raise gr.Error("Не удалось прочитать картинку. Выберите PNG или JPEG.") from error
    try:
        with httpx.Client(timeout=timeout, trust_env=False) as client:
            response = client.post(
                url.rstrip("/") + "/predict",
                files={"file": ("image.png", stream.getvalue(), "image/png")},
            )
            response.raise_for_status()
    except httpx.TimeoutException as error:
        raise gr.Error("Сервис не ответил вовремя. Попробуйте ещё раз.") from error
    except httpx.HTTPStatusError as error:
        message = (
            "Сервис отклонил картинку. Выберите другой PNG или JPEG."
            if 400 <= error.response.status_code < 500
            else "Сервис предсказаний временно недоступен. Попробуйте позже."
        )
        raise gr.Error(message) from error
    except httpx.RequestError as error:
        raise gr.Error(
            "Не удалось связаться с сервисом предсказаний. Попробуйте позже."
        ) from error
    try:
        result = response.json()
        if not isinstance(result, dict):
            raise ValueError("Expected an object")
        probabilities = validate_prediction(result, config, classes)
    except (PipelineError, ValueError, KeyError, TypeError, OverflowError) as error:
        raise gr.Error(
            "Сервис вернул некорректный ответ. Проверьте конфигурацию модели."
        ) from error
    scores = dict(
        sorted(zip(classes, map(float, probabilities), strict=True), key=lambda item: -item[1])
    )
    return scores, f"{result['model_name']}, версия {result['model_version']}"


def create_demo(config: ServingConfig, url: str, timeout: float) -> gr.Blocks:
    metadata = read_json(config.artifact_dir / "metadata.json")
    classes: list[str] = metadata["classes"]
    if (
        metadata["model_name"] != config.model_name
        or metadata["model_version"] != config.model_version
        or metadata["model_uri"].split("/", 3)[-1].rstrip("/") != config.model_s3_path.rstrip("/")
    ):
        raise PipelineError("Метаданные не соответствуют модели. Выполните make export.")
    examples = metadata.get("examples", [])
    if len(examples) != 5 or len({example["label"] for example in examples}) != 5:
        raise PipelineError("Нет пяти примеров разных классов. Выполните make export.")
    paths = [config.artifact_dir / safe_relative(example["file_name"]) for example in examples]
    if not all(path.is_file() for path in paths):
        raise PipelineError("Не найдены картинки примеров. Выполните make export.")

    def predict(
        image: dict[str, Any] | Image.Image | None,
    ) -> Iterator[tuple[dict[str, float] | None, str]]:
        yield None, ""
        if image is None:
            raise gr.Error("Загрузите картинку PNG или JPEG.")

        if isinstance(image, Image.Image):
            picture = image
        else:
            try:
                with Image.open(image["path"]) as uploaded:
                    picture = uploaded.convert("RGB")
            except (OSError, ValueError, KeyError, TypeError) as error:
                raise gr.Error("Не удалось прочитать картинку. Выберите PNG или JPEG.") from error
        yield predict_image(picture, config, classes, url, timeout)

    demo = gr.Blocks(title="Классификация картинок CIFAR-10")
    with demo:
        gr.Markdown(
            "# Классификация картинок\n"
            "Модель CNN обучена на изображениях CIFAR-10 размером 32×32. "
            "Она всегда выбирает один из известных классов, даже если на фото другой объект.\n\n"
            "Классы: " + ", ".join(classes) + "."
        )
        with gr.Row():
            image = gr.Image(type="pil", sources=["upload"], format="png", label="PNG или JPEG")
            with gr.Column():
                scores = gr.Label(num_top_classes=5, label="Топ-5 классов")
                model = gr.Textbox(label="Модель", interactive=False)
        button = gr.Button("Предсказать", variant="primary")
        button.click(
            predict, inputs=image, outputs=[scores, model], api_name="predict", preprocess=False
        )
        image.input(lambda: (None, ""), outputs=[scores, model], queue=False)
        gr.Examples(
            examples=[[str(path)] for path in paths],
            example_labels=[classes[example["label"]] for example in examples],
            inputs=image,
            outputs=[scores, model],
            fn=predict,
            cache_examples=False,
            run_on_click=True,
            label="Примеры из test — нажмите на картинку",
        )
    return demo


def main() -> None:
    try:
        config = ServingConfig.load(
            Path(os.environ.get("MLPM_SERVING_CONFIG", str(DEFAULT_CONFIG)))
        )
        url = os.environ.get("MLPM_WRAPPER_URL", config.service_url)
        timeout = float(os.environ.get("MLPM_DEMO_TIMEOUT", "10"))
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("MLPM_DEMO_TIMEOUT должен быть положительным числом")
        demo = create_demo(config, url, timeout)
        demo.launch(
            server_name="0.0.0.0",
            server_port=7860,
            share=False,
            ssr_mode=False,
            show_error=False,
            allowed_paths=[str((config.artifact_dir / "examples").resolve())],
        )
    except (PipelineError, OSError, ValueError, KeyError, TypeError) as error:
        raise SystemExit(f"Не удалось запустить демо: {error}") from error


if __name__ == "__main__":
    main()
