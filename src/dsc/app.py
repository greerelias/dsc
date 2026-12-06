"""Flask web app for classifying spider images."""

from __future__ import annotations

import os
import random
from pathlib import Path

from flask import Flask, abort, jsonify, render_template, request, send_from_directory, url_for
from PIL import Image, UnidentifiedImageError

from .model import SpiderClass, SpiderClassifier, load_labels

PROJECT_ROOT = Path(__file__).resolve().parents[2]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}


def _path_setting(env_var: str, default: str) -> Path:
    path = Path(os.environ.get(env_var, default))
    return path if path.is_absolute() else PROJECT_ROOT / path


def create_app() -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB upload limit

    labels_path = _path_setting("DSC_LABELS", "class_labels.csv")
    model_path = _path_setting("DSC_MODEL_PATH", "models/SpiderModel_mobilenetv2_stage4.pth")
    demo_dir = _path_setting("DSC_DEMO_DIR", "data/demo")

    classes = load_labels(labels_path)
    classes_by_key = {c.key.lower(): c for c in classes}

    classifier: SpiderClassifier | None = None
    model_error: str | None = None
    if model_path.exists():
        try:
            classifier = SpiderClassifier(
                model_path,
                classes,
                device=os.environ.get("DSC_DEVICE", "cpu"),
                ten_crop=True if os.environ.get("DSC_TEN_CROP", "true").lower() in {"1", "true", "yes"} else False,
                image_size=int(os.environ["DSC_IMAGE_SIZE"]) if os.environ.get("DSC_IMAGE_SIZE") else None,
            )
        except Exception as exc:  # surface load problems in the UI instead of crashing
            model_error = f"Failed to load model: {exc}"
            app.logger.exception("Failed to load model from %s", model_path)
    else:
        model_error = f"No model file found at {model_path}. Set DSC_MODEL_PATH or place one there."

    def demo_images() -> list[Path]:
        if not demo_dir.is_dir():
            return []
        return [p for p in demo_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]

    def classify(image: Image.Image) -> dict:
        assert classifier is not None
        ranked = classifier.predict(image)
        top, confidence = ranked[0]
        return {
            "prediction": _class_json(top) | {"confidence": confidence},
            "probabilities": [_class_json(c) | {"confidence": p} for c, p in ranked],
        }

    def model_unavailable():
        return jsonify(error=model_error or "Model not loaded."), 503

    @app.get("/")
    def index():
        return render_template(
            "index.html",
            classes=classes,
            model_error=model_error,
            demo_available=bool(demo_images()),
        )

    @app.post("/api/classify")
    def api_classify():
        if classifier is None:
            return model_unavailable()
        file = request.files.get("image")
        if file is None or file.filename == "":
            return jsonify(error="No image was uploaded."), 400
        try:
            image = Image.open(file.stream)
            image.load()
        except (UnidentifiedImageError, OSError):
            return jsonify(error="That file could not be read as an image."), 400
        return jsonify(classify(image))

    @app.get("/api/demo")
    def api_demo():
        if classifier is None:
            return model_unavailable()
        images = demo_images()
        if not images:
            return jsonify(error=f"No demo images found in {demo_dir}."), 404
        path = random.choice(images)
        with Image.open(path) as image:
            result = classify(image)
        rel = path.relative_to(demo_dir)
        result["image_url"] = url_for("demo_image", filename=rel.as_posix())
        # If demo images are stored in folders named after a class
        # (e.g. data/demo/widow/img1.jpg), report the true label too.
        actual = classes_by_key.get(rel.parts[0].lower()) if len(rel.parts) > 1 else None
        result["actual"] = _class_json(actual) if actual else None
        return jsonify(result)

    @app.get("/demo-images/<path:filename>")
    def demo_image(filename: str):
        if not demo_dir.is_dir():
            abort(404)
        return send_from_directory(demo_dir, filename)

    @app.errorhandler(413)
    def too_large(_):
        return jsonify(error="Image is too large (max 16 MB)."), 413

    return app


def _class_json(c: SpiderClass) -> dict:
    return {"class_id": c.class_id, "key": c.key, "name": c.name, "dangerous": c.dangerous}
