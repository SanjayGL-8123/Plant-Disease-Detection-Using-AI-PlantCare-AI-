"""Flask web application for plant leaf disease classification."""

import json
import os
import sqlite3
from datetime import datetime
from pathlib import Path

import numpy as np
import tensorflow as tf
from flask import Flask, flash, redirect, render_template, request, url_for
from PIL import Image, UnidentifiedImageError
from werkzeug.utils import secure_filename

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "plant_disease_model.keras"
CLASSES_PATH = BASE_DIR / "class_names.json"
DB_PATH = BASE_DIR / "predictions.db"
UPLOADS_DIR = BASE_DIR / "static" / "uploads"
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
IMG_SIZE = (224, 224)

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "replace-this-secret")
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024

_model = None
_class_names = None


def get_db() -> sqlite3.Connection:
    """Open a SQLite connection with row-dict access."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Ensure the predictions table exists."""
    with get_db() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                prediction TEXT NOT NULL,
                confidence REAL NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )


def is_model_ready() -> bool:
    """Return True when both the trained model and class labels exist."""
    return MODEL_PATH.exists() and CLASSES_PATH.exists()


def get_model() -> tuple[tf.keras.Model, list[str]]:
    """Lazy-load and cache the Keras model and class label list."""
    global _model, _class_names
    if _model is None:
        if not is_model_ready():
            raise FileNotFoundError(
                "Trained model not found. Run: python train_model.py"
            )
        _model = tf.keras.models.load_model(MODEL_PATH)
        _class_names = json.loads(CLASSES_PATH.read_text(encoding="utf-8"))
    return _model, _class_names


@app.template_filter("nice_name")
def nice_name(label: str) -> str:
    """Format dataset class labels for display."""
    return label.replace("___", " - ").replace("_", " ").replace("-", " ").strip()


def advice_for(label: str) -> str:
    """Return general plant-care guidance based on the predicted class."""
    lower = label.lower()
    if "healthy" in lower:
        return (
            "The model classified this leaf as healthy. Continue regular watering, "
            "balanced nutrition, and routine monitoring."
        )
    if "blight" in lower:
        return (
            "Remove heavily affected leaves, avoid overhead watering, improve airflow, "
            "and ask an agricultural expert about crop-specific management."
        )
    if any(term in lower for term in ("rust", "mildew", "spot", "scab")):
        return (
            "Remove infected plant debris, improve airflow, avoid wetting foliage "
            "during irrigation, and seek local agricultural guidance."
        )
    return (
        "Monitor the plant, remove infected debris safely, maintain field hygiene, "
        "and confirm the diagnosis with an agricultural expert."
    )


@app.context_processor
def inject_model_status() -> dict[str, bool]:
    """Expose model availability to all templates."""
    return {"model_ready": is_model_ready()}


@app.route("/")
def dashboard():
    """Render overview statistics, upload form, and recent predictions."""
    with get_db() as conn:
        total = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        healthy = conn.execute(
            "SELECT COUNT(*) FROM predictions WHERE lower(prediction) LIKE '%healthy%'"
        ).fetchone()[0]
        recent = conn.execute(
            "SELECT * FROM predictions ORDER BY id DESC LIMIT 6"
        ).fetchall()
        common = conn.execute(
            """
            SELECT prediction, COUNT(*) AS count
            FROM predictions
            WHERE lower(prediction) NOT LIKE '%healthy%'
            GROUP BY prediction
            ORDER BY count DESC
            LIMIT 5
            """
        ).fetchall()

    return render_template(
        "index.html",
        total=total,
        healthy=healthy,
        diseased=total - healthy,
        recent=recent,
        common=common,
    )


@app.route("/predict", methods=["POST"])
def predict():
    """Validate uploaded leaf image, run CNN inference, and store the result."""
    upload = request.files.get("leaf_image")
    if not upload or not upload.filename:
        flash("Choose a plant leaf image first.", "error")
        return redirect(url_for("dashboard"))

    suffix = Path(upload.filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        flash("Upload JPG, JPEG, PNG or WEBP only.", "error")
        return redirect(url_for("dashboard"))

    safe_stem = Path(secure_filename(upload.filename)).stem or "leaf"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    filename = f"{timestamp}_{safe_stem}.jpg"
    save_path = UPLOADS_DIR / filename

    try:
        net, labels = get_model()
        image = Image.open(upload.stream).convert("RGB")
        image.save(save_path, format="JPEG", quality=92)

        resized = image.resize(IMG_SIZE)
        batch = np.expand_dims(np.asarray(resized, dtype=np.float32), axis=0)
        scores = net.predict(batch, verbose=0)[0]

        idx = int(np.argmax(scores))
        label = labels[idx]
        confidence = float(scores[idx]) * 100

        with get_db() as conn:
            cursor = conn.execute(
                """
                INSERT INTO predictions (filename, prediction, confidence, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (
                    filename,
                    label,
                    confidence,
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                ),
            )
            record_id = cursor.lastrowid

        return render_template(
            "result.html",
            image_url=url_for("static", filename=f"uploads/{filename}"),
            prediction=nice_name(label),
            confidence=round(confidence, 2),
            advice=advice_for(label),
            record_id=record_id,
        )
    except (UnidentifiedImageError, OSError):
        save_path.unlink(missing_ok=True)
        flash("That file is not a valid image. Try another image.", "error")
        return redirect(url_for("dashboard"))
    except Exception as exc:
        save_path.unlink(missing_ok=True)
        app.logger.exception("Prediction error")
        flash(str(exc), "error")
        return redirect(url_for("dashboard"))


@app.route("/history")
def history():
    """Display all saved predictions ordered from newest to oldest."""
    with get_db() as conn:
        records = conn.execute(
            "SELECT * FROM predictions ORDER BY id DESC"
        ).fetchall()
    return render_template("history.html", records=records)


@app.route("/clear-history", methods=["POST"])
def clear_history():
    """Delete all saved prediction records and uploaded images."""
    with get_db() as conn:
        conn.execute("DELETE FROM predictions")

    for file_path in UPLOADS_DIR.iterdir():
        if file_path.is_file() and file_path.name != ".gitkeep":
            file_path.unlink(missing_ok=True)

    flash("Prediction history cleared.", "success")
    return redirect(url_for("history"))


init_db()

if __name__ == "__main__":
    debug_mode = os.environ.get("FLASK_DEBUG", "1") == "1"
    app.run(debug=debug_mode, host="127.0.0.1", port=5000)
