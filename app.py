"""Stage 7 - Flask backend + web dashboard.

Routes
  GET  /                      dashboard
  GET  /api/health            service / model status
  GET  /api/model-info        training metrics, model comparison, anomaly results
  GET  /api/samples?label=X   random record(s) from the held-out test split
  POST /api/predict           JSON: one record {..} or {"records": [{..}, ..]}
  POST /api/predict/batch     multipart CSV upload (field name "file")
  GET  /reports/<file>        generated figures
"""
from __future__ import annotations

import io
import json
import os

import pandas as pd
from flask import Flask, jsonify, render_template, request, send_from_directory

from src import config
from src.predict import IntrusionDetector, ValidationError

MAX_BATCH_ROWS = 10_000

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # 5 MB uploads

_detector: IntrusionDetector | None = None


def get_detector() -> IntrusionDetector:
    global _detector
    if _detector is None:
        _detector = IntrusionDetector()
    return _detector


def error(message: str, status: int = 400):
    return jsonify({"error": message}), status


# ------------------------------------------------------------------ pages
@app.get("/")
def index():
    return render_template("index.html", features=config.FEATURES, classes=config.CLASSES)


@app.get("/reports/<path:filename>")
def reports(filename):
    return send_from_directory(config.FIGURES_DIR, filename)


# -------------------------------------------------------------------- api
@app.get("/api/health")
def health():
    try:
        det = get_detector()
        return jsonify({"status": "ok", "model": det.model_name,
                        "anomaly_detector": det.anomaly is not None})
    except FileNotFoundError as exc:
        return jsonify({"status": "model_missing", "detail": str(exc)}), 503


@app.get("/api/model-info")
def model_info():
    if not config.METRICS_PATH.exists():
        return error("No metrics yet - run `python main.py`.", 503)
    data = json.loads(config.METRICS_PATH.read_text())
    figures = sorted(p.name for p in config.FIGURES_DIR.glob("*.png"))
    data["figures"] = [f"/reports/{f}" for f in figures]
    return jsonify(data)


@app.get("/api/samples")
def samples():
    if not config.TEST_SPLIT_PATH.exists():
        return error("No test split yet - run `python main.py`.", 503)
    df = pd.read_csv(config.TEST_SPLIT_PATH)
    label = request.args.get("label")
    if label:
        if label not in config.CLASSES:
            return error(f"Unknown label '{label}'. Use one of {config.CLASSES}.")
        df = df[df[config.LABEL_COLUMN] == label]
    n = min(max(request.args.get("n", 1, type=int), 1), 50)
    rows = df.sample(n=min(n, len(df))).to_dict(orient="records")
    return jsonify({"samples": rows})


@app.post("/api/predict")
def predict():
    payload = request.get_json(silent=True)
    if payload is None:
        return error("Request body must be JSON.")
    records = payload.get("records", [payload]) if isinstance(payload, dict) else payload
    if not isinstance(records, list) or not records:
        return error("Provide a record object or a non-empty 'records' list.")
    if len(records) > MAX_BATCH_ROWS:
        return error(f"At most {MAX_BATCH_ROWS} records per request.")
    try:
        results = get_detector().predict(records)
    except ValidationError as exc:
        return error(str(exc))
    except FileNotFoundError as exc:
        return error(str(exc), 503)
    if isinstance(payload, dict) and "records" not in payload:
        return jsonify(results[0])
    return jsonify({"results": results})


@app.post("/api/predict/batch")
def predict_batch():
    upload = request.files.get("file")
    if upload is None or not upload.filename:
        return error("Upload a CSV file in the 'file' field.")
    try:
        df = pd.read_csv(io.BytesIO(upload.read()))
    except Exception:  # noqa: BLE001 - any parse failure is a client error
        return error("Could not parse the file as CSV.")
    df.columns = [c.strip() for c in df.columns]
    missing = [f for f in config.FEATURES if f not in df.columns]
    if missing:
        return error(f"CSV is missing column(s): {', '.join(missing)}")
    if len(df) > MAX_BATCH_ROWS:
        return error(f"At most {MAX_BATCH_ROWS} rows per upload.")

    try:
        results = get_detector().predict(df[config.FEATURES].to_dict(orient="records"))
    except ValidationError as exc:
        return error(f"Invalid row: {exc}")
    except FileNotFoundError as exc:
        return error(str(exc), 503)

    counts = {c: 0 for c in config.CLASSES}
    for r in results:
        counts[r["prediction"]] += 1
    response = {"total": len(results), "counts": counts,
                "attacks": sum(r["is_attack"] for r in results), "results": results}
    if config.LABEL_COLUMN in df.columns:  # labelled file -> report accuracy too
        truth = df[config.LABEL_COLUMN].astype(str).tolist()
        correct = sum(t == r["prediction"] for t, r in zip(truth, results))
        response["accuracy"] = round(correct / len(results), 4)
        for t, r in zip(truth, results):
            r["actual"] = t
    return jsonify(response)


@app.errorhandler(413)
def too_large(_):
    return error("File too large (max 5 MB).", 413)


if __name__ == "__main__":
    app.run(host=os.environ.get("HOST", "127.0.0.1"),
            port=int(os.environ.get("PORT", 5000)),
            debug=os.environ.get("FLASK_DEBUG") == "1")
