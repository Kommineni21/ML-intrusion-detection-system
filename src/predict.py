"""Stage 6 - Prediction engine.

Loads the trained classifier + Isolation Forest and turns raw traffic-flow
feature dicts into predictions with confidence scores.

Usage from the command line:
    python -m src.predict --port 80 --duration 1200 --fwd 3 --bwd 0 \
                          --bytes 450000 --packets 2500 --syn 3
"""
from __future__ import annotations

import argparse
import json
from typing import Iterable

import joblib
import numpy as np
import pandas as pd

from src import config

# Accept friendly snake_case keys as well as the exact dataset column names.
ALIASES = {
    "destination_port": "Destination Port",
    "flow_duration": "Flow Duration",
    "total_fwd_packets": "Total Fwd Packets",
    "total_backward_packets": "Total Backward Packets",
    "flow_bytes_s": "Flow Bytes/s",
    "flow_packets_s": "Flow Packets/s",
    "syn_flag_count": "SYN Flag Count",
}


class ValidationError(ValueError):
    pass


class IntrusionDetector:
    def __init__(self):
        missing = [p for p in (config.BEST_MODEL_PATH, config.LABEL_ENCODER_PATH) if not p.exists()]
        if missing:
            raise FileNotFoundError(
                "Trained model not found. Run `python main.py` first. Missing: "
                + ", ".join(str(p.name) for p in missing))
        self.model = joblib.load(config.BEST_MODEL_PATH)
        self.encoder = joblib.load(config.LABEL_ENCODER_PATH)
        self.anomaly = (joblib.load(config.ISOLATION_FOREST_PATH)
                        if config.ISOLATION_FOREST_PATH.exists() else None)
        self.model_name = type(self.model.named_steps["model"]).__name__

    # ---------------------------------------------------------- validation
    @staticmethod
    def normalise_record(record: dict) -> dict:
        if not isinstance(record, dict):
            raise ValidationError("Each record must be a JSON object.")
        clean = {}
        for key, value in record.items():
            col = ALIASES.get(key, key)
            if col in config.FEATURES:
                clean[col] = value
        missing = [f for f in config.FEATURES if f not in clean]
        if missing:
            raise ValidationError(f"Missing feature(s): {', '.join(missing)}")
        for col in config.FEATURES:
            try:
                val = float(clean[col])
            except (TypeError, ValueError):
                raise ValidationError(f"'{col}' must be numeric, got {clean[col]!r}") from None
            if not np.isfinite(val) or val < 0:
                raise ValidationError(f"'{col}' must be a finite, non-negative number")
            clean[col] = val
        if clean["Destination Port"] > 65535:
            raise ValidationError("'Destination Port' must be between 0 and 65535")
        return clean

    # ---------------------------------------------------------- prediction
    def predict(self, records: Iterable[dict]) -> list[dict]:
        rows = [self.normalise_record(r) for r in records]
        if not rows:
            return []
        X = pd.DataFrame(rows, columns=config.FEATURES)
        proba = self.model.predict_proba(X)
        classes = self.encoder.inverse_transform(self.model.classes_)

        anomaly_flags = anomaly_scores = None
        if self.anomaly is not None:
            anomaly_flags = self.anomaly.predict(X) == -1
            # decision_function: negative => anomalous. Flip so higher = more anomalous.
            anomaly_scores = -self.anomaly.decision_function(X)

        results = []
        for i, p in enumerate(proba):
            top = int(np.argmax(p))
            label = str(classes[top])
            res = {
                "prediction": label,
                "is_attack": label != "BENIGN",
                "status": "Normal" if label == "BENIGN" else "Intrusion Detected",
                "confidence": round(float(p[top]), 4),
                "probabilities": {str(c): round(float(v), 4) for c, v in zip(classes, p)},
            }
            if anomaly_flags is not None:
                res["anomaly"] = {"is_anomaly": bool(anomaly_flags[i]),
                                  "score": round(float(anomaly_scores[i]), 4)}
            results.append(res)
        return results

    def predict_one(self, record: dict) -> dict:
        return self.predict([record])[0]


def main() -> None:
    p = argparse.ArgumentParser(description="Classify a single network flow")
    p.add_argument("--port", type=float, required=True)
    p.add_argument("--duration", type=float, required=True, help="flow duration (microseconds)")
    p.add_argument("--fwd", type=float, required=True)
    p.add_argument("--bwd", type=float, required=True)
    p.add_argument("--bytes", type=float, required=True, help="flow bytes per second")
    p.add_argument("--packets", type=float, required=True, help="flow packets per second")
    p.add_argument("--syn", type=float, required=True)
    a = p.parse_args()
    record = dict(zip(config.FEATURES,
                      [a.port, a.duration, a.fwd, a.bwd, a.bytes, a.packets, a.syn]))
    print(json.dumps(IntrusionDetector().predict_one(record), indent=2))


if __name__ == "__main__":
    main()
