"""Isolation Forest anomaly detector.

Trained on BENIGN training records only. At inference time it flags any flow
that does not look like normal traffic - independent of the 5-class model,
so it can in principle catch attack types the classifier has never seen.
"""
from __future__ import annotations

import json

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.pipeline import Pipeline

from src import config
from src.preprocessing import build_preprocessor, clean_dataset, load_dataset, split_data


def train_isolation_forest(verbose: bool = True) -> dict:
    config.ensure_dirs()
    df = clean_dataset(load_dataset(), verbose=False)
    X_train, X_test, y_train, y_test, encoder = split_data(df)
    benign_id = int(encoder.transform(["BENIGN"])[0])

    X_benign = X_train[y_train == benign_id]
    detector = Pipeline([
        ("preprocess", build_preprocessor()),
        ("model", IsolationForest(n_estimators=300, contamination=0.05,
                                  random_state=config.RANDOM_STATE)),
    ])
    detector.fit(X_benign)
    joblib.dump(detector, config.ISOLATION_FOREST_PATH)

    # Binary evaluation: 1 = attack/anomaly, 0 = benign
    y_true = (y_test != benign_id).astype(int)
    y_pred = (detector.predict(X_test) == -1).astype(int)
    result = {
        "trained_on": f"{len(X_benign)} benign training records",
        "contamination": 0.05,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "detection_rate_by_class": {
            cls: float(np.mean(y_pred[y_test == encoder.transform([cls])[0]]))
            for cls in encoder.classes_
        },
    }

    summary = json.loads(config.METRICS_PATH.read_text()) if config.METRICS_PATH.exists() else {}
    summary["anomaly_detection"] = result
    config.METRICS_PATH.write_text(json.dumps(summary, indent=2))

    if verbose:
        print(f"[anomaly] Isolation Forest (benign vs attack) acc {result['accuracy']:.4f} "
              f"precision {result['precision']:.4f} recall {result['recall']:.4f}")
        for cls, rate in result["detection_rate_by_class"].items():
            print(f"          flagged as anomalous: {cls:<11} {rate:6.1%}")
    return result


if __name__ == "__main__":
    train_isolation_forest()
