"""Tests for the dataset, preprocessing, prediction engine and Flask API.

Run with:  pytest -q
The first run trains the models automatically if they are missing.
"""
import io

import pandas as pd
import pytest

from src import config
from src.generate_dataset import generate_dataset
from src.preprocessing import clean_dataset, split_data


@pytest.fixture(scope="session", autouse=True)
def trained_models():
    if not (config.BEST_MODEL_PATH.exists() and config.ISOLATION_FOREST_PATH.exists()
            and config.TEST_SPLIT_PATH.exists()):
        from src.anomaly_detection import train_isolation_forest
        from src.train_models import train_and_select
        config.ensure_dirs()
        if not config.DATASET_PATH.exists():
            generate_dataset().to_csv(config.DATASET_PATH, index=False)
        train_and_select(verbose=False)
        train_isolation_forest(verbose=False)


@pytest.fixture(scope="session")
def client():
    from app import app
    app.config["TESTING"] = True
    return app.test_client()


@pytest.fixture(scope="session")
def test_split():
    return pd.read_csv(config.TEST_SPLIT_PATH)


def record(df, label):
    return df[df[config.LABEL_COLUMN] == label].iloc[0][config.FEATURES].to_dict()


# ------------------------------------------------------------- data
def test_dataset_is_balanced_and_complete():
    df = generate_dataset(records_per_class=200, n_duplicates=5, n_missing=4)
    assert set(df.columns) == set(config.FEATURES + [config.LABEL_COLUMN])
    clean = clean_dataset(df, verbose=False)
    assert clean[config.FEATURES].isna().sum().sum() == 0
    assert not clean.duplicated().any()
    assert clean[config.LABEL_COLUMN].value_counts().to_dict() == {c: 200 for c in config.CLASSES}


def test_split_is_stratified_80_20():
    clean = clean_dataset(generate_dataset(records_per_class=100), verbose=False)
    X_train, X_test, y_train, y_test, _ = split_data(clean)
    assert len(X_test) == 100 and len(X_train) == 400
    assert pd.Series(y_test).value_counts().nunique() == 1  # equal per class


# ------------------------------------------------------------- predictor
def test_predictor_returns_valid_output(test_split):
    from src.predict import IntrusionDetector
    det = IntrusionDetector()
    res = det.predict_one(record(test_split, "PortScan"))
    assert res["prediction"] in config.CLASSES
    assert 0 <= res["confidence"] <= 1
    assert abs(sum(res["probabilities"].values()) - 1) < 1e-3
    assert "anomaly" in res


def test_predictor_accuracy_on_test_split(test_split):
    from src.predict import IntrusionDetector
    det = IntrusionDetector()
    preds = [r["prediction"] for r in det.predict(test_split[config.FEATURES].to_dict("records"))]
    acc = (pd.Series(preds) == test_split[config.LABEL_COLUMN]).mean()
    assert acc > 0.90


def test_predictor_accepts_snake_case_keys():
    from src.predict import IntrusionDetector
    res = IntrusionDetector().predict_one({
        "destination_port": 22, "flow_duration": 3_000_000, "total_fwd_packets": 20,
        "total_backward_packets": 20, "flow_bytes_s": 1500, "flow_packets_s": 13,
        "syn_flag_count": 1})
    assert res["prediction"] in config.CLASSES


# ------------------------------------------------------------- api
def test_health(client):
    assert client.get("/api/health").get_json()["status"] == "ok"


def test_dashboard_renders(client):
    r = client.get("/")
    assert r.status_code == 200 and b"Network Intrusion Detection" in r.data


def test_predict_single(client, test_split):
    r = client.post("/api/predict", json=record(test_split, "DDoS"))
    assert r.status_code == 200
    assert r.get_json()["prediction"] in config.CLASSES


def test_predict_many(client, test_split):
    recs = [record(test_split, c) for c in config.CLASSES]
    r = client.post("/api/predict", json={"records": recs})
    assert len(r.get_json()["results"]) == 5


@pytest.mark.parametrize("payload,msg", [
    ({"Destination Port": 80}, "Missing feature"),
    ({f: "abc" for f in config.FEATURES}, "must be numeric"),
    ({f: -1 for f in config.FEATURES}, "non-negative"),
])
def test_predict_validation(client, payload, msg):
    r = client.post("/api/predict", json=payload)
    assert r.status_code == 400 and msg in r.get_json()["error"]


def test_batch_csv(client, test_split):
    buf = io.BytesIO(test_split.head(40).to_csv(index=False).encode())
    r = client.post("/api/predict/batch", data={"file": (buf, "t.csv")},
                    content_type="multipart/form-data")
    body = r.get_json()
    assert r.status_code == 200 and body["total"] == 40
    assert sum(body["counts"].values()) == 40 and "accuracy" in body


def test_batch_missing_columns(client):
    buf = io.BytesIO(b"a,b\n1,2\n")
    r = client.post("/api/predict/batch", data={"file": (buf, "t.csv")},
                    content_type="multipart/form-data")
    assert r.status_code == 400


def test_model_info_and_samples(client):
    info = client.get("/api/model-info").get_json()
    assert info["best_model"] in info["models"] and info["figures"]
    s = client.get("/api/samples?label=DoS&n=3").get_json()["samples"]
    assert len(s) == 3 and all(x["Label"] == "DoS" for x in s)
