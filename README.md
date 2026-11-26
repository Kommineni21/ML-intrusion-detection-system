# Machine Learning-Based Network Intrusion Detection System

A cybersecurity project that looks at network traffic-flow features and sorts each flow into one of five categories:
**BENIGN, DoS, DDoS, PortScan, BruteForce**. It does this with supervised machine learning, and it also runs an
**Isolation Forest** anomaly detector. A **Flask** backend serves the predictions to a web dashboard.

> ⚠️ The model is trained on a **synthetic** dataset made for development and testing. It does not represent real captured traffic, and it has **not** been validated on real networks.

---

## Features

- Synthetic dataset generator. It creates 5,000 flows (1,000 per class), with features calculated in a physically consistent way and some overlap between classes. It also adds duplicate rows and missing values on purpose, so the preprocessing step has real work to do.
- Preprocessing pipeline: removes duplicates, imputes missing values, encodes labels, applies log scaling, and does a stratified 80/20 split. The scaler is fitted on the training data only, so no test data leaks into training.
- Three classifiers are trained and compared: **Random Forest, Decision Tree, Logistic Regression**.
- The model is **picked by 5-fold cross-validation** on the training split. The held-out test set is used only to report final scores.
- Evaluation covers accuracy, precision, recall, F1-score and confusion matrices, saved as figures.
- An **Isolation Forest** is trained only on benign traffic, giving a separate anomaly signal.
- A **Flask REST API** handles single and bulk JSON prediction, CSV upload, model metrics and sample records.
- **Web dashboard** with:
  - a detection result showing a confidence score and the probability for each class
  - an anomaly flag
  - CSV batch analysis
  - a detection history
  - a model comparison table and the generated figures
- A pytest suite of 15 tests covering the data, the predictor and the API.

## Results (synthetic test set, 1,000 records)

| Model | 5-fold CV F1 (train) | Test accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|---|
| **Random Forest** (selected) | **0.970 ± 0.008** | **0.963** | **0.964** | **0.963** | **0.963** |
| Logistic Regression | 0.955 ± 0.003 | 0.954 | 0.955 | 0.954 | 0.954 |
| Decision Tree | 0.952 ± 0.013 | 0.952 | 0.952 | 0.952 | 0.952 |

Most of the remaining errors come from **DoS vs DDoS** and **BENIGN vs DoS** being confused. These classes overlap on purpose.

**Isolation Forest (benign vs attack):** precision 0.976, recall 0.460. It catches almost all PortScan flows (99.5%) and most DDoS flows (57%). It misses BruteForce almost completely (3%), because a password-guessing session over SSH looks statistically like a normal SSH session. This is a well-known weakness of anomaly detection on flow statistics alone, and it is why the supervised classifier is the main detector.

Figures are saved in `reports/figures/`, and all metrics are in `reports/metrics.json`.

![Model comparison](reports/figures/model_comparison.png)
![Confusion matrix](reports/figures/confusion_matrix_random_forest.png)

## Project structure

```
ml-intrusion-detection-system/
├── main.py                    # runs the full pipeline (stages 1-5 + Isolation Forest)
├── app.py                     # Flask backend + dashboard (stage 7)
├── requirements.txt
├── src/
│   ├── config.py              # paths, features, classes, settings
│   ├── generate_dataset.py    # Stage 1 - synthetic dataset
│   ├── preprocessing.py       # Stage 2 - cleaning, encoding, scaling, split
│   ├── train_models.py        # Stages 3-5 - training, evaluation, selection
│   ├── anomaly_detection.py   # Isolation Forest
│   ├── predict.py             # Stage 6 - prediction engine (+ CLI)
│   └── visualize.py           # confusion matrices, comparison & importance plots
├── templates/index.html       # dashboard page
├── static/css/style.css
├── static/js/app.js
├── data/                      # generated dataset + held-out test split
├── models/                    # trained models (git-ignored, made by main.py)
├── reports/                   # metrics.json + figures/
└── tests/test_ids.py
```

## Getting started

```bash
# 1. Create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Generate the data, train and evaluate all models (~10 s)
python main.py

# 4. Start the dashboard
python app.py
# open http://127.0.0.1:5000
```

You can also run the stages one at a time:

```bash
python -m src.generate_dataset
python -m src.train_models
python -m src.anomaly_detection
```

Classify a single flow from the command line:

```bash
python -m src.predict --port 80 --duration 1200 --fwd 3 --bwd 0 --bytes 450000 --packets 2500 --syn 3
```

Run the tests:

```bash
pytest -q
```

## Dataset features

| Feature | Description |
|---|---|
| Destination Port | Destination port of the flow |
| Flow Duration | Duration of the flow (microseconds) |
| Total Fwd Packets | Packets sent in the forward direction |
| Total Backward Packets | Packets sent in the backward direction |
| Flow Bytes/s | Bytes transferred per second |
| Flow Packets/s | Packets transferred per second |
| SYN Flag Count | Number of SYN flags in the flow |
| Label | BENIGN / DoS / DDoS / PortScan / BruteForce |

## REST API

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/health` | Service and model status |
| GET | `/api/model-info` | Training metrics, model comparison, anomaly results, figure URLs |
| GET | `/api/samples?label=DoS&n=5` | Random records from the held-out test split |
| POST | `/api/predict` | Classify one record, or `{"records": [...]}` for several |
| POST | `/api/predict/batch` | Upload a CSV (`file` field); an optional `Label` column adds an accuracy score |

Example:

```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"Destination Port": 22, "Flow Duration": 3500000, "Total Fwd Packets": 18,
       "Total Backward Packets": 17, "Flow Bytes/s": 1100, "Flow Packets/s": 10,
       "SYN Flag Count": 1}'
```

```json
{
  "prediction": "BruteForce",
  "is_attack": true,
  "status": "Intrusion Detected",
  "confidence": 1.0,
  "probabilities": {"BENIGN": 0.0, "BruteForce": 1.0, "DDoS": 0.0, "DoS": 0.0, "PortScan": 0.0},
  "anomaly": {"is_anomaly": false, "score": -0.1353}
}
```

The API also accepts snake_case keys such as `destination_port` and `flow_bytes_s`.

## Technologies

Python · Pandas · NumPy · Scikit-learn (Random Forest, Decision Tree, Logistic Regression, Isolation Forest) ·
Matplotlib · Seaborn · Joblib · Flask · HTML / CSS / JavaScript

## Limitations

- The dataset is synthetic, and the system has not been validated on real-world traffic.
- It supports only five traffic categories.
- It does not capture live packets yet.
- It detects and classifies traffic but does not block or prevent attacks.
- A high confidence score does not guarantee a correct prediction.

## Future scope

1. Capture live traffic with Wireshark, TShark or Scapy, and extract features automatically.
2. Train and validate on CIC-IDS2017 or CSE-CIC-IDS2018. The feature names already match the CICFlowMeter columns.
3. Real-time monitoring, live dashboard statistics and stored detection history.
4. Add more attack categories and automated alerts.
5. Integrate with firewalls for controlled defensive responses.
6. Explore deep-learning models.
