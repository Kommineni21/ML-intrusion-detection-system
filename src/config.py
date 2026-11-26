"""Central configuration: paths, feature names, labels and training settings."""
from pathlib import Path

# ----------------------------------------------------------------- paths
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

DATASET_PATH = DATA_DIR / "network_traffic.csv"
TEST_SPLIT_PATH = DATA_DIR / "test_split.csv"

BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"
LABEL_ENCODER_PATH = MODELS_DIR / "label_encoder.joblib"
ISOLATION_FOREST_PATH = MODELS_DIR / "isolation_forest.joblib"
METRICS_PATH = REPORTS_DIR / "metrics.json"

# ------------------------------------------------------------- features
FEATURES = [
    "Destination Port",
    "Flow Duration",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Flow Bytes/s",
    "Flow Packets/s",
    "SYN Flag Count",
]
# Heavy-tailed features that get a log1p transform before scaling.
SKEWED_FEATURES = FEATURES[1:]
LABEL_COLUMN = "Label"

CLASSES = ["BENIGN", "DoS", "DDoS", "PortScan", "BruteForce"]

# ------------------------------------------------------------- training
RANDOM_STATE = 42
RECORDS_PER_CLASS = 1000
TEST_SIZE = 0.20
CV_FOLDS = 5


def ensure_dirs() -> None:
    for d in (DATA_DIR, MODELS_DIR, REPORTS_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)
