"""Run the full pipeline: dataset -> preprocessing -> training -> evaluation -> anomaly model.

    python main.py              # full pipeline
    python main.py --skip-data  # reuse the existing data/network_traffic.csv
"""
import argparse

from src import config
from src.anomaly_detection import train_isolation_forest
from src.generate_dataset import generate_dataset
from src.train_models import train_and_select


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-data", action="store_true",
                        help="don't regenerate the dataset if it already exists")
    args = parser.parse_args()

    config.ensure_dirs()
    print("=" * 70, "\n Stage 1 - Dataset generation\n" + "=" * 70)
    if args.skip_data and config.DATASET_PATH.exists():
        print(f"[dataset] reusing {config.DATASET_PATH.relative_to(config.ROOT_DIR)}")
    else:
        df = generate_dataset()
        df.to_csv(config.DATASET_PATH, index=False)
        print(f"[dataset] wrote {len(df):,} rows (incl. injected duplicates/missing values)")

    print("=" * 70, "\n Stages 2-5 - Preprocessing, training, evaluation, selection\n" + "=" * 70)
    summary = train_and_select()

    print("=" * 70, "\n Isolation Forest anomaly detection\n" + "=" * 70)
    train_isolation_forest()

    print("=" * 70)
    print(f"Done. Best model: {summary['best_model']}. Figures in reports/figures/.")
    print("Start the dashboard with:  python app.py  ->  http://127.0.0.1:5000")


if __name__ == "__main__":
    main()
