"""Stages 3-5 - Model training, evaluation and selection.

Trains Random Forest, Decision Tree and Logistic Regression, compares them
with stratified k-fold cross-validation on the TRAINING split (macro F1),
selects the best one, and reports final metrics on the held-out TEST split.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src import config
from src.preprocessing import build_preprocessor, clean_dataset, load_dataset, split_data
from src.visualize import (plot_confusion_matrix, plot_feature_importance,
                           plot_model_comparison)


def get_models() -> dict[str, Pipeline]:
    rs = config.RANDOM_STATE
    estimators = {
        "Random Forest": RandomForestClassifier(
            n_estimators=200, min_samples_leaf=2, n_jobs=-1, random_state=rs),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=12, min_samples_leaf=3, random_state=rs),
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=rs),
    }
    return {name: Pipeline([("preprocess", build_preprocessor()), ("model", est)])
            for name, est in estimators.items()}


def evaluate(model, X_test, y_test, class_names) -> dict:
    y_pred = model.predict(X_test)
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision_macro": precision_score(y_test, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_test, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_test, y_pred, average="macro", zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "per_class": classification_report(
            y_test, y_pred, target_names=class_names, output_dict=True, zero_division=0),
    }


def train_and_select(verbose: bool = True) -> dict:
    config.ensure_dirs()
    df = clean_dataset(load_dataset(), verbose=verbose)
    X_train, X_test, y_train, y_test, encoder = split_data(df)
    class_names = list(encoder.classes_)

    # Keep the untouched test split so the dashboard can offer real samples.
    test_df = X_test.copy()
    test_df[config.LABEL_COLUMN] = encoder.inverse_transform(y_test)
    test_df.to_csv(config.TEST_SPLIT_PATH, index=False)

    cv = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True,
                         random_state=config.RANDOM_STATE)
    results, fitted = {}, {}
    for name, pipe in get_models().items():
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1_macro", n_jobs=-1)
        pipe.fit(X_train, y_train)
        fitted[name] = pipe
        metrics = evaluate(pipe, X_test, y_test, class_names)
        metrics["cv_f1_mean"] = float(cv_scores.mean())
        metrics["cv_f1_std"] = float(cv_scores.std())
        results[name] = metrics
        if verbose:
            print(f"[train] {name:<20} CV F1 {cv_scores.mean():.4f} ± {cv_scores.std():.4f} | "
                  f"test acc {metrics['accuracy']:.4f}  F1 {metrics['f1_macro']:.4f}")

    # Selection uses cross-validation only, never the test set.
    best_name = max(results, key=lambda n: results[n]["cv_f1_mean"])
    best_model = fitted[best_name]
    joblib.dump(best_model, config.BEST_MODEL_PATH)
    joblib.dump(encoder, config.LABEL_ENCODER_PATH)

    # Figures
    for name, model in fitted.items():
        slug = name.lower().replace(" ", "_")
        plot_confusion_matrix(np.array(results[name]["confusion_matrix"]), class_names,
                              f"Confusion Matrix - {name}",
                              config.FIGURES_DIR / f"confusion_matrix_{slug}.png")
    plot_model_comparison(results, config.FIGURES_DIR / "model_comparison.png")
    importances = None
    if hasattr(best_model.named_steps["model"], "feature_importances_"):
        importances = dict(zip(config.FEATURES,
                               best_model.named_steps["model"].feature_importances_.tolist()))
        plot_feature_importance(importances, config.FIGURES_DIR / "feature_importance.png")

    summary = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "best_model": best_name,
        "selection_metric": f"{config.CV_FOLDS}-fold CV macro F1 on training split",
        "classes": class_names,
        "features": config.FEATURES,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "feature_importance": importances,
        "models": results,
    }
    existing = {}
    if config.METRICS_PATH.exists():
        existing = json.loads(config.METRICS_PATH.read_text())
    if "anomaly_detection" in existing:
        summary["anomaly_detection"] = existing["anomaly_detection"]
    config.METRICS_PATH.write_text(json.dumps(summary, indent=2))

    if verbose:
        print(f"[select] best model: {best_name} -> {config.BEST_MODEL_PATH.relative_to(config.ROOT_DIR)}")
        print(classification_report(y_test, best_model.predict(X_test),
                                    target_names=class_names, digits=4))
    return summary


if __name__ == "__main__":
    train_and_select()
