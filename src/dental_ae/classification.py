"""Baseline ML event attribution; all reported values are synthetic-test metrics."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def train_and_evaluate(features: np.ndarray, labels: np.ndarray, seed: int = 42,
                       output_dir: str | Path | None = None
                       ) -> tuple[pd.DataFrame, dict[str, dict], dict[str, object]]:
    x_train, x_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.25, random_state=seed, stratify=labels
    )
    models = {
        "RandomForest": RandomForestClassifier(
            n_estimators=180, max_depth=None, min_samples_leaf=2,
            class_weight="balanced", random_state=seed, n_jobs=1,
        ),
        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=180, min_samples_leaf=2, class_weight="balanced",
            random_state=seed, n_jobs=1,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=160, learning_rate=0.08, max_leaf_nodes=15, random_state=seed,
        ),
        "ScaledLogisticRegression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1500, class_weight="balanced")
        ),
    }
    metrics: dict[str, dict] = {}
    fitted: dict[str, object] = {}
    rows = []
    for name, model in models.items():
        model.fit(x_train, y_train)
        pred = model.predict(x_test)
        metrics[name] = {
            "accuracy": float(accuracy_score(y_test, pred)),
            "macro_precision": float(precision_score(y_test, pred, average="macro", zero_division=0)),
            "macro_recall": float(recall_score(y_test, pred, average="macro", zero_division=0)),
            "macro_f1": float(f1_score(y_test, pred, average="macro", zero_division=0)),
            "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
            "classification_report": classification_report(y_test, pred, output_dict=True, zero_division=0),
        }
        rows.append({"model": name, **{k: metrics[name][k] for k in
                     ("accuracy", "macro_precision", "macro_recall", "macro_f1")}})
        fitted[name] = model
    metrics["_split"] = {
        "train_samples": int(len(y_train)), "test_samples": int(len(y_test)),
        "random_seed": int(seed),
        "split_type": "stratified random split of independently generated synthetic events",
    }
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        joblib.dump(fitted, out / "synthetic_event_models.joblib")
    return pd.DataFrame(rows).sort_values("macro_f1", ascending=False), metrics, fitted
