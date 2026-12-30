"""Synthetic 3D source-coordinate regression baselines."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor


def train_localisation_regressors(features: np.ndarray, metadata,
                                  output_dir: str | Path | None = None,
                                  seed: int = 42) -> tuple[dict, dict[str, object], dict]:
    """Fit coordinate regressors on synthetic internal-crack events only."""
    crack_mask = metadata.event_class.to_numpy() == "internal_crack"
    x = np.asarray(features[crack_mask], dtype=float)
    tool_context = metadata.loc[crack_mask, [
        "toolpath_x_mm", "toolpath_y_mm", "toolpath_z_mm", "stock_removed_progress_mm"
    ]].to_numpy(dtype=float)
    x = np.column_stack([x, tool_context])
    y = metadata.loc[crack_mask, ["source_x_mm", "source_y_mm", "source_z_mm"]].to_numpy(float)
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25, random_state=seed)
    models = {
        "ExtraTreesRegressor": ExtraTreesRegressor(n_estimators=180, min_samples_leaf=2,
            max_features=0.9, random_state=seed, n_jobs=1),
        "RandomForestRegressor": RandomForestRegressor(n_estimators=180, min_samples_leaf=2,
            max_features=0.9, random_state=seed, n_jobs=1),
        "HistGradientBoostingRegressor": MultiOutputRegressor(
            HistGradientBoostingRegressor(max_iter=180, learning_rate=0.06,
                max_leaf_nodes=15, random_state=seed)
        ),
    }
    metrics, fitted, predictions = {}, {}, {}
    for name, model in models.items():
        model.fit(x_train, y_train)
        pred = model.predict(x_test)
        euclidean = np.linalg.norm(pred - y_test, axis=1)
        metrics[name] = {
            "mean_absolute_error_coordinate_mm": float(mean_absolute_error(y_test, pred)),
            "rmse_coordinate_mm": float(np.sqrt(mean_squared_error(y_test, pred))),
            "mean_euclidean_error_mm": float(np.mean(euclidean)),
            "median_euclidean_error_mm": float(np.median(euclidean)),
            "r2_uniform_average": float(r2_score(y_test, pred, multioutput="uniform_average")),
            "test_samples": int(len(y_test)),
        }
        fitted[name] = model
        predictions[name] = {"actual": y_test.tolist(), "predicted": pred.tolist(),
                             "euclidean_error_mm": euclidean.tolist()}
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        joblib.dump(fitted, out / "synthetic_localisation_models.joblib")
    return metrics, fitted, predictions
