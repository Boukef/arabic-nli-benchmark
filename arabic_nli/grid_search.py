# ------------------------------------------------------------------------------
# 5. GRID SEARCH RUNNER
# ------------------------------------------------------------------------------
import json
import os
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import ParameterGrid, StratifiedKFold, cross_val_score
from tqdm.auto import tqdm

from .config import N_CV_FOLDS, RANDOM_STATE
from .logger import log


def run_grid_search(
    model_class,
    param_grid: List[Dict[str, Any]],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    model_name: str,
    output_root: str,
) -> Dict[str, Any]:
    model_dir = os.path.join(output_root, model_name)
    os.makedirs(model_dir, exist_ok=True)

    cv = StratifiedKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    param_combinations = list(ParameterGrid(param_grid))

    best_score = -np.inf
    best_params = None
    cv_rows = []

    pbar = tqdm(param_combinations, desc=f"{model_name:<30}", leave=False)
    for params in pbar:
        try:
            init_params = model_class().get_params()
            model = model_class(random_state=RANDOM_STATE) if "random_state" in init_params else model_class()
            model.set_params(**params)

            scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=-1)
            mean_score = float(np.mean(scores))
            std_score = float(np.std(scores))
        except Exception:
            mean_score = np.nan
            std_score = np.nan

        cv_rows.append({
            "params": str(params),
            "mean_cv_accuracy": mean_score,
            "std_cv_accuracy": std_score,
        })

        if not np.isnan(mean_score) and mean_score > best_score:
            best_score = mean_score
            best_params = params

    pd.DataFrame(cv_rows).sort_values("mean_cv_accuracy", ascending=False).to_csv(
        os.path.join(model_dir, "cv_results.csv"), index=False
    )

    if best_params is not None:
        init_params = model_class().get_params()
        best_est = model_class(random_state=RANDOM_STATE) if "random_state" in init_params else model_class()
        best_est.set_params(**best_params)
        best_est.fit(X_train, y_train)
        y_pred = best_est.predict(X_val)

        val_acc = float(accuracy_score(y_val, y_pred))
        val_bal_acc = float(balanced_accuracy_score(y_val, y_pred))
        val_f1 = float(f1_score(y_val, y_pred, average="weighted"))
    else:
        val_acc = val_bal_acc = val_f1 = np.nan
        best_score = np.nan

    with open(os.path.join(model_dir, "best_params.json"), "w") as f:
        json.dump(best_params or {}, f, indent=2, default=str)
    with open(os.path.join(model_dir, "metrics.json"), "w") as f:
        json.dump({
            "best_cv_score": best_score,
            "val_accuracy": val_acc,
            "val_balanced_accuracy": val_bal_acc,
            "val_f1_weighted": val_f1,
        }, f, indent=2)

    log.info(
        "[%-30s] CV=%.4f | Val Acc=%.4f | F1=%.4f | %s",
        model_name,
        best_score if not np.isnan(best_score) else 0.0,
        val_acc if not np.isnan(val_acc) else 0.0,
        val_f1 if not np.isnan(val_f1) else 0.0,
        best_params,
    )

    return {
        "Model": model_name,
        "Best CV Accuracy": best_score,
        "Validation Accuracy": val_acc,
        "Balanced Accuracy": val_bal_acc,
        "F1 Weighted": val_f1,
        "Best Params": str(best_params),
    }
