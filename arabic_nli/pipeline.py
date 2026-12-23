# ------------------------------------------------------------------------------
# 7. MAIN EXECUTION
# ------------------------------------------------------------------------------
import os
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.utils import all_estimators
from tqdm.auto import tqdm

from .config import (
    DATA_PATH,
    EXCLUDED_CLASSIFIERS,
    NON_NEGATIVE_MODELS,
    OUTPUT_ROOT,
    RANDOM_STATE,
    TEST_SIZE,
)
from .data import load_nli_dataset
from .features import build_nlp_feature_union
from .grid_search import run_grid_search
from .grids import PARAM_GRIDS
from .logger import log
from .plotting import plot_feature_variance, plot_results


def main():
    t0 = time.time()
    os.makedirs(OUTPUT_ROOT, exist_ok=True)

    # 1. Load data
    texts, raw_labels, y, label_encoder = load_nli_dataset(DATA_PATH)
    texts_train, texts_val, y_train, y_val = train_test_split(
        texts, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    log.info("Split: Train=%d | Val=%d | Classes=%d", len(texts_train), len(texts_val), len(label_encoder.classes_))

    # 2. Build & fit FeatureUnion
    log.info("Fitting Arabic NLP FeatureUnion (Word LSA + Char LSA + Text Stats)...")
    feature_union = build_nlp_feature_union()
    X_train = feature_union.fit_transform(texts_train)
    X_val = feature_union.transform(texts_val)

    w_dim = feature_union.transformer_list[0][1].named_steps["svd"].svd_.n_components
    c_dim = feature_union.transformer_list[1][1].named_steps["svd"].svd_.n_components
    s_dim = 9
    log.info("Feature matrix: Train=%s | Val=%s", X_train.shape, X_val.shape)
    plot_feature_variance(X_train, (w_dim, c_dim, s_dim), OUTPUT_ROOT)

    # Non-negative shifted matrix for MultinomialNB / ComplementNB
    col_min = X_train.min(axis=0)
    X_train_nonneg = np.clip(X_train - col_min, 0, None)
    X_val_nonneg = np.clip(X_val - col_min, 0, None)

    # 3. Discover classifiers
    all_clf = all_estimators(type_filter="classifier")
    filtered_clf = [(name, cls) for name, cls in all_clf if name not in EXCLUDED_CLASSIFIERS]
    log.info("Evaluating %d scikit-learn classifiers...", len(filtered_clf))

    # 4. Run grid search across classifiers
    results = []
    for model_name, ModelClass in tqdm(filtered_clf, desc="Classifiers"):
        if model_name not in PARAM_GRIDS:
            log.warning("[%s] No param grid defined — skipping.", model_name)
            continue
        try:
            if model_name in NON_NEGATIVE_MODELS:
                X_tr, X_vl = X_train_nonneg, X_val_nonneg
            else:
                X_tr, X_vl = X_train, X_val

            res = run_grid_search(
                model_class=ModelClass,
                param_grid=PARAM_GRIDS[model_name],
                X_train=X_tr,
                y_train=y_train,
                X_val=X_vl,
                y_val=y_val,
                model_name=model_name,
                output_root=OUTPUT_ROOT,
            )
            results.append(res)
        except Exception as exc:
            log.error("[%s] FAILED: %s", model_name, exc)

    if not results:
        log.error("No results collected.")
        return

    # 5. Summarize and save
    df_res = (
        pd.DataFrame(results)
        .sort_values("Validation Accuracy", ascending=False)
        .reset_index(drop=True)
    )

    print("\n" + "=" * 92)
    print("  ARABIC NLI — CLASSIFIER BENCHMARK (sorted by Validation Accuracy)")
    print("=" * 92)
    print(
        df_res[["Model", "Best CV Accuracy", "Validation Accuracy", "Balanced Accuracy", "F1 Weighted"]]
        .to_string(index=False, float_format=lambda x: f"{x:.4f}")
    )
    print("=" * 92)

    csv_path = os.path.join(OUTPUT_ROOT, "final_results.csv")
    df_res.to_csv(csv_path, index=False)
    plot_results(df_res, OUTPUT_ROOT)

    log.info("Done in %.1fs! Results saved in '%s'", time.time() - t0, OUTPUT_ROOT)
