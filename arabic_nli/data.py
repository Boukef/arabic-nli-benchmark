# ------------------------------------------------------------------------------
# 2. DATA LOADING & PREPROCESSING
# ------------------------------------------------------------------------------
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from .config import (
    EXCLUDE_CLASSES,
    INCLUDE_FIRST_DOM_CLASS,
    MAX_SAMPLES_PER_CLASS,
    MIN_SAMPLES_PER_CLASS,
    RANDOM_STATE,
    TARGET_COL,
    TEXT_COL,
    TOP_N_CLASSES,
)
from .logger import log


def load_nli_dataset(path: str) -> Tuple[List[str], List[str], np.ndarray, LabelEncoder]:
    log.info("Loading dataset from %s ...", path)
    df = pd.read_csv(path, encoding="utf-8")
    if TEXT_COL not in df.columns or TARGET_COL not in df.columns:
        raise ValueError(f"Expected columns '{TEXT_COL}' and '{TARGET_COL}', found {list(df.columns)}")

    df = df[[TEXT_COL, TARGET_COL]].dropna().copy()
    df[TEXT_COL] = df[TEXT_COL].astype(str).str.strip()
    df[TARGET_COL] = df[TARGET_COL].astype(str).str.strip()
    df = df[(df[TEXT_COL] != "") & (df[TARGET_COL] != "")]

    if EXCLUDE_CLASSES:
        df = df[~df[TARGET_COL].isin(EXCLUDE_CLASSES)]

    # Drop the #1 dominant class if INCLUDE_FIRST_DOM_CLASS is False
    if not INCLUDE_FIRST_DOM_CLASS and not df.empty:
        first_dom_class = df[TARGET_COL].value_counts().idxmax()
        first_dom_count = df[TARGET_COL].value_counts().iloc[0]
        df = df[df[TARGET_COL] != first_dom_class].copy()
        log.info("Excluded #1 dominant class: '%s' (%d samples)", first_dom_class, first_dom_count)

    # Filter out rare classes
    counts = df[TARGET_COL].value_counts()
    valid_classes = counts[counts >= MIN_SAMPLES_PER_CLASS].index
    df = df[df[TARGET_COL].isin(valid_classes)].copy()

    # Keep only top N classes (from the remaining classes)
    if TOP_N_CLASSES is not None:
        top_classes = df[TARGET_COL].value_counts().head(TOP_N_CLASSES).index
        df = df[df[TARGET_COL].isin(top_classes)].copy()

    if MAX_SAMPLES_PER_CLASS is not None:
        df = (
            df.groupby(TARGET_COL, group_keys=False)
            .apply(lambda g: g.sample(n=min(len(g), MAX_SAMPLES_PER_CLASS), random_state=RANDOM_STATE))
            .reset_index(drop=True)
        )

    if df.empty or df[TARGET_COL].nunique() < 2:
        raise ValueError("Not enough classes/samples left after filtering.")

    le = LabelEncoder()
    y = le.fit_transform(df[TARGET_COL])

    log.info("Dataset ready: %d samples across %d classes.", len(df), len(le.classes_))
    print("\nSelected class distribution:")
    print(df[TARGET_COL].value_counts().to_string())
    print()

    return df[TEXT_COL].tolist(), df[TARGET_COL].tolist(), y, le
