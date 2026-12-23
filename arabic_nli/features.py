# ------------------------------------------------------------------------------
# 3. ARABIC FEATURE ENGINEERING (FeatureUnion)
# ------------------------------------------------------------------------------
import re

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from .config import CHAR_SVD_DIM, RANDOM_STATE, WORD_SVD_DIM
from .stopwords import _ARABIC_STOPWORDS


def _extract_arabic_text_stats(texts) -> np.ndarray:
    """
    Compute 9 linguistic & structural statistics per Arabic learner text:
      0 char_count
      1 word_count
      2 sentence_count
      3 avg_word_len
      4 unique_word_ratio
      5 digit_ratio
      6 punct_density
      7 diacritic_ratio
      8 stopword_ratio
    """
    rows = []
    for text in texts:
        text = text or ""
        chars = len(text)
        words = re.findall(r"[^\s]+", text)
        n_words = len(words)

        sents = re.split(r"[.!?؟؛\n]+", text)
        n_sents = max(1, sum(1 for s in sents if s.strip()))

        avg_wlen = float(np.mean([len(w) for w in words])) if words else 0.0
        clean_words = [re.sub(r"[^\w\u0600-\u06FF]", "", w) for w in words]
        clean_words = [w for w in clean_words if w]
        uniq_ratio = len(set(clean_words)) / len(clean_words) if clean_words else 0.0

        digit_ratio = sum(c.isdigit() for c in text) / chars if chars > 0 else 0.0
        punct_ratio = sum(c in ".,!?;:()[]{}\"'-،؛؟" for c in text) / chars if chars > 0 else 0.0
        diac_ratio = sum("\u064B" <= c <= "\u0652" for c in text) / chars if chars > 0 else 0.0
        sw_ratio = (
            sum(1 for w in clean_words if w in _ARABIC_STOPWORDS) / len(clean_words)
            if clean_words else 0.0
        )

        rows.append([
            chars, n_words, n_sents, avg_wlen,
            uniq_ratio, digit_ratio, punct_ratio, diac_ratio, sw_ratio,
        ])
    return np.array(rows, dtype=np.float64)


class SafeTruncatedSVD(BaseEstimator, TransformerMixin):
    """TruncatedSVD that safely caps n_components to available dims."""
    def __init__(self, n_components=100, random_state=42):
        self.n_components = n_components
        self.random_state = random_state
        self.svd_ = None

    def fit(self, X, y=None):
        max_comp = max(1, min(self.n_components, X.shape[0] - 1, X.shape[1] - 1))
        self.svd_ = TruncatedSVD(n_components=max_comp, random_state=self.random_state)
        self.svd_.fit(X)
        return self

    def transform(self, X):
        return self.svd_.transform(X)


def build_nlp_feature_union() -> FeatureUnion:
    word_tfidf_lsa = Pipeline([
        ("tfidf", TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            max_features=30_000,
            sublinear_tf=True,
            min_df=2,
            token_pattern=r"(?u)\b\w+\b",
        )),
        ("svd", SafeTruncatedSVD(n_components=WORD_SVD_DIM, random_state=RANDOM_STATE)),
        ("scaler", StandardScaler()),
    ])

    char_tfidf_lsa = Pipeline([
        ("tfidf", TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 5),
            max_features=30_000,
            sublinear_tf=True,
            min_df=2,
        )),
        ("svd", SafeTruncatedSVD(n_components=CHAR_SVD_DIM, random_state=RANDOM_STATE)),
        ("scaler", StandardScaler()),
    ])

    text_stats = Pipeline([
        ("extractor", FunctionTransformer(_extract_arabic_text_stats, validate=False)),
        ("scaler", StandardScaler()),
    ])

    return FeatureUnion([
        ("word_tfidf_lsa", word_tfidf_lsa),
        ("char_tfidf_lsa", char_tfidf_lsa),
        ("text_stats", text_stats),
    ])
