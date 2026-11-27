"""Simple, honest baseline models for financial news sentiment (Step 3).

Includes:
1. LexiconBaseline: Financial dictionary polarity scorer (inspired by
   Loughran & McDonald, 2011) with simple negation handling.
2. TfidfLogRegBaseline: Leakage-free TF-IDF (1-2 ngrams) + balanced
   Logistic Regression baseline trained strictly inside training splits.
"""

from __future__ import annotations

import re
import time
from typing import Iterable

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score


_TOKEN_RE = re.compile(r"[a-zA-Z0-9']+")
_NEGATORS = frozenset({"not", "no", "never", "without", "hardly", "neither", "nor", "n't"})

# Focused Loughran-McDonald-inspired financial sentiment lexicon
_LM_POSITIVE = frozenset({
    "profit", "profits", "profitable", "gain", "gains", "gained", "growth", "grow",
    "grew", "growing", "beat", "beats", "beating", "strong", "stronger", "strength",
    "upgrade", "upgraded", "upgrades", "surge", "surged", "surging", "rise", "rose",
    "rising", "higher", "record", "exceed", "exceeded", "exceeds", "improve",
    "improved", "improving", "improvement", "dividend", "buyback", "expand",
    "expanded", "expansion", "outperform", "outperformed", "bullish", "boost",
    "boosted", "recovery", "recover", "rebound", "rebounded", "positive", "upside",
    "optimistic", "approval", "approved", "win", "won", "winning", "partnership",
    "acquire", "acquisition", "accelerate", "accelerated", "momentum", "rally",
})

_LM_NEGATIVE = frozenset({
    "loss", "losses", "lose", "losing", "lost", "decline", "declined", "declining",
    "drop", "dropped", "dropping", "miss", "missed", "misses", "missing", "weak",
    "weaker", "weakness", "litigation", "lawsuit", "sued", "downgrade", "downgraded",
    "downgrades", "bankruptcy", "bankrupt", "default", "risk", "risks", "deficit",
    "layoff", "layoffs", "cut", "cuts", "cutting", "warning", "warn", "warned",
    "probe", "investigation", "investigated", "fraud", "fall", "fell", "falling",
    "plunge", "plunged", "slump", "slumped", "lower", "reduced", "reduce",
    "impairment", "penalty", "fine", "fined", "debt", "bearish", "downside",
    "recession", "inflation", "delay", "delayed", "suspend", "suspended", "halt",
    "halted", "recall", "recalled", "concern", "concerns", "disappoint",
    "disappointed", "disappointing", "shortfall", "negative", "headwind", "headwinds",
})


class LexiconBaseline:
    """Zero-training financial lexicon sentiment classifier & continuous scorer."""

    def __init__(self, threshold: float = 0.05) -> None:
        self.threshold = threshold

    def _score_one(self, text: str) -> float:
        tokens = _TOKEN_RE.findall(text.lower())
        if not tokens:
            return 0.0
        pos_count = 0.0
        neg_count = 0.0
        for i, tok in enumerate(tokens):
            negated = any(
                tokens[j] in _NEGATORS or tokens[j].endswith("n't")
                for j in range(max(0, i - 2), i)
            )
            if tok in _LM_POSITIVE:
                if negated:
                    neg_count += 1.0
                else:
                    pos_count += 1.0
            elif tok in _LM_NEGATIVE:
                if negated:
                    pos_count += 0.5  # Negated negative is weakly positive/neutral
                else:
                    neg_count += 1.0
        return float((pos_count - neg_count) / (pos_count + neg_count + 1.0))

    def predict_scores(self, texts: Iterable[str]) -> np.ndarray:
        """Return continuous polarity scores in (-1, 1)."""
        return np.array([self._score_one(t) for t in texts], dtype=float)

    def predict(self, texts: Iterable[str]) -> np.ndarray:
        """Return integer class labels: 0=negative, 1=neutral, 2=positive."""
        scores = self.predict_scores(texts)
        preds = np.ones(len(scores), dtype=int)
        preds[scores > self.threshold] = 2
        preds[scores < -self.threshold] = 0
        return preds


class TfidfLogRegBaseline:
    """Honest supervised baseline: TF-IDF (1-2 ngrams) + Logistic Regression."""

    def __init__(self, seed: int = 42, c_reg: float = 1.0, max_features: int = 15000) -> None:
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=max_features,
            sublinear_tf=True,
            min_df=2,
            strip_accents="unicode",
        )
        self.clf = LogisticRegression(
            C=c_reg,
            class_weight="balanced",
            max_iter=1000,
            random_state=seed,
        )
        self.is_fitted = False

    def fit(self, texts: Iterable[str], labels: Iterable[int]) -> "TfidfLogRegBaseline":
        X = self.vectorizer.fit_transform(list(texts))
        y = np.asarray(list(labels), dtype=int)
        self.clf.fit(X, y)
        self.is_fitted = True
        return self

    def predict_proba(self, texts: Iterable[str]) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("TfidfLogRegBaseline must be fitted before calling predict_proba.")
        X = self.vectorizer.transform(list(texts))
        probs = self.clf.predict_proba(X)
        # Ensure columns align to [0, 1, 2] even if a fold lacks a class
        if probs.shape[1] != 3:
            aligned = np.zeros((probs.shape[0], 3), dtype=float)
            for idx, cls in enumerate(self.clf.classes_):
                aligned[:, int(cls)] = probs[:, idx]
            return aligned
        return probs

    def predict(self, texts: Iterable[str]) -> np.ndarray:
        probs = self.predict_proba(texts)
        return np.argmax(probs, axis=1)

    def predict_scores(self, texts: Iterable[str]) -> np.ndarray:
        """Continuous sentiment score P(positive) - P(negative) in [-1, 1]."""
        probs = self.predict_proba(texts)
        return probs[:, 2] - probs[:, 0]


def evaluate_nlp_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    elapsed_sec: float | None = None,
    label_names: tuple[str, ...] = ("negative", "neutral", "positive"),
) -> dict:
    """Compute Macro-F1, accuracy, per-class F1, and latency ms/sample."""
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    acc = float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))
    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1, 2],
        target_names=list(label_names),
        output_dict=True,
        zero_division=0,
    )
    ms_per_sample = (
        float(elapsed_sec * 1000.0 / max(len(y_true), 1)) if elapsed_sec is not None else None
    )
    return {
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "accuracy": acc,
        "ms_per_sample": ms_per_sample,
        "per_class": {name: report[name]["f1-score"] for name in label_names},
    }

