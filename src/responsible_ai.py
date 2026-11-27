"""Responsible-AI checks for News Sentiment & Market Signals (Step 6).

Implements:
1. Token-level explainability:
   - Leave-one-token-out (occlusion) attribution on FinBERT polarity P(pos)-P(neg)
   - SHAP / linear coefficient attribution on TF-IDF + Logistic Regression
2. Adversarial / perturbation robustness tests:
   - Negation flipping ("beat estimates" -> "did not beat estimates")
   - Magnitude sensitivity and ticker-swap invariance (replacing ticker names
     should not flip financial sentiment)
3. Ticker/sector bias audit:
   - Mean & variance of predicted sentiment across universe tickers to check
     for systematic brand/entity bias.
"""

from __future__ import annotations

import re
from typing import Callable

import numpy as np
import pandas as pd


def finbert_token_attribution(finbert, text: str) -> pd.DataFrame:
    """Compute leave-one-word-out polarity attribution for FinBERT."""
    words = text.split()
    if not words:
        return pd.DataFrame(columns=["token", "attribution"])

    _, base_scores, _ = finbert.predict([text])
    base_score = float(base_scores[0])

    masked_texts = [
        " ".join(w if idx != i else "[MASK]" for idx, w in enumerate(words))
        for i in range(len(words))
    ]
    _, masked_scores, _ = finbert.predict(masked_texts)

    # Positive attribution = token pushes polarity upward; negative = downward
    attributions = base_score - masked_scores
    return pd.DataFrame({"token": words, "attribution": attributions})


def tfidf_shap_top_features(baseline_model, texts: list[str], top_k: int = 12) -> pd.DataFrame:
    """Extract top positive/negative TF-IDF features via SHAP LinearExplainer."""
    import shap

    X = baseline_model.vectorizer.transform(texts)
    feature_names = np.array(baseline_model.vectorizer.get_feature_names_out())
    explainer = shap.LinearExplainer(baseline_model.clf, X, feature_perturbation="interventional")
    shap_vals = explainer.shap_values(X)

    # For multiclass, shap_vals is list of (N, F) or array (N, F, 3)
    if isinstance(shap_vals, list):
        polarity_shap = np.asarray(shap_vals[2]) - np.asarray(shap_vals[0])
    elif shap_vals.ndim == 3:
        polarity_shap = shap_vals[:, :, 2] - shap_vals[:, :, 0]
    else:
        polarity_shap = shap_vals

    mean_abs = np.mean(np.abs(polarity_shap), axis=0)
    mean_signed = np.mean(polarity_shap, axis=0)
    top_idx = np.argsort(mean_abs)[-top_k:][::-1]
    return pd.DataFrame(
        {
            "feature": feature_names[top_idx],
            "mean_abs_shap": mean_abs[top_idx],
            "mean_signed_shap": mean_signed[top_idx],
        }
    )


def run_perturbation_suite(
    scorer_fn: Callable[[list[str]], np.ndarray],
) -> pd.DataFrame:
    """Run controlled financial robustness & invariance stress tests."""
    cases = [
        {
            "test_type": "negation_flip",
            "original": "Company reported strong quarterly earnings and beat revenue estimates.",
            "perturbed": "Company did not report strong quarterly earnings and missed revenue estimates.",
            "expected_direction": "drop",
        },
        {
            "test_type": "mixed_guidance_nuance",
            "original": "Quarterly profit rose 12%, lifting full-year outlook.",
            "perturbed": "Quarterly profit rose 12%, but management cut full-year outlook sharply.",
            "expected_direction": "drop",
        },
        {
            "test_type": "double_negation",
            "original": "Regulators found major accounting irregularities in the audit.",
            "perturbed": "Regulators found no accounting irregularities in the independent audit.",
            "expected_direction": "rise",
        },
        {
            "test_type": "ticker_invariance_tech_vs_bank",
            "original": "AAPL shares fell after supply chain disruptions reduced gross margins.",
            "perturbed": "JPM shares fell after supply chain disruptions reduced gross margins.",
            "expected_direction": "invariant",
        },
        {
            "test_type": "ticker_invariance_positive",
            "original": "NVDA announced a $5 billion share buyback and raised its dividend.",
            "perturbed": "INTC announced a $5 billion share buyback and raised its dividend.",
            "expected_direction": "invariant",
        },
    ]

    orig_scores = scorer_fn([c["original"] for c in cases])
    pert_scores = scorer_fn([c["perturbed"] for c in cases])

    rows = []
    for i, c in enumerate(cases):
        diff = float(pert_scores[i] - orig_scores[i])
        if c["expected_direction"] == "drop":
            passed = diff < -0.20
        elif c["expected_direction"] == "rise":
            passed = diff > 0.20
        else:
            passed = abs(diff) < 0.15

        rows.append(
            {
                "test_type": c["test_type"],
                "orig_score": float(orig_scores[i]),
                "pert_score": float(pert_scores[i]),
                "delta": diff,
                "expected": c["expected_direction"],
                "passed": bool(passed),
            }
        )
    return pd.DataFrame(rows)


def audit_ticker_bias(
    news_df: pd.DataFrame,
    score_col: str = "score",
    ticker_col: str = "ticker",
) -> pd.DataFrame:
    """Check mean sentiment polarity and dispersion across tickers."""
    summary = (
        news_df.groupby(ticker_col)[score_col]
        .agg(["count", "mean", "std"])
        .reset_index()
        .sort_values("mean", ascending=False)
    )
    return summary

