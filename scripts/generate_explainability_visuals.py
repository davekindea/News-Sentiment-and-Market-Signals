"""Generate enhanced explainability and model-comparison visuals."""

from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.baseline import TfidfLogRegBaseline
from src.config import FIGURES_DIR, ProjectConfig, RESULTS_DIR, set_global_seed
from src.data_pipeline import load_financial_phrasebank
from src.finbert_model import FinBERTSentiment
from src.responsible_ai import finbert_token_attribution


METRICS_DIR = RESULTS_DIR / "metrics"


def plot_model_comparison_overview() -> None:
    nlp_df = pd.read_csv(METRICS_DIR / "nlp_benchmark_results.csv")
    bt_df = pd.read_csv(METRICS_DIR / "backtest_summary.csv")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

    # Panel A: Macro-F1 (FPB vs FiQA)
    models = ["Lexicon (LM)", "TF-IDF + LogReg", "FinBERT", "Zero-Shot LLM"]
    fpb_f1 = [
        nlp_df[(nlp_df["dataset"].str.startswith("FinancialPhraseBank")) & (nlp_df["model"].str.contains(m.split()[0], regex=False))]["macro_f1"].iloc[0]
        for m in models
    ]
    fiqa_f1 = [
        nlp_df[(nlp_df["dataset"] == "FiQA") & (nlp_df["model"].str.contains(m.split()[0], regex=False))]["macro_f1"].iloc[0]
        for m in models
    ]
    x = np.arange(len(models))
    w = 0.35
    axes[0].bar(x - w / 2, fpb_f1, w, label="Financial PhraseBank", color="#1f77b4")
    axes[0].bar(x + w / 2, fiqa_f1, w, label="FiQA (Domain Shift)", color="#ff7f0e")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models, rotation=18, ha="right", fontsize=8.5)
    axes[0].set_ylim(0, 1.0)
    axes[0].set_ylabel("Macro-F1")
    axes[0].set_title("A. NLP Macro-F1: In-Domain vs. Shift", fontsize=10)
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    # Panel B: Gross vs Net Sharpe (10 bps)
    bt_models = ["Price Momentum (5d)", "Lexicon (LM)", "TF-IDF + LogReg", "FinBERT"]
    gross_sr = [bt_df[bt_df["model"] == m]["gross_sharpe"].iloc[0] for m in bt_models]
    net_sr = [bt_df[bt_df["model"] == m]["net_sharpe"].iloc[0] for m in bt_models]
    xb = np.arange(len(bt_models))
    axes[1].bar(xb - w / 2, gross_sr, w, label="Gross Sharpe (0 bps)", color="#2ca02c")
    axes[1].bar(xb + w / 2, net_sr, w, label="Net Sharpe (10 bps)", color="#d62728")
    axes[1].axhline(0.0, color="black", linewidth=0.9)
    axes[1].set_xticks(xb)
    axes[1].set_xticklabels(bt_models, rotation=18, ha="right", fontsize=8.5)
    axes[1].set_ylabel("Annualized Sharpe Ratio")
    axes[1].set_title("B. 1-Day L/S Sharpe: Gross vs. After Costs", fontsize=10)
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)

    # Panel C: Latency (ms/sample, log scale)
    lat = [
        nlp_df[(nlp_df["dataset"] == "FiQA") & (nlp_df["model"].str.contains(m.split()[0], regex=False))]["ms_per_sample"].iloc[0]
        for m in models
    ]
    bars = axes[2].bar(x, lat, color=["#7f7f7f", "#17becf", "#9467bd", "#e377c2"])
    axes[2].set_yscale("log")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(models, rotation=18, ha="right", fontsize=8.5)
    axes[2].set_ylabel("ms / headline (log scale)")
    axes[2].set_title("C. Inference Latency (Challenge C6)", fontsize=10)
    for b, val in zip(bars, lat):
        axes[2].text(b.get_x() + b.get_width() / 2, val * 1.15, f"{val:.2f}", ha="center", va="bottom", fontsize=7.5)
    axes[2].grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "model_comparison_overview.png", dpi=180)
    plt.close(fig)


def plot_explainability_comparison(cfg: ProjectConfig) -> None:
    shap_df = pd.read_csv(METRICS_DIR / "tfidf_shap_top_features.csv").sort_values("mean_signed_shap")
    pert_df = pd.read_csv(METRICS_DIR / "perturbation_robustness.csv")

    fpb_tr, _, _ = load_financial_phrasebank(cfg.seed)
    tfidf = TfidfLogRegBaseline(seed=cfg.seed).fit(fpb_tr["text"], fpb_tr["label"])
    finbert = FinBERTSentiment(model_name=cfg.finbert_model_name)

    mixed_sentence = "Management beat Q3 EPS estimates, but cut full-year outlook amid weak demand."
    attr_fb = finbert_token_attribution(finbert, mixed_sentence)
    words = mixed_sentence.split()
    base_tf = float(tfidf.predict_scores([mixed_sentence])[0])
    masked_tf = [
        " ".join(w for idx, w in enumerate(words) if idx != i)
        for i in range(len(words))
    ]
    attr_tf_vals = base_tf - tfidf.predict_scores(masked_tf)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))

    # Panel A: TF-IDF SHAP Global Feature Drivers
    colors_a = ["#2ca02c" if v >= 0 else "#d62728" for v in shap_df["mean_signed_shap"]]
    axes[0].barh(shap_df["feature"], shap_df["mean_signed_shap"], color=colors_a)
    axes[0].axvline(0.0, color="black", linewidth=0.8)
    axes[0].set_title("A. TF-IDF Global SHAP Drivers", fontsize=10)
    axes[0].set_xlabel("Mean Signed SHAP Polarity")
    axes[0].grid(axis="x", alpha=0.25)

    # Panel B: Token-level Leave-One-Out Comparison on Mixed Guidance
    y_pos = np.arange(len(words))
    h = 0.36
    axes[1].barh(y_pos - h / 2, attr_fb["attribution"].values[::-1], h, label="FinBERT", color="#9467bd")
    axes[1].barh(y_pos + h / 2, attr_tf_vals[::-1], h, label="TF-IDF + LogReg", color="#17becf")
    axes[1].axvline(0.0, color="black", linewidth=0.8)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(words[::-1], fontsize=8)
    axes[1].set_title("B. Token Attribution: Mixed Guidance", fontsize=10)
    axes[1].set_xlabel("Polarity Drop When Token Removed")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="x", alpha=0.25)

    # Panel C: Perturbation Suite Delta Comparison
    tests = pert_df[pert_df["model"] == "FinBERT"]["test_type"].tolist()
    fb_delta = pert_df[pert_df["model"] == "FinBERT"]["delta"].values
    tf_delta = pert_df[pert_df["model"] == "TF-IDF + LogReg"]["delta"].values
    yt = np.arange(len(tests))
    axes[2].barh(yt - h / 2, fb_delta, h, label="FinBERT (5/5 Pass)", color="#2ca02c")
    axes[2].barh(yt + h / 2, tf_delta, h, label="TF-IDF (4/5 Pass)", color="#ff7f0e")
    axes[2].axvline(0.0, color="black", linewidth=0.8)
    axes[2].set_yticks(yt)
    axes[2].set_yticklabels([t.replace("_", "\n") for t in tests], fontsize=7.8)
    axes[2].set_title("C. Perturbation Stress Tests (Score Delta)", fontsize=10)
    axes[2].set_xlabel("Score Change (Perturbed - Original)")
    axes[2].legend(fontsize=8)
    axes[2].grid(axis="x", alpha=0.25)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "explainability_comparison.png", dpi=180)
    plt.close(fig)


def plot_ticker_bias_and_horizon() -> None:
    tb = pd.read_csv(METRICS_DIR / "ticker_bias_audit.csv")
    hz = pd.read_csv(METRICS_DIR / "backtest_horizon_ablation.csv")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    # Panel A: Top 6 & Bottom 6 Tickers by Mean FinBERT Sentiment
    sub_tb = pd.concat([tb.head(6), tb.tail(6)]).sort_values("mean")
    colors = ["#d62728" if v < 0 else "#2ca02c" for v in sub_tb["mean"]]
    axes[0].barh(sub_tb["ticker"], sub_tb["mean"], color=colors)
    axes[0].axvline(0.0, color="black", linewidth=0.8)
    axes[0].set_title("A. Ticker Sentiment Bias Audit (FinBERT Mean Polarity)", fontsize=10)
    axes[0].set_xlabel("Mean Polarity Across Headlines")
    axes[0].grid(axis="x", alpha=0.25)

    # Panel B: Holding Horizon Ablation (1d, 3d, 5d at 10 bps)
    for m_name, color in [
        ("Price Momentum (5d)", "#7f7f7f"),
        ("Lexicon (LM)", "#ff7f0e"),
        ("TF-IDF + LogReg", "#1f77b4"),
        ("FinBERT", "#9467bd"),
    ]:
        s = hz[hz["model"] == m_name]
        axes[1].plot(s["horizon"], s["net_sharpe"], marker="o", linewidth=2.0, label=m_name, color=color)
    axes[1].axhline(0.0, color="black", linestyle="--", linewidth=0.9)
    axes[1].set_title("B. Holding-Horizon Ablation (Net Sharpe @ 10 bps)", fontsize=10)
    axes[1].set_xlabel("Holding Horizon")
    axes[1].set_ylabel("Annualized Net Sharpe Ratio")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "ticker_bias_and_horizon.png", dpi=180)
    plt.close(fig)


def main() -> None:
    cfg = ProjectConfig()
    set_global_seed(cfg.seed)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot_model_comparison_overview()
    plot_explainability_comparison(cfg)
    plot_ticker_bias_and_horizon()
    print("Generated explainability and comparison figures in:", FIGURES_DIR)


if __name__ == "__main__":
    main()
