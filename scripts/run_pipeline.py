"""End-to-end reproducible experiment pipeline for Project 5:
News Sentiment and Market Signals.

Runs:
- Step 2: Leakage-free data loading & market-open timestamp alignment
- Step 3: Simple baselines (Loughran-McDonald Lexicon, TF-IDF + LogReg, 5d Momentum)
- Step 4: FinBERT vs. Zero-Shot LLM sentiment & purged walk-forward L/S backtest
- Step 5: Ablations (transaction costs, holding horizon, fold stability) & error analysis
- Step 6: Responsible-AI checks (token attribution, SHAP, perturbation & ticker bias)
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Ensure project root is on sys.path when invoked as `python scripts/run_pipeline.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix

from src.backtest import run_long_short_backtest
from src.baseline import (
    LexiconBaseline,
    TfidfLogRegBaseline,
    evaluate_nlp_predictions,
)
from src.config import FIGURES_DIR, PROCESSED_DATA_DIR, ProjectConfig, RESULTS_DIR, set_global_seed
from src.data_pipeline import (
    load_financial_phrasebank,
    load_fiqa_sentiment,
    load_market_news_and_prices,
)
from src.finbert_model import FinBERTSentiment
from src.responsible_ai import (
    audit_ticker_bias,
    finbert_token_attribution,
    run_perturbation_suite,
    tfidf_shap_top_features,
)
from src.validation import PurgedWalkForwardCV
from src.zeroshot_llm import ZeroShotLLMSentiment


METRICS_DIR = RESULTS_DIR / "metrics"


def _ensure_output_dirs() -> None:
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def run_nlp_benchmarks(
    cfg: ProjectConfig,
    finbert: FinBERTSentiment,
    llm: ZeroShotLLMSentiment,
    max_llm_fpb: int | None = None,
) -> tuple[pd.DataFrame, TfidfLogRegBaseline, dict]:
    """Evaluate Lexicon, TF-IDF+LogReg, FinBERT, and Zero-Shot LLM on FPB & FiQA."""
    fpb_tr, fpb_va, fpb_te = load_financial_phrasebank(cfg.seed)
    fiqa_tr, fiqa_va, fiqa_te = load_fiqa_sentiment()

    # Fit TF-IDF + LogReg on combined FPB + FiQA training splits (cleanly isolated from test)
    tfidf_fpb = TfidfLogRegBaseline(seed=cfg.seed).fit(fpb_tr["text"], fpb_tr["label"])
    tfidf_fiqa = TfidfLogRegBaseline(seed=cfg.seed).fit(fiqa_tr["text"], fiqa_tr["label"])
    tfidf_joint = TfidfLogRegBaseline(seed=cfg.seed).fit(
        pd.concat([fpb_tr["text"], fiqa_tr["text"]], ignore_index=True),
        pd.concat([fpb_tr["label"], fiqa_tr["label"]], ignore_index=True),
    )

    lexicon = LexiconBaseline()
    rows: list[dict] = []
    cm_store: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    error_examples: list[dict] = []

    datasets = [
        ("FinancialPhraseBank", fpb_te, tfidf_fpb, max_llm_fpb),
        ("FiQA", fiqa_te, tfidf_fiqa, None),
    ]

    for ds_name, test_df, tfidf_model, llm_cap in datasets:
        texts = test_df["text"].tolist()
        y_true = test_df["label"].to_numpy()

        # 1. Lexicon
        import time
        t0 = time.perf_counter()
        p_lex = lexicon.predict(texts)
        el_lex = time.perf_counter() - t0
        m_lex = evaluate_nlp_predictions(y_true, p_lex, el_lex)
        rows.append({"dataset": ds_name, "model": "Lexicon (LM)", **m_lex})

        # 2. TF-IDF + LogReg
        t0 = time.perf_counter()
        p_tfidf = tfidf_model.predict(texts)
        el_tfidf = time.perf_counter() - t0
        m_tfidf = evaluate_nlp_predictions(y_true, p_tfidf, el_tfidf)
        rows.append({"dataset": ds_name, "model": "TF-IDF + LogReg", **m_tfidf})

        # 3. FinBERT
        p_fb, s_fb, el_fb = finbert.predict(texts)
        m_fb = evaluate_nlp_predictions(y_true, p_fb, el_fb)
        rows.append({"dataset": ds_name, "model": "FinBERT", **m_fb})
        cm_store[f"{ds_name} | FinBERT"] = (y_true, p_fb)
        cm_store[f"{ds_name} | TF-IDF+LogReg"] = (y_true, p_tfidf)

        # 4. Zero-Shot LLM (optionally capped for CPU runtime if specified)
        if llm_cap is not None and llm_cap < len(texts):
            rng = np.random.RandomState(cfg.seed)
            idx_sub = np.sort(rng.choice(len(texts), size=llm_cap, replace=False))
            sub_texts = [texts[i] for i in idx_sub]
            sub_y = y_true[idx_sub]
        else:
            idx_sub = np.arange(len(texts))
            sub_texts = texts
            sub_y = y_true

        p_llm, s_llm, el_llm = llm.predict(sub_texts)
        m_llm = evaluate_nlp_predictions(sub_y, p_llm, el_llm)
        rows.append(
            {
                "dataset": ds_name if llm_cap is None else f"{ds_name} (n={len(sub_texts)})",
                "model": f"Zero-Shot LLM ({llm.model_name.split('/')[-1]})",
                **m_llm,
            }
        )
        cm_store[f"{ds_name} | Zero-Shot LLM"] = (sub_y, p_llm)

        # Collect qualitative error-analysis examples where FinBERT or LLM disagrees with ground truth
        for local_i, orig_i in enumerate(idx_sub):
            if p_fb[orig_i] != y_true[orig_i] or p_llm[local_i] != sub_y[local_i]:
                error_examples.append(
                    {
                        "dataset": ds_name,
                        "text": texts[orig_i],
                        "true_label": cfg.id2label[int(y_true[orig_i])],
                        "tfidf_pred": cfg.id2label[int(p_tfidf[orig_i])],
                        "finbert_pred": cfg.id2label[int(p_fb[orig_i])],
                        "llm_pred": cfg.id2label[int(p_llm[local_i])],
                    }
                )

    flat_rows = []
    for r in rows:
        flat = {
            "dataset": r["dataset"],
            "model": r["model"],
            "macro_f1": r["macro_f1"],
            "weighted_f1": r["weighted_f1"],
            "accuracy": r["accuracy"],
            "ms_per_sample": r["ms_per_sample"],
            "f1_negative": r["per_class"]["negative"],
            "f1_neutral": r["per_class"]["neutral"],
            "f1_positive": r["per_class"]["positive"],
        }
        flat_rows.append(flat)

    nlp_df = pd.DataFrame(flat_rows)
    nlp_df.to_csv(METRICS_DIR / "nlp_benchmark_results.csv", index=False)

    if error_examples:
        pd.DataFrame(error_examples).head(40).to_csv(
            METRICS_DIR / "error_analysis_examples.csv", index=False
        )

    # Plot confusion matrices
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    plot_keys = [
        "FinancialPhraseBank | TF-IDF+LogReg",
        "FinancialPhraseBank | FinBERT",
        "FinancialPhraseBank | Zero-Shot LLM",
        "FiQA | TF-IDF+LogReg",
        "FiQA | FinBERT",
        "FiQA | Zero-Shot LLM",
    ]
    labels = ["neg", "neu", "pos"]
    for ax, key in zip(axes.flat, plot_keys):
        yt, yp = cm_store[key]
        cm = confusion_matrix(yt, yp, labels=[0, 1, 2], normalize="true")
        sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax, cbar=False)
        ax.set_title(key, fontsize=10)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "nlp_confusion_matrices.png", dpi=180)
    plt.close(fig)

    return nlp_df, tfidf_joint, {"fpb_test": fpb_te, "fiqa_test": fiqa_te}


def run_market_backtest_suite(
    cfg: ProjectConfig,
    tfidf_joint: TfidfLogRegBaseline,
    finbert: FinBERTSentiment,
    llm: ZeroShotLLMSentiment,
    llm_market_max_headlines: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run purged walk-forward evaluation & long/short backtests with costs."""
    news_df, prices_df = load_market_news_and_prices()
    news_df = news_df.sort_values(["signal_date", "ticker"]).reset_index(drop=True)

    # Score all 5,740 market headlines with Lexicon, TF-IDF+LogReg, and FinBERT
    lexicon = LexiconBaseline()
    texts = news_df["text"].tolist()
    news_df["score_lexicon"] = lexicon.predict_scores(texts)
    news_df["score_tfidf"] = tfidf_joint.predict_scores(texts)
    _, finbert_scores, _ = finbert.predict(texts)
    news_df["score_finbert"] = finbert_scores

    # Purged walk-forward CV over signal_date (Challenge C4)
    wf = PurgedWalkForwardCV(
        n_splits=cfg.n_splits,
        purge_days=cfg.purge_days,
        embargo_days=cfg.embargo_days,
    )
    oos_indices: list[np.ndarray] = []
    fold_records: list[dict] = []

    returns_1d = prices_df[["date", "ticker", "ret_1d"]].rename(columns={"ret_1d": "forward_return"})

    for train_idx, test_idx, meta in wf.split(news_df["signal_date"]):
        oos_indices.append(test_idx)
        fold_news = news_df.iloc[test_idx]
        fold_dates = set(pd.to_datetime(fold_news["signal_date"]).dt.normalize())
        fold_ret = returns_1d[returns_1d["date"].isin(fold_dates)]

        for m_name, col in [
            ("Lexicon (LM)", "score_lexicon"),
            ("TF-IDF + LogReg", "score_tfidf"),
            ("FinBERT", "score_finbert"),
        ]:
            sig_f = fold_news[["signal_date", "ticker", col]].rename(
                columns={"signal_date": "date", col: "signal"}
            )
            res_f = run_long_short_backtest(
                sig_f, fold_ret, quantile_pct=cfg.quantile_pct, cost_bps=cfg.transaction_cost_bps, n_trials=4
            )
            fold_records.append(
                {
                    "fold": meta.fold_id,
                    "test_start": str(meta.test_start.date()),
                    "test_end": str(meta.test_end.date()),
                    "model": m_name,
                    **res_f.summary,
                }
            )

    oos_idx = np.sort(np.concatenate(oos_indices))
    oos_news = news_df.iloc[oos_idx].copy().reset_index(drop=True)
    oos_dates = set(pd.to_datetime(oos_news["signal_date"]).dt.normalize())
    oos_ret_1d = returns_1d[returns_1d["date"].isin(oos_dates)].copy()

    # Score Zero-Shot LLM on OOS headlines (or active cross-section days if capped)
    if llm_market_max_headlines is not None and len(oos_news) > llm_market_max_headlines:
        # Take the most recent OOS dates up to llm_market_max_headlines so backtest remains contiguous
        oos_llm_sub = oos_news.tail(llm_market_max_headlines).copy()
    else:
        oos_llm_sub = oos_news.copy()

    _, llm_scores, _ = llm.predict(oos_llm_sub["text"].tolist())
    oos_llm_sub["score_llm"] = llm_scores

    # Simple 5-day price momentum baseline on the exact same OOS dates & news-covered pairs
    oos_news["score_momentum"] = oos_news["mom_5d"].fillna(0.0)

    # Full OOS comparison at default 10 bps
    n_trials = 5
    summary_rows: list[dict] = []
    equity_curves: dict[str, pd.DataFrame] = {}

    model_specs = [
        ("Price Momentum (5d)", oos_news, "score_momentum"),
        ("Lexicon (LM)", oos_news, "score_lexicon"),
        ("TF-IDF + LogReg", oos_news, "score_tfidf"),
        ("FinBERT", oos_news, "score_finbert"),
        (f"Zero-Shot LLM (n={len(oos_llm_sub)})", oos_llm_sub, "score_llm"),
    ]

    for m_name, df_src, col in model_specs:
        sig_df = df_src[["signal_date", "ticker", col]].rename(columns={"signal_date": "date", col: "signal"})
        sub_dates = set(pd.to_datetime(sig_df["date"]).dt.normalize())
        sub_ret = oos_ret_1d[oos_ret_1d["date"].isin(sub_dates)]
        res = run_long_short_backtest(
            sig_df, sub_ret, quantile_pct=cfg.quantile_pct, cost_bps=cfg.transaction_cost_bps, n_trials=n_trials
        )
        summary_rows.append({"model": m_name, **res.summary})
        equity_curves[m_name] = res.daily_returns

    # Cost sensitivity ablation (0, 5, 10, 20 bps)
    cost_rows: list[dict] = []
    for bps in cfg.cost_grid_bps:
        for m_name, df_src, col in model_specs:
            sig_df = df_src[["signal_date", "ticker", col]].rename(columns={"signal_date": "date", col: "signal"})
            sub_dates = set(pd.to_datetime(sig_df["date"]).dt.normalize())
            sub_ret = oos_ret_1d[oos_ret_1d["date"].isin(sub_dates)]
            res = run_long_short_backtest(
                sig_df, sub_ret, quantile_pct=cfg.quantile_pct, cost_bps=bps, n_trials=n_trials
            )
            cost_rows.append({"model": m_name, **res.summary})

    # Holding-horizon ablation (1d, 3d, 5d) at 10 bps
    horizon_rows: list[dict] = []
    for h_col, h_label in [("ret_1d", "1-day"), ("ret_3d", "3-day"), ("ret_5d", "5-day")]:
        ret_h = prices_df[["date", "ticker", h_col]].rename(columns={h_col: "forward_return"})
        ret_h = ret_h[ret_h["date"].isin(oos_dates)]
        for m_name, df_src, col in model_specs[:4]:
            sig_df = df_src[["signal_date", "ticker", col]].rename(columns={"signal_date": "date", col: "signal"})
            res = run_long_short_backtest(
                sig_df, ret_h, quantile_pct=cfg.quantile_pct, cost_bps=cfg.transaction_cost_bps, n_trials=n_trials
            )
            horizon_rows.append({"horizon": h_label, "model": m_name, **res.summary})

    summary_df = pd.DataFrame(summary_rows)
    cost_df = pd.DataFrame(cost_rows)
    horizon_df = pd.DataFrame(horizon_rows)
    folds_df = pd.DataFrame(fold_records)

    summary_df.to_csv(METRICS_DIR / "backtest_summary.csv", index=False)
    cost_df.to_csv(METRICS_DIR / "backtest_cost_ablation.csv", index=False)
    horizon_df.to_csv(METRICS_DIR / "backtest_horizon_ablation.csv", index=False)
    folds_df.to_csv(METRICS_DIR / "walkforward_folds.csv", index=False)
    oos_news.to_parquet(PROCESSED_DATA_DIR / "oos_scored_news.parquet", index=False)

    # Plot 1: Equity curves (Gross vs Net 10 bps)
    fig, ax = plt.subplots(figsize=(11, 5.5))
    for m_name in ["Price Momentum (5d)", "TF-IDF + LogReg", "FinBERT"]:
        df_eq = equity_curves[m_name]
        net_eq = (1.0 + df_eq["net_return"]).cumprod()
        ax.plot(df_eq["date"], net_eq, label=f"{m_name} (Net 10 bps)", linewidth=1.8)
    fb_eq = equity_curves["FinBERT"]
    ax.plot(fb_eq["date"], (1.0 + fb_eq["gross_return"]).cumprod(), "--", label="FinBERT (Gross 0 bps)", alpha=0.7)
    ax.axhline(1.0, color="gray", linestyle=":", linewidth=1.0)
    ax.set_title("Purged Walk-Forward Long/Short Equity Curves (Before vs. After 10 bps Costs)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative Growth ($1.00 Start)")
    ax.legend()
    ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "equity_curves_after_costs.png", dpi=180)
    plt.close(fig)

    # Plot 2: Net Sharpe vs Transaction Cost bps
    fig, ax = plt.subplots(figsize=(9, 5))
    for m_name in cost_df["model"].unique():
        sub = cost_df[cost_df["model"] == m_name]
        ax.plot(sub["cost_bps"], sub["net_sharpe"], marker="o", label=m_name)
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_title("Transaction Cost Sensitivity: Annualized Net Sharpe Ratio")
    ax.set_xlabel("One-Way Transaction Cost (bps)")
    ax.set_ylabel("Annualized Net Sharpe Ratio")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "cost_sensitivity.png", dpi=180)
    plt.close(fig)

    return summary_df, cost_df, horizon_df, oos_news


def run_responsible_ai_suite(
    tfidf_joint: TfidfLogRegBaseline,
    finbert: FinBERTSentiment,
    oos_news: pd.DataFrame,
    fpb_test: pd.DataFrame,
) -> None:
    """Run Step 6 explainability, perturbation robustness, and ticker-bias audit."""
    # 1. Perturbation suite
    pert_fb = run_perturbation_suite(lambda txts: finbert.predict(txts)[1])
    pert_fb["model"] = "FinBERT"
    pert_tf = run_perturbation_suite(lambda txts: tfidf_joint.predict_scores(txts))
    pert_tf["model"] = "TF-IDF + LogReg"
    pert_all = pd.concat([pert_fb, pert_tf], ignore_index=True)
    pert_all.to_csv(METRICS_DIR / "perturbation_robustness.csv", index=False)

    # 2. SHAP top features on TF-IDF baseline
    shap_df = tfidf_shap_top_features(tfidf_joint, fpb_test["text"].tolist()[:200], top_k=12)
    shap_df.to_csv(METRICS_DIR / "tfidf_shap_top_features.csv", index=False)

    # 3. FinBERT token attribution on two diagnostic sentences
    ex_pos = "Quarterly revenue surged 18% and management raised full-year profit guidance."
    ex_neg = "Management cut full-year outlook sharply amid weak demand and rising costs."
    attr_pos = finbert_token_attribution(finbert, ex_pos)
    attr_neg = finbert_token_attribution(finbert, ex_neg)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, df_a, title in [
        (axes[0], attr_pos, "FinBERT Token Attribution (Positive Guidance)"),
        (axes[1], attr_neg, "FinBERT Token Attribution (Negative Cut)"),
    ]:
        colors = ["#2ca02c" if v >= 0 else "#d62728" for v in df_a["attribution"]]
        ax.barh(df_a["token"][::-1], df_a["attribution"][::-1], color=colors[::-1])
        ax.axvline(0.0, color="black", linewidth=0.8)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Polarity Contribution (Leave-One-Out)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "responsible_ai_attributions.png", dpi=180)
    plt.close(fig)

    # 4. Ticker bias audit
    bias_df = audit_ticker_bias(oos_news, score_col="score_finbert", ticker_col="ticker")
    bias_df.to_csv(METRICS_DIR / "ticker_bias_audit.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Project 5 end-to-end pipeline.")
    parser.add_argument("--llm-backend", default="hf_local", choices=["hf_local", "openai_compat", "gemini"])
    parser.add_argument("--llm-model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--max-llm-fpb", type=int, default=300, help="Cap FPB test samples for CPU LLM eval (None for all 726)")
    parser.add_argument("--max-llm-market", type=int, default=600, help="Cap OOS market headlines for CPU LLM eval")
    args = parser.parse_args()

    cfg = ProjectConfig()
    set_global_seed(cfg.seed)
    _ensure_output_dirs()

    print("[1/4] Initializing FinBERT & Zero-Shot LLM...")
    finbert = FinBERTSentiment(model_name=cfg.finbert_model_name)
    llm = ZeroShotLLMSentiment(
        backend=args.llm_backend,
        model_name=args.llm_model,
        cache_path=PROCESSED_DATA_DIR / "zeroshot_cache.jsonl",
    )

    print("[2/4] Running NLP Benchmarks (Financial PhraseBank & FiQA)...")
    nlp_df, tfidf_joint, splits = run_nlp_benchmarks(
        cfg, finbert, llm, max_llm_fpb=args.max_llm_fpb
    )
    print(nlp_df[["dataset", "model", "macro_f1", "accuracy", "ms_per_sample"]].to_string(index=False))

    print("\n[3/4] Running Purged Walk-Forward Market Backtest & Ablations...")
    summary_df, cost_df, horizon_df, oos_news = run_market_backtest_suite(
        cfg, tfidf_joint, finbert, llm, llm_market_max_headlines=args.max_llm_market
    )
    print(
        summary_df[
            ["model", "rank_ic", "gross_sharpe", "net_sharpe", "deflated_sharpe_prob", "avg_daily_turnover"]
        ].to_string(index=False)
    )

    print("\n[4/4] Running Responsible-AI Checks...")
    run_responsible_ai_suite(tfidf_joint, finbert, oos_news, splits["fpb_test"])
    print(f"\nAll results and figures saved to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()

