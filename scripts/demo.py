"""5-minute interactive live demo script for Project 5:
News Sentiment and Market Signals.

Demonstrates:
1. Live headline scoring comparison: Lexicon vs. TF-IDF+LogReg vs. FinBERT vs. Zero-Shot LLM
2. FinBERT token-level attribution (Responsible-AI explainability)
3. Purged walk-forward backtest results (Gross vs. Net Sharpe after 10 bps costs)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import pandas as pd

from src.baseline import LexiconBaseline, TfidfLogRegBaseline
from src.config import PROCESSED_DATA_DIR, ProjectConfig, RESULTS_DIR, set_global_seed
from src.data_pipeline import load_financial_phrasebank
from src.finbert_model import FinBERTSentiment
from src.responsible_ai import finbert_token_attribution
from src.zeroshot_llm import ZeroShotLLMSentiment


def main() -> None:
    cfg = ProjectConfig()
    set_global_seed(cfg.seed)

    print("=" * 72)
    print(" PROJECT 5 LIVE DEMO: NEWS SENTIMENT AND MARKET SIGNALS")
    print("=" * 72)

    fpb_tr, _, _ = load_financial_phrasebank(cfg.seed)
    lexicon = LexiconBaseline()
    tfidf = TfidfLogRegBaseline(seed=cfg.seed).fit(fpb_tr["text"], fpb_tr["label"])
    finbert = FinBERTSentiment(model_name=cfg.finbert_model_name)
    llm = ZeroShotLLMSentiment(
        backend="hf_local",
        model_name="Qwen/Qwen2.5-0.5B-Instruct",
        cache_path=PROCESSED_DATA_DIR / "zeroshot_cache.jsonl",
    )

    demo_headlines = [
        "Apple reported record quarterly revenue and raised full-year profit guidance.",
        "Management beat Q3 EPS estimates, but cut full-year outlook amid weak demand.",
        "Company announced a routine board meeting scheduled for next Tuesday.",
    ]

    print("\n[1] Live Headline Polarity Comparison (-1.0 Bearish to +1.0 Bullish):")
    s_lex = lexicon.predict_scores(demo_headlines)
    s_tf = tfidf.predict_scores(demo_headlines)
    _, s_fb, _ = finbert.predict(demo_headlines)
    _, s_llm, _ = llm.predict(demo_headlines)

    for i, h in enumerate(demo_headlines):
        print(f"\nHeadline {i+1}: {h}")
        print(
            f"  Lexicon: {s_lex[i]:+.3f} | TF-IDF+LogReg: {s_tf[i]:+.3f} | "
            f"FinBERT: {s_fb[i]:+.3f} | Zero-Shot LLM: {s_llm[i]:+.3f}"
        )

    print("\n[2] Responsible-AI Token Attribution (FinBERT on Mixed Guidance Headline):")
    attr = finbert_token_attribution(finbert, demo_headlines[1])
    top_attr = attr.reindex(attr["attribution"].abs().sort_values(ascending=False).index).head(6)
    print(top_attr.to_string(index=False))

    print("\n[3] Saved Purged Walk-Forward Backtest Summary (10 bps Transaction Costs):")
    bt_path = RESULTS_DIR / "metrics" / "backtest_summary.csv"
    if bt_path.exists():
        bt = pd.read_csv(bt_path)
        print(
            bt[
                ["model", "rank_ic", "gross_sharpe", "net_sharpe", "deflated_sharpe_prob", "avg_daily_turnover"]
            ].to_string(index=False)
        )
    else:
        print("  Run `python scripts/run_pipeline.py` first to generate backtest results.")


if __name__ == "__main__":
    main()

