"""Leakage-free data loading and market-calendar timestamp alignment (Step 2).

Loads and caches:
1. Financial PhraseBank (`warwickai/financial_phrasebank_mirror`) -> stratified
   train / val / test splits (70 / 15 / 15) with fixed random seed.
2. FiQA Sentiment (`vikrantburman/fiqa-sentiment-classification`) -> official
   train / valid / test splits mapped to canonical 3-class labels.
3. US Equity Market News (`ic-fspml/stock_news_sentiment`) + daily OHLCV prices
   (`yfinance`) aligned strictly to the next tradable market open (09:30 ET)
   so zero look-ahead leakage is possible.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split
import yfinance as yf

from src.config import PROCESSED_DATA_DIR, RAW_DATA_DIR


def _ensure_dirs() -> None:
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)


def load_financial_phrasebank(seed: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load Financial PhraseBank and return stratified (train, val, test) DataFrames."""
    _ensure_dirs()
    train_p = PROCESSED_DATA_DIR / "fpb_train.parquet"
    val_p = PROCESSED_DATA_DIR / "fpb_val.parquet"
    test_p = PROCESSED_DATA_DIR / "fpb_test.parquet"

    if train_p.exists() and val_p.exists() and test_p.exists():
        return pd.read_parquet(train_p), pd.read_parquet(val_p), pd.read_parquet(test_p)

    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    ds = load_dataset("warwickai/financial_phrasebank_mirror", split="train")
    df = ds.to_pandas()[["sentence", "label"]].rename(columns={"sentence": "text"})
    df["text"] = df["text"].astype(str).str.strip()
    df["label"] = df["label"].astype(int)
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)

    train_df, temp_df = train_test_split(
        df, test_size=0.30, stratify=df["label"], random_state=seed
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df["label"], random_state=seed
    )

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    train_df.to_parquet(train_p, index=False)
    val_df.to_parquet(val_p, index=False)
    test_df.to_parquet(test_p, index=False)
    return train_df, val_df, test_df


def _fiqa_score_to_label(score: float, neutral_band: float = 0.10) -> int:
    if score < -neutral_band:
        return 0
    if score > neutral_band:
        return 2
    return 1


def load_fiqa_sentiment() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load FiQA sentiment splits mapped to canonical {0: neg, 1: neu, 2: pos}."""
    _ensure_dirs()
    train_p = PROCESSED_DATA_DIR / "fiqa_train.parquet"
    val_p = PROCESSED_DATA_DIR / "fiqa_val.parquet"
    test_p = PROCESSED_DATA_DIR / "fiqa_test.parquet"

    if train_p.exists() and val_p.exists() and test_p.exists():
        return pd.read_parquet(train_p), pd.read_parquet(val_p), pd.read_parquet(test_p)

    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    ds = load_dataset("vikrantburman/fiqa-sentiment-classification")

    def _fmt(split_name: str) -> pd.DataFrame:
        sub = ds[split_name].to_pandas()[["sentence", "score", "target", "aspect"]].copy()
        sub = sub.rename(columns={"sentence": "text", "score": "raw_score"})
        sub["text"] = sub["text"].astype(str).str.strip()
        sub["label"] = sub["raw_score"].astype(float).apply(_fiqa_score_to_label)
        return sub.reset_index(drop=True)

    train_df = _fmt("train")
    val_df = _fmt("valid")
    test_df = _fmt("test")

    train_df.to_parquet(train_p, index=False)
    val_df.to_parquet(val_p, index=False)
    test_df.to_parquet(test_p, index=False)
    return train_df, val_df, test_df


def _map_to_next_tradable_date(
    utc_ts: pd.Series, trading_dates: pd.DatetimeIndex
) -> pd.Series:
    """Map UTC article timestamps strictly to the next tradable NYSE session.

    Rule (zero look-ahead bias):
    - Convert UTC timestamp to America/New_York.
    - If local date is a trading day AND local time < 09:30 ET:
      the news is known before the opening bell, so `signal_date = local_date`
      (traded at `Open[signal_date]`).
    - Otherwise (intraday >= 09:30 ET, after-hours, weekend, or holiday):
      the news cannot be traded at that day's open, so it maps strictly to the
      *next* trading day (`signal_date > local_date`) at `Open[signal_date]`.
    """
    et = pd.to_datetime(utc_ts, utc=True).dt.tz_convert("America/New_York")
    local_dates = et.dt.tz_localize(None).dt.normalize()
    is_pre_open = (et.dt.hour < 9) | ((et.dt.hour == 9) & (et.dt.minute < 30))

    td_arr = np.sort(trading_dates.normalize().unique().values)
    td_set = set(td_arr)

    aligned = []
    for d, pre in zip(local_dates.values, is_pre_open.values):
        if pre and (d in td_set):
            aligned.append(d)
        else:
            pos = int(np.searchsorted(td_arr, d, side="right"))
            aligned.append(td_arr[pos] if pos < len(td_arr) else pd.NaT)
    return pd.Series(pd.to_datetime(aligned), index=utc_ts.index)


def load_market_news_and_prices(
    start_date: str = "2017-01-01",
    end_date: str = "2020-06-30",
    top_n_tickers: int = 30,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load timestamp-aligned US equity news and forward tradable returns.

    Returns
    -------
    news_df : DataFrame with ['signal_date', 'article_date', 'ticker', 'sector', 'text',
                              'ret_1d', 'ret_3d', 'ret_5d']
    prices_df : DataFrame with ['date', 'ticker', 'open', 'close', 'ret_1d', 'ret_3d',
                                'ret_5d', 'mom_5d']
    """
    _ensure_dirs()
    news_cache = PROCESSED_DATA_DIR / "market_news_aligned.parquet"
    prices_cache = PROCESSED_DATA_DIR / "market_prices_aligned.parquet"

    if news_cache.exists() and prices_cache.exists():
        return pd.read_parquet(news_cache), pd.read_parquet(prices_cache)

    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    ds = load_dataset("ic-fspml/stock_news_sentiment", split="train")
    raw_news = ds.to_pandas()
    raw_news = raw_news[raw_news["type"] == "EQUITY"].copy()
    raw_news["article_date"] = pd.to_datetime(raw_news["article_date"], utc=True)
    raw_news = raw_news[
        (raw_news["article_date"] >= pd.Timestamp(start_date, tz="UTC"))
        & (raw_news["article_date"] <= pd.Timestamp(end_date, tz="UTC"))
    ].copy()

    # Select top liquid tickers by news volume (fetch slightly more in case any delisted)
    candidate_tickers = raw_news["ticker"].value_counts().head(top_n_tickers + 10).index.tolist()

    px_raw = yf.download(
        candidate_tickers,
        start="2016-12-01",
        end="2020-07-15",
        auto_adjust=True,
        progress=False,
        threads=True,
    )
    if px_raw.empty:
        raise RuntimeError("yfinance returned empty price DataFrame.")

    open_px = px_raw["Open"].copy()
    close_px = px_raw["Close"].copy()

    # Keep tickers with >= 90% trading day coverage
    min_days = int(0.90 * len(close_px))
    valid_tickers = [
        t for t in candidate_tickers
        if t in close_px.columns and close_px[t].notna().sum() >= min_days and open_px[t].notna().sum() >= min_days
    ][:top_n_tickers]

    open_px = open_px[valid_tickers].ffill()
    close_px = close_px[valid_tickers].ffill()

    # Tradable forward returns from Open[t] (zero look-ahead)
    ret_1d = close_px / open_px - 1.0
    ret_3d = close_px.shift(-2) / open_px - 1.0
    ret_5d = close_px.shift(-4) / open_px - 1.0
    # Trailing 5-day close-to-close momentum prior to day t open (uses t-1 vs t-6)
    mom_5d = close_px.shift(1) / close_px.shift(6) - 1.0

    price_frames = []
    for t in valid_tickers:
        sub = pd.DataFrame(
            {
                "date": close_px.index.tz_localize(None).normalize(),
                "ticker": t,
                "open": open_px[t].values,
                "close": close_px[t].values,
                "ret_1d": ret_1d[t].values,
                "ret_3d": ret_3d[t].values,
                "ret_5d": ret_5d[t].values,
                "mom_5d": mom_5d[t].values,
            }
        )
        price_frames.append(sub)

    prices_df = pd.concat(price_frames, ignore_index=True)
    prices_df = prices_df[
        (prices_df["date"] >= pd.Timestamp(start_date))
        & (prices_df["date"] <= pd.Timestamp(end_date))
    ].dropna(subset=["ret_1d"]).reset_index(drop=True)

    trading_dates = pd.DatetimeIndex(sorted(prices_df["date"].unique()))

    news_sub = raw_news[raw_news["ticker"].isin(valid_tickers)].copy()
    news_sub["text"] = news_sub["article_headline"].astype(str).str.strip()
    news_sub = news_sub[news_sub["text"].str.len() > 5].copy()
    news_sub["signal_date"] = _map_to_next_tradable_date(news_sub["article_date"], trading_dates)
    news_sub = news_sub.dropna(subset=["signal_date"]).copy()

    # Merge aligned forward returns
    news_df = news_sub.merge(
        prices_df[["date", "ticker", "ret_1d", "ret_3d", "ret_5d", "mom_5d"]],
        left_on=["signal_date", "ticker"],
        right_on=["date", "ticker"],
        how="inner",
    )
    news_df = (
        news_df[
            ["signal_date", "article_date", "ticker", "sector", "text", "ret_1d", "ret_3d", "ret_5d", "mom_5d"]
        ]
        .sort_values(["signal_date", "ticker"])
        .reset_index(drop=True)
    )

    news_df.to_parquet(news_cache, index=False)
    prices_df.to_parquet(prices_cache, index=False)
    return news_df, prices_df

