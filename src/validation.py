"""Temporal validation and statistical significance metrics for Challenge C4.

Implements:
1. Purged Walk-Forward Cross-Validation (with purge and embargo windows) to
   prevent overlapping-label and look-ahead leakage in financial time series.
2. Deflated Sharpe Ratio (Bailey & López de Prado, 2014) to correct Sharpe
   ratios for non-normality (skewness, kurtosis) and multiple-testing bias.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np
import pandas as pd
from scipy.stats import norm


@dataclass(frozen=True)
class WalkForwardFold:
    fold_id: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    n_train_dates: int
    n_test_dates: int


class PurgedWalkForwardCV:
    """Expanding-window purged walk-forward validator over trading dates.

    For each fold:
    - Test dates occupy contiguous non-overlapping chunks after an initial
      minimum training period.
    - Any training observation within `purge_days` trading days before
      `test_start` is removed so forward-return labels (`holding_days`) cannot
      overlap the test period.
    - `embargo_days` documents/enforces the post-test buffer before subsequent
      observations would be reused in rolling schemes.
    """

    def __init__(
        self,
        n_splits: int = 5,
        purge_days: int = 5,
        embargo_days: int = 5,
        min_train_fraction: float = 0.40,
    ) -> None:
        if n_splits < 2:
            raise ValueError("n_splits must be >= 2")
        if purge_days < 0 or embargo_days < 0:
            raise ValueError("purge_days and embargo_days must be non-negative")
        if not (0.1 <= min_train_fraction < 0.9):
            raise ValueError("min_train_fraction must be in [0.1, 0.9)")
        self.n_splits = n_splits
        self.purge_days = purge_days
        self.embargo_days = embargo_days
        self.min_train_fraction = min_train_fraction

    def split(
        self, dates: pd.Series | pd.DatetimeIndex
    ) -> Iterator[tuple[np.ndarray, np.ndarray, WalkForwardFold]]:
        """Yield (train_idx, test_idx, WalkForwardFold) for row-level dates."""
        date_series = pd.to_datetime(pd.Series(dates)).dt.normalize().reset_index(drop=True)
        unique_dates = np.sort(date_series.unique())
        n_dates = len(unique_dates)

        min_train_dates = max(int(np.floor(n_dates * self.min_train_fraction)), self.purge_days + 10)
        remaining = n_dates - min_train_dates
        if remaining < self.n_splits:
            raise ValueError(
                f"Not enough unique trading dates ({n_dates}) for {self.n_splits} splits "
                f"with min_train_dates={min_train_dates}."
            )

        test_block = remaining // self.n_splits
        if test_block < 1:
            raise ValueError("Test block size is < 1 trading day.")

        for fold in range(self.n_splits):
            test_start_pos = min_train_dates + fold * test_block
            test_end_pos = (
                n_dates if fold == self.n_splits - 1 else min_train_dates + (fold + 1) * test_block
            )
            train_end_pos = test_start_pos - self.purge_days
            if train_end_pos <= 0:
                continue

            train_dates = set(unique_dates[:train_end_pos])
            test_dates = set(unique_dates[test_start_pos:test_end_pos])

            # Assertion: zero overlap and strict temporal gap >= purge_days
            assert max(train_dates) < min(test_dates), "Temporal leakage detected in walk-forward split!"

            train_idx = np.where(date_series.isin(train_dates))[0]
            test_idx = np.where(date_series.isin(test_dates))[0]

            meta = WalkForwardFold(
                fold_id=fold + 1,
                train_start=pd.Timestamp(unique_dates[0]),
                train_end=pd.Timestamp(unique_dates[train_end_pos - 1]),
                test_start=pd.Timestamp(unique_dates[test_start_pos]),
                test_end=pd.Timestamp(unique_dates[test_end_pos - 1]),
                n_train_dates=len(train_dates),
                n_test_dates=len(test_dates),
            )
            yield train_idx, test_idx, meta


def annualized_sharpe(returns: pd.Series | np.ndarray, periods_per_year: int = 252) -> float:
    """Compute annualized Sharpe ratio (zero risk-free rate for market-neutral L/S)."""
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    if len(r) < 2:
        return 0.0
    std = np.std(r, ddof=1)
    if std <= 1e-12:
        return 0.0
    return float(np.mean(r) / std * np.sqrt(periods_per_year))


def deflated_sharpe_ratio(
    returns: pd.Series | np.ndarray,
    n_trials: int = 1,
    periods_per_year: int = 252,
) -> dict[str, float]:
    """Compute Probabilistic & Deflated Sharpe Ratio (Bailey & López de Prado, 2014).

    Adjusts observed Sharpe for:
    - finite sample length T,
    - skewness (gamma_3) and excess/raw kurtosis (gamma_4),
    - expected maximum Sharpe across `n_trials` tested configurations.
    """
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    T = len(r)
    if T < 5 or np.std(r, ddof=1) <= 1e-12:
        return {"sharpe_ann": 0.0, "sharpe_non_ann": 0.0, "sr_benchmark": 0.0, "dsr_prob": 0.5}

    sr_non_ann = float(np.mean(r) / np.std(r, ddof=1))
    sr_ann = float(sr_non_ann * np.sqrt(periods_per_year))

    centered = r - np.mean(r)
    m2 = np.mean(centered**2)
    m3 = np.mean(centered**3)
    m4 = np.mean(centered**4)
    skew = float(m3 / (m2**1.5 + 1e-12))
    kurt = float(m4 / (m2**2 + 1e-12))  # Pearson kurtosis (normal = 3.0)

    # Expected max Sharpe under N independent trials (in non-annualized units)
    if n_trials <= 1:
        sr_zero = 0.0
    else:
        emc = 0.5772156649
        z1 = norm.ppf(1.0 - 1.0 / n_trials)
        z2 = norm.ppf(1.0 - 1.0 / (n_trials * np.e))
        # Variance across trial Sharpe estimates approximated by 1 / (T - 1)
        sr_std_trials = np.sqrt(1.0 / max(T - 1, 1))
        sr_zero = float(sr_std_trials * ((1.0 - emc) * z1 + emc * z2))

    denom_sq = 1.0 - skew * sr_non_ann + ((kurt - 1.0) / 4.0) * (sr_non_ann**2)
    denom = np.sqrt(max(denom_sq, 1e-12))
    z_stat = (sr_non_ann - sr_zero) * np.sqrt(max(T - 1, 1)) / denom
    dsr_prob = float(norm.cdf(z_stat))

    return {
        "sharpe_ann": sr_ann,
        "sharpe_non_ann": sr_non_ann,
        "sr_benchmark_ann": float(sr_zero * np.sqrt(periods_per_year)),
        "dsr_prob": dsr_prob,
    }

