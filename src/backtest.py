"""Long/short quantile portfolio backtester with explicit transaction costs.

Designed for Project 5:
- Dollar-neutral cross-sectional portfolio (long top quantile +0.5 weight,
  short bottom quantile -0.5 weight, gross exposure = 1.0).
- Computes daily Information Coefficient (Pearson IC & Spearman Rank IC),
  gross returns, explicit turnover-based transaction costs, net returns,
  annualized Sharpe before/after costs, max drawdown, and Deflated Sharpe.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from src.validation import annualized_sharpe, deflated_sharpe_ratio


@dataclass
class BacktestResult:
    daily_returns: pd.DataFrame
    daily_ic: pd.DataFrame
    summary: dict[str, float]


def _max_drawdown(returns: pd.Series) -> float:
    if len(returns) == 0:
        return 0.0
    equity = (1.0 + returns.fillna(0.0)).cumprod()
    peak = equity.cummax()
    dd = equity / peak - 1.0
    return float(dd.min())


def run_long_short_backtest(
    signals_df: pd.DataFrame,
    returns_df: pd.DataFrame,
    quantile_pct: float = 0.20,
    cost_bps: float = 10.0,
    min_cross_section: int = 6,
    signal_col: str = "signal",
    return_col: str = "forward_return",
    n_trials: int = 1,
) -> BacktestResult:
    """Run a dollar-neutral cross-sectional long/short backtest.

    Parameters
    ----------
    signals_df : DataFrame with columns ['date', 'ticker', signal_col]
        Multiple signals on the same (date, ticker) are averaged.
    returns_df : DataFrame with columns ['date', 'ticker', return_col]
        Leakage-free tradable forward returns aligned strictly after signal time.
    quantile_pct : Fraction of cross-section for long and short legs (e.g. 0.20).
    cost_bps : One-way transaction cost in basis points (e.g. 10 bps = 0.10%).
    min_cross_section : Minimum number of distinct tickers with signals on day t
        required to form a balanced long/short book.
    n_trials : Number of strategy variants tested (for Deflated Sharpe Ratio).
    """
    sig = signals_df[["date", "ticker", signal_col]].copy()
    sig["date"] = pd.to_datetime(sig["date"]).dt.normalize()
    sig = sig.groupby(["date", "ticker"], as_index=False)[signal_col].mean()

    ret = returns_df[["date", "ticker", return_col]].copy()
    ret["date"] = pd.to_datetime(ret["date"]).dt.normalize()
    ret = ret.dropna(subset=[return_col])

    merged = sig.merge(ret, on=["date", "ticker"], how="inner").sort_values(["date", "ticker"])
    if merged.empty:
        raise ValueError("No overlapping (date, ticker) observations between signals and returns.")

    all_dates = np.sort(ret["date"].unique())
    cost_rate = cost_bps / 10_000.0

    prev_weights: dict[str, float] = {}
    daily_records: list[dict] = []
    ic_records: list[dict] = []

    grouped = {d: grp for d, grp in merged.groupby("date")}

    for dt in all_dates:
        grp = grouped.get(dt)
        if grp is None or len(grp) < min_cross_section or grp[signal_col].nunique() < 2:
            # Flatten book if insufficient cross-sectional signal
            if prev_weights:
                turnover = sum(abs(w) for w in prev_weights.values())
                cost = turnover * cost_rate
                prev_weights = {}
            else:
                turnover = 0.0
                cost = 0.0
            daily_records.append(
                {
                    "date": dt,
                    "gross_return": 0.0,
                    "cost": cost,
                    "net_return": -cost,
                    "turnover": turnover,
                    "n_long": 0,
                    "n_short": 0,
                    "active": False,
                }
            )
            continue

        # Cross-sectional IC on day dt
        if grp[return_col].std() > 1e-12 and grp[signal_col].std() > 1e-12:
            p_ic, _ = pearsonr(grp[signal_col], grp[return_col])
            s_ic, _ = spearmanr(grp[signal_col], grp[return_col])
            ic_records.append(
                {
                    "date": dt,
                    "pearson_ic": float(p_ic),
                    "spearman_ic": float(s_ic),
                    "n_tickers": int(len(grp)),
                }
            )

        n_leg = max(1, int(np.floor(len(grp) * quantile_pct)))
        ranked = grp.sort_values(signal_col, ascending=True).reset_index(drop=True)
        short_df = ranked.iloc[:n_leg]
        long_df = ranked.iloc[-n_leg:]

        new_weights: dict[str, float] = {}
        for t in long_df["ticker"]:
            new_weights[t] = 0.5 / len(long_df)
        for t in short_df["ticker"]:
            new_weights[t] = new_weights.get(t, 0.0) - (0.5 / len(short_df))

        all_tickers = set(prev_weights.keys()) | set(new_weights.keys())
        turnover = sum(abs(new_weights.get(t, 0.0) - prev_weights.get(t, 0.0)) for t in all_tickers)
        cost = turnover * cost_rate

        ret_map = dict(zip(grp["ticker"], grp[return_col]))
        gross_ret = sum(w * ret_map.get(t, 0.0) for t, w in new_weights.items())
        net_ret = gross_ret - cost

        # Drift weights by realized returns before next rebalance
        drifted: dict[str, float] = {}
        for t, w in new_weights.items():
            r_t = ret_map.get(t, 0.0)
            drifted[t] = w * (1.0 + r_t)
        prev_weights = drifted

        daily_records.append(
            {
                "date": dt,
                "gross_return": float(gross_ret),
                "cost": float(cost),
                "net_return": float(net_ret),
                "turnover": float(turnover),
                "n_long": int(len(long_df)),
                "n_short": int(len(short_df)),
                "active": True,
            }
        )

    daily_df = pd.DataFrame(daily_records).sort_values("date").reset_index(drop=True)
    ic_df = pd.DataFrame(ic_records)

    active_df = daily_df[daily_df["active"]]
    gross_series = daily_df["gross_return"]
    net_series = daily_df["net_return"]

    dsr_net = deflated_sharpe_ratio(net_series, n_trials=n_trials)
    mean_pearson_ic = float(ic_df["pearson_ic"].mean()) if not ic_df.empty else 0.0
    mean_spearman_ic = float(ic_df["spearman_ic"].mean()) if not ic_df.empty else 0.0
    ic_std = float(ic_df["spearman_ic"].std(ddof=1)) if len(ic_df) > 1 else 0.0
    icir = float(mean_spearman_ic / ic_std * np.sqrt(252)) if ic_std > 1e-12 else 0.0

    summary = {
        "n_days": int(len(daily_df)),
        "active_days": int(len(active_df)),
        "cost_bps": float(cost_bps),
        "pearson_ic": mean_pearson_ic,
        "rank_ic": mean_spearman_ic,
        "icir": icir,
        "gross_ann_return": float(gross_series.mean() * 252),
        "net_ann_return": float(net_series.mean() * 252),
        "gross_sharpe": annualized_sharpe(gross_series),
        "net_sharpe": annualized_sharpe(net_series),
        "deflated_sharpe_prob": float(dsr_net["dsr_prob"]),
        "max_drawdown_net": _max_drawdown(net_series),
        "avg_daily_turnover": float(daily_df["turnover"].mean()),
    }
    return BacktestResult(daily_returns=daily_df, daily_ic=ic_df, summary=summary)

