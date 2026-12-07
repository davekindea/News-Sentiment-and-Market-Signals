# 5-Minute Live Demo Guide — Project 5: News Sentiment and Market Signals

## 1. Problem & Industry Link (0:45)
- **Use case:** Bloomberg-style news sentiment feeds and quant fund cross-sectional equity signals.
- **Dominant challenge (C4 — Low signal-to-noise):** Daily equity returns are noisy; random splits leak future information and transaction costs erase high-turnover alpha.
- **Zero-leakage rule (C3):** News arriving at or after `09:30 ET` maps strictly to the *next* tradable session's `Open`.

## 2. Live Terminal Demo (2:15)
Run from `News Sentiment and Market Signals`:
```powershell
& "$env:USERPROFILE\.venvs\nsms\Scripts\python.exe" scripts/demo.py
```
Point out during execution:
1. **Live headline comparison:** On mixed guidance (*"beat Q3 EPS estimates, but cut full-year outlook"*), `TF-IDF+LogReg` scores `+0.170`/`-0.266` while `FinBERT` (`-0.960`) and `Zero-Shot LLM` (`-0.439`) capture the bearish guidance nuance.
2. **Responsible-AI token attribution:** FinBERT's polarity is driven by `cut`, `weak`, `demand`, and `but` — not ticker names.
3. **Purged walk-forward backtest (5 folds, 5-day purge/embargo):** Show Rank IC (`+0.072` FinBERT) and Gross Sharpe (`+0.783` TF-IDF, `+0.368` FinBERT) turning negative at `10 bps` costs (`-0.800` / `-1.046`) due to `~92%` daily turnover.

## 3. Key Takeaways & Visuals (1:15)
Show the generated plots in `results/figures/`:
- `nlp_confusion_matrices.png`: FinBERT hits `0.882` Macro-F1 on Financial PhraseBank, drops to `0.481` on FiQA where `Qwen2.5-0.5B` zero-shot (`0.493`) edges it out.
- `equity_curves_after_costs.png` & `cost_sensitivity.png`: Gross edge is wiped out by `10 bps` daily rebalancing; extending to 3–5 day holding horizons recovers `+0.420` (TF-IDF, 3d) / `+0.273` (FinBERT, 5d) net Sharpe, though Deflated Sharpe Probabilities (`<0.30`) confirm low SNR (C4).

## 4. Responsible-AI & Failure Governance (0:45)
- **Robustness:** FinBERT passes `5/5` perturbation/invariance tests; TF-IDF fails double negation.
- **Governance:** If regime drift or adversarial headlines cause rolling IC decay or turnover/slippage breaches, risk/execution desks trigger an automated exposure kill-switch and fall back to low-turnover baselines before retraining.
