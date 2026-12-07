# News Sentiment and Market Signals: FinBERT vs. Zero-Shot LLM Under Purged Walk-Forward Validation

**Course:** Selected Topics in Artificial Intelligence (MSc) — AI in Financial Services  
**Project:** Project 5 (Group B: Representation and Markets)  
**Instructor:** Natnael Argaw (PhD), School of Information Technology and Engineering, Addis Ababa University  

---

## 1. Problem Formulation & Industry Precedent
**Job of Finance Served:** Price discovery, capital allocation, and active portfolio management. Financial markets continuously price unstructured information; converting breaking news headlines into calibrated cross-sectional signals enables systematic long/short equity books to tilt toward positive-surprise issuers and away from deteriorating ones.

**Industry Precedent:** **Bloomberg** parses millions of financial articles in real time to attach entity-level sentiment and novelty scores to terminal feeds, while **quantitative hedge funds** (e.g., Two Sigma, Man AHL) combine NLP sentiment factors with price/fundamental signals in market-neutral portfolios. In institutional practice, NLP classification accuracy (F1) is only an intermediate diagnostic — production viability depends on cross-sectional **Information Coefficient (IC)** and **Sharpe ratio net of transaction costs** under strict temporal validation.

**Dominant Challenges (C1–C6):**
- **C4 (Low Signal-to-Noise — Primary):** Daily equity returns are dominated by noise; backtests easily overfit. Mitigated via **Purged Walk-Forward Cross-Validation** (`purge_days=5`, `embargo_days=5`), **Deflated Sharpe Ratio (DSR)**, and honest simple baselines.
- **C1 (Imbalance & Asymmetric Costs):** `neutral` dominates financial news (Macro-F1 required over accuracy), and daily rebalancing creates ~89–120% daily turnover that erodes weak gross alpha under realistic transaction costs (`0–20 bps` per side).
- **C2 (Drift & Adversaries):** Macro regimes (2017–2020 bull market, Q4 2018 selloff, COVID-19 shock) shift news-return relationships; evaluated fold-by-fold across 5 walk-forward windows.
- **C3 (Delayed & Biased Labels):** News arriving at or after `09:30 ET` cannot be traded at that day's open. All timestamps are converted to `America/New_York` and mapped strictly to the **next tradable session's open (`Open[t]`)**.
- **C5 (Explainability & Fairness):** Audited via SHAP `LinearExplainer`, FinBERT leave-one-token-out attribution, perturbation stress tests, and cross-ticker sentiment bias checks.
- **C6 (Latency & Scale):** Measured inference latency (`ms/sample`) across all models alongside predictive quality.

---

## 2. Data & Leakage-Free Simple Baseline
### Datasets
1. **Financial PhraseBank** (`warwickai/financial_phrasebank_mirror`, Malo et al., 2014): 4,838 unique sentences stratified 70/15/15 (`3,386 train / 726 val / 726 test`; labels `{0: negative, 1: neutral, 2: positive}`, `seed=42`).
2. **FiQA Sentiment** (`vikrantburman/fiqa-sentiment-classification`, Maia et al., 2018): Official splits (`822 train / 117 valid / 234 test`), mapping continuous sentiment scores (`<-0.1` negative, `[-0.1, 0.1]` neutral, `>0.1` positive).
3. **US Equity News & Prices** (`ic-fspml/stock_news_sentiment` + `yfinance`): 5,740 timestamped `EQUITY` headlines across the top 30 liquid tickers (`2017-01-01` to `2020-06-30`, 855 unique signal days, 326 days with `>=6` tickers) aligned strictly to next-open forward returns (`ret_1d`, `ret_3d`, `ret_5d`).

### Honest Simple Baselines
- **NLP Baselines:** (1) **Lexicon (LM)** — Loughran-McDonald-inspired financial dictionary with 2-token negation window; (2) **TF-IDF + Logistic Regression** (1–2 n-grams, `max_features=15,000`, `class_weight="balanced"`) fit strictly on training splits.
- **Trading Baseline:** 5-day trailing **Price Momentum (`mom_5d`)** on the identical news-covered cross-section.

---

## 3. Models & Experimental Setup
- **FinBERT (`ProsusAI/finbert`):** Pretrained financial BERT encoder (Araci, 2019) evaluated in `eval()` mode with dynamic `id2label` mapping to canonical `[negative, neutral, positive]` probabilities and continuous polarity `P(pos) - P(neg)`.
- **Zero-Shot LLM (`Qwen/Qwen2.5-0.5B-Instruct`):** Instruction-tuned causal LLM prompted zero-shot (`Classify the investor sentiment...`) using single-step logit softmax over `["Negative", "Neutral", "Positive"]` tokens for calibrated probabilities and deterministic caching.
- **Long/Short Backtest Engine:** Dollar-neutral cross-sectional portfolio (`+0.5` long top 20%, `-0.5` short bottom 20%, gross leverage `1.0`) rebalanced on active days (`>=6` tickers) over 5 **Purged Walk-Forward** out-of-sample folds (`513` total OOS trading days, `246` active days; Zero-Shot LLM evaluated on the most recent `n=250` OOS headlines covering `30` days / `18` active days due to CPU latency).

---

## 4. Results, Ablations & Error Analysis
### 4.1 NLP Sentiment Benchmarks
| Dataset | Model | Macro-F1 | Accuracy | Latency (ms/sample) |
| :--- | :--- | :---: | :---: | :---: |
| FinancialPhraseBank | Lexicon (LM) | 0.557 | 66.9% | 0.04 |
| FinancialPhraseBank | TF-IDF + LogReg | 0.736 | 77.5% | 0.05 |
| FinancialPhraseBank | **FinBERT** | **0.882** | **89.0%** | 89.7 |
| FinancialPhraseBank (`n=200`) | Zero-Shot LLM (`Qwen2.5-0.5B`) | 0.495 | 50.0% | 808.9 |
| FiQA | Lexicon (LM) | 0.317 | 29.9% | 0.02 |
| FiQA | TF-IDF + LogReg | 0.483 | 65.4% | 0.10 |
| FiQA | FinBERT | 0.481 | 50.9% | 73.4 |
| FiQA | **Zero-Shot LLM (`Qwen2.5-0.5B`)** | **0.493** | **57.3%** | 695.8 |

**Finding:** FinBERT dominates formal financial sentences (Financial PhraseBank Macro-F1 `0.882`), but drops sharply under domain shift to FiQA (`0.481`), where the Zero-Shot LLM (`0.493`) slightly edges out both FinBERT and TF-IDF + LogReg at ~10× the latency of FinBERT.

### 4.2 Purged Walk-Forward Long/Short Backtest (Before vs. After Costs)
| Model | Rank IC | ICIR | Gross Sharpe | Net Sharpe (10 bps) | DSR Prob | Avg Daily Turnover |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Price Momentum (5d) | +0.003 | 0.12 | +0.044 | -0.756 | 0.013 | 83.2% |
| Lexicon (LM) | +0.034 | 1.39 | +0.504 | -1.132 | 0.003 | 89.1% |
| **TF-IDF + LogReg** | +0.030 | 1.17 | **+0.783** | **-0.800** | 0.011 | 92.3% |
| FinBERT | +0.072 | 2.86 | +0.368 | -1.046 | 0.002 | 92.6% |
| Zero-Shot LLM (`n=250`) | +0.160 | 6.61 | -0.053 | -2.272 | 0.028 | 119.8% |

**Honest Negative Result (C4 & C1):** Although all NLP models beat 5-day momentum on Rank IC and Gross Sharpe (`TF-IDF + LogReg` `+0.783`, `FinBERT` `+0.368`), **none survive 10 bps one-way transaction costs at a 1-day holding horizon** because daily news-driven rebalancing generates ~90% daily turnover.

### 4.3 Ablations (Cost Sensitivity & Holding Horizon)
- **Cost Sensitivity (`0 → 5 → 10 → 20 bps`):** At `5 bps`, `TF-IDF + LogReg` is near breakeven (`-0.010` net Sharpe), while `FinBERT` is `-0.340`. At `20 bps`, all 1-day strategies fall below `-1.55` net Sharpe.
- **Holding Horizon (`1d → 3d → 5d` at 10 bps):** Extending holding horizon reduces effective signal decay mismatch: at **3-day**, `TF-IDF + LogReg` reaches `+0.420` net Sharpe (Rank IC `+0.067`, DSR `0.277`), and at **5-day**, `FinBERT` reaches `+0.273` net Sharpe (DSR `0.211`), while 5-day momentum remains `-1.334`. However, all DSR probabilities remain `<0.30`, confirming low statistical significance under C4.

### 4.4 Error Analysis
Inspection of `results/metrics/error_analysis_examples.csv` reveals three recurring failure modes: (1) **Accounting/fair-value neutrality** (*"deal's effect... totals EUR 3.4m, but would not affect financial results"* — FinBERT/TF-IDF correctly predict `neutral`, whereas `Qwen2.5-0.5B` over-reacts to numbers as `negative`); (2) **Informal FiQA microblogs/headlines** where FinBERT mistakes neutral factual reporting for directional tone; and (3) **High-turnover stale/priced-in news** where strong headline polarity produces positive Rank IC (`+0.072`) that is nevertheless wiped out by execution costs.

---

## 5. Responsible-AI Check (15% Weight)
1. **Explainability:** SHAP `LinearExplainer` on TF-IDF identifies financial polarity terms (`decreased`, `fell`, `increase`, `down`) alongside some corpus stopwords (`for`, `an`). FinBERT leave-one-token-out attribution confirms polarity is driven by causal verbs (`surged`, `raised` positive; `cut`, `weak` negative) rather than punctuation.
2. **Perturbation & Invariance Suite:** FinBERT passes **5/5** stress tests (`negation_flip`: `+0.924 → -0.963`, `mixed_guidance_nuance`: `+0.932 → -0.928`, `double_negation`: `-0.928 → -0.295`, and both `ticker_invariance` tests with `|Δ| < 0.008`). By contrast, `TF-IDF + LogReg` fails `double_negation` (`+0.125 → -0.008`) because bag-of-ngrams cannot resolve syntactic scope.
3. **Ticker Bias Audit:** Across 30 equities (`score_finbert`), healthcare names (`MRK` mean `+0.289`, `GILD` `+0.213`, `PFE` `+0.208`) skew positive due to clinical-trial/approval headlines, whereas retail/banking (`M` `-0.214`, `WFC` `-0.125`) skew negative — requiring sector-neutralization before live deployment.
4. **Failure Governance (*How could it fail, who notices, what happens then?*):**
   - *How it fails:* Regime shift (e.g., good macro news becoming bad for rates), adversarial/spoofed headlines, or excessive turnover eroding gross alpha.
   - *Who notices:* Execution desk & risk/compliance monitors via realized slippage, turnover breaches, rolling IC decay, and drawdown alerts.
   - *What happens then:* Automated exposure kill-switch flattens the book, trading reverts to a low-turnover baseline, and compliance audits recent headline attributions before retraining.

---

## 6. Model Card & Academic Integrity
- **Model Card:** *Intended Use:* Research-only cross-sectional equity sentiment signal evaluation (not standalone live trading). *Data:* Financial PhraseBank, FiQA, US Equity News (`2017–2020`), `yfinance` OHLCV. *Metrics:* Macro-F1, Rank IC, Gross/Net Sharpe, DSR. *Limitations:* Small 0.5B zero-shot LLM evaluated on CPU; 30-ticker universe; no borrow/short-availability constraints modeled. *Ethical Considerations:* Potential sector bias and susceptibility to headline manipulation; requires human risk oversight.
- **Citations:** Malo et al. (2014) Financial PhraseBank; Maia et al. (2018) FiQA; Araci (2019) FinBERT; Loughran & McDonald (2011); López de Prado (2018) Purged Walk-Forward CV & DSR; HuggingFace `transformers`/`datasets`; `yfinance`.
- **AI Coding Assistant Disclosure:** An AI coding assistant (Antigravity) was used to scaffold the Python pipeline, debug Windows environment/path issues, implement the purged walk-forward backtester and Responsible-AI tests, and draft report structure; all code, experiment runs, and numerical results were verified directly on local outputs.

