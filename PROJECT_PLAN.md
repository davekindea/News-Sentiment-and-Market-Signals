# Project 5: News Sentiment and Market Signals — Project Plan

**Course:** Selected Topics in Artificial Intelligence (MSc) — AI in Financial Services  
**Project Group:** Group B — Representation and Markets  
**Selected Topic:** Project 5: News sentiment and market signals  
**Industry Precedent:** Bloomberg, quant funds  
**Target Models:** FinBERT vs. Zero-Shot LLM Sentiment → Long/Short Backtest with Transaction Costs  
**Datasets:** Financial PhraseBank, FiQA, Public Market Prices (e.g., Yahoo Finance / S&P 500 or Nasdaq equities + aligned news/headlines)  
**Key Metrics:** Macro-F1 (NLP), Information Coefficient / Rank IC (Signal), Sharpe Ratio after transaction costs & Deflated Sharpe (Portfolio)  
**Critical Requirement:** Report performance **after transaction costs**, using **purged walk-forward validation (Challenge C4)**.

---

## Step-by-Step Execution Plan (Aligned with Assignment Section 5 & Assessment Rubric)

### Step 1: Repository Setup, Problem Formulation & Industry Link (15% weight)
- Initialize reproducible Python project structure inside `News Sentiment and Market Signals/` (`src/`, `data/`, `notebooks/` or `scripts/`, `reports/`, `requirements.txt`, `README.md`) with fixed random seeds (`42`).
- Document the **Industry Precedent & Problem Link**:
  - Which of the **four jobs of finance** it serves (capital allocation / market pricing & investment management).
  - How **Bloomberg** (real-time news sentiment feeds / NLP scoring) and **quant funds** (alpha signal extraction from unstructured text) apply it in practice.
  - Diagnose the **dominant challenges (C1–C6)**:
    - **C4 (Low signal-to-noise — Primary):** Financial returns have low SNR; requires **purged walk-forward CV** (embargo/purge window to prevent overlapping-label leakage), **deflated Sharpe ratio**, and honest simple baselines.
    - **C2 (Drift and adversaries):** Market regimes, vocabulary, and news impact shift over time; crowded alpha decays as participants react to the same headlines.
    - **C3 (Delayed and biased labels):** News timestamps vs. market open/close alignment (look-ahead bias if after-hours news is traded at prior close); survivorship bias in stock universes.
    - **C1 (Imbalance and asymmetric costs):** Sentiment class imbalance (neutral dominates) and asymmetric trading costs / tail losses in long/short portfolios.
    - **C5 (Explainability) & C6 (Latency):** Token-level attribution for why a headline triggered a trade; inference latency when scoring news before alpha decays.

### Step 2: Data Acquisition & Leakage-Free Preprocessing Pipeline (Part of 20% weight)
- **NLP Sentiment Benchmarks:**
  - Load **Financial PhraseBank** (Malo et al., 2014) and **FiQA** sentiment dataset.
  - Apply stratified/temporal-aware splits with fixed seeds; verify class distribution and label schema alignment (`negative`, `neutral`, `positive`).
- **Market & News Signal Dataset:**
  - Collect timestamped public stock prices (OHLCV) via `yfinance` for a liquid equity universe (e.g., S&P 500 subset / Dow 30 / Nasdaq tech tickers) and align timestamped financial news headlines (e.g., public financial news datasets / RSS / Yahoo Finance news).
  - Enforce **strict timestamp alignment** (map post-close/weekend news to the next tradable market open/close return) to guarantee zero look-ahead bias.
  - Implement **Purged Walk-Forward Cross-Validation** (with purge + embargo periods around fold boundaries) for the signal and backtest evaluation.

### Step 3: Simple, Honest Baseline (Part of 20% weight)
- **Sentiment Baseline:**
  - Lexicon baseline (Loughran-McDonald financial sentiment dictionary) and/or **TF-IDF + Logistic Regression** (and optionally a tuned GBM on TF-IDF/metadata features).
  - Measure **Macro-F1** and per-class F1 on Financial PhraseBank and FiQA.
- **Market Signal & Portfolio Baseline:**
  - Convert baseline sentiment scores into daily/weekly cross-sectional signals (and compare against a simple price-momentum / equal-weight benchmark).
  - Run a **long/short quantile backtest** (long top sentiment quantile, short bottom quantile) **before and after realistic transaction costs** (e.g., 5–15 bps per side + slippage) using purged walk-forward folds.
  - Record baseline **Information Coefficient (IC / Rank IC)**, **gross Sharpe**, and **net Sharpe after costs**.

### Step 4: State-of-the-Art Models — FinBERT vs. Zero-Shot LLM (Part of 30% weight)
- **Model A — FinBERT (`ProsusAI/finbert` or fine-tuned FinBERT):**
  - Evaluate pretrained FinBERT (and/or fine-tuned on Financial PhraseBank/FiQA train split) to produce calibrated class probabilities and continuous polarity scores `P(pos) - P(neg)`.
- **Model B — Zero-Shot LLM Sentiment:**
  - Evaluate a zero-shot instruction-tuned LLM (e.g., local open-weights LLM via HuggingFace/Ollama or reproducible API prompt with structured JSON output + fixed temperature `0.0`) on the exact same test splits and market news universe.
- **Long/Short Market Backtest:**
  - Feed FinBERT and Zero-Shot LLM sentiment signals into the **identical** purged walk-forward long/short backtest engine.
  - Compare both against the simple baseline honestly (noting that an honest negative or marginal result after costs is valid if rigorously evaluated).

### Step 5: Evaluation, Ablations & Error Analysis (Part of 30% weight)
- **Quantitative Comparison:**
  - NLP: **Macro-F1**, confusion matrices across Financial PhraseBank & FiQA.
  - Signal & Portfolio: **IC / Rank IC**, **ICIR**, **Gross vs. Net Sharpe Ratio (after transaction costs)**, **Deflated Sharpe Ratio (DSR)**, max drawdown, and turnover.
- **Ablation Studies:**
  - Impact of transaction cost assumptions (0 bps, 5 bps, 10 bps, 20 bps).
  - Holding horizon & signal aggregation window (1-day, 3-day, 5-day; decay/EMA weighting).
  - Purge/embargo length sensitivity and regime/fold-by-fold stability.
- **Error Analysis:**
  - Inspect misclassified headlines (e.g., negation, mixed guidance *"beat EPS but lowered outlook"*, sarcasm, domain jargon) and periods where high sentiment accuracy still yields negative net IC/Sharpe (stale news, priced-in expectations, high turnover).

### Step 6: Responsible-AI Check (15% weight)
- **Explainability:** Token-level attribution (SHAP / Integrated Gradients on FinBERT + rationales/confidence checks on LLM) to verify the model relies on genuine financial cues rather than ticker names or spurious tokens.
- **Robustness & Bias Checks:**
  - Perturbation/adversarial tests (negation flipping, numerical magnitude changes, paraphrasing, headline truncation).
  - Entity/sector bias check (does the model assign systematically higher/lower sentiment to certain tickers or sectors?).
- **Failure-Mode Governance Analysis (Required question):**
  - *How could this model fail?* (Regime shift, sarcasm/nuance misread, adversarial/fake news injection, alpha decay & excessive turnover erasing gross edge).
  - *Who would notice?* (Portfolio managers, risk/compliance officers, execution desk via slippage/drawdown alerts).
  - *What happens then?* (Kill-switch / exposure cap, fallback to baseline, model retraining / drift audit).

### Step 7: Final Deliverables — Repository, 4-Page Report, Model Card & 5-Minute Demo (20% weight)
- **Reproducible Repository:** Clean scripts, `README.md` with exact setup and run commands, fixed random seeds, and citations for all datasets/models/libraries.
- **4-Page Report + Model Card:** Concise IEEE/academic-style report covering problem & industry link, data & baseline, FinBERT vs. Zero-Shot LLM & purged walk-forward backtest, ablations & error analysis, Responsible-AI check, **Model Card** (intended use, data, metrics, limitations, ethical considerations), and AI-assistant disclosure per academic integrity rules.
- **5-Minute Live Demo:** Interactive walkthrough (e.g., CLI/Streamlit or notebook demo) showing headline scoring (Baseline vs. FinBERT vs. Zero-Shot LLM), token attribution, and purged walk-forward backtest metrics before vs. after costs.

