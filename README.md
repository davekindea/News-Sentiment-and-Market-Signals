# News Sentiment and Market Signals

**Course:** Selected Topics in Artificial Intelligence (MSc) — AI in Financial Services  
**Project:** Project 5 (Group B: Representation and Markets)  
**Instructor:** Natnael Argaw (PhD), School of Information Technology and Engineering, Addis Ababa University  

---

## 1. Problem & Industry Precedent
* **Industry Precedent:** **Bloomberg** (real-time financial news sentiment feeds and terminal analytics) and **quantitative hedge funds** (systematic alpha extraction from unstructured news and earnings commentary).
* **Financial Job Served:** Asset pricing, capital allocation, and active portfolio management — converting unstructured text into tradable cross-sectional return signals.
* **Key Challenges Addressed (C1–C6):**
  * **C4 — Low signal-to-noise (Primary):** Daily equity returns are dominated by noise; spurious backtest alpha is mitigated using **purged walk-forward cross-validation**, **deflated Sharpe ratio (DSR)**, and honest simple baselines.
  * **C1 — Imbalance & asymmetric costs:** Neutral headlines dominate financial news, and portfolio turnover incurs asymmetric transaction costs and tail drawdowns.
  * **C2 — Drift & adversaries:** Financial vocabulary, macro regimes, and market reactions shift over time; crowded signals decay.
  * **C3 — Delayed & biased labels:** After-hours news must be aligned strictly to the next tradable market open/close to prevent look-ahead bias.
  * **C5 — Explainability & fairness:** Token-level attribution (SHAP / Integrated Gradients) verifies that signals rely on financial fundamentals rather than ticker identity.
  * **C6 — Latency & scale:** High-turnover news signals decay rapidly; inference latency directly affects realizable alpha.

See [`docs/PROBLEM_AND_INDUSTRY_LINK.md`](docs/PROBLEM_AND_INDUSTRY_LINK.md) for the full Step 1 formulation.

---

## 2. Project Structure
```text
News Sentiment and Market Signals/
├── PROJECT_PLAN.md                  # 7-step execution roadmap
├── README.md                        # Setup, reproducibility, and run guide
├── requirements.txt                 # Python dependencies
├── docs/
│   └── PROBLEM_AND_INDUSTRY_LINK.md # Step 1: Industry precedent & C1-C6 diagnosis
├── data/
│   ├── raw/                         # Cached Financial PhraseBank, FiQA, prices & news
│   └── processed/                   # Clean aligned datasets & walk-forward folds
├── src/
│   ├── config.py                    # Central config & fixed random seed (42)
│   ├── data_pipeline.py             # Leakage-free data loading & timestamp alignment
│   ├── validation.py                # Purged walk-forward CV & Deflated Sharpe Ratio
│   ├── baseline.py                  # Loughran-McDonald lexicon & TF-IDF + Logistic Regression
│   ├── finbert_model.py             # ProsusAI/finbert inference & calibration
│   ├── zeroshot_llm.py              # Zero-shot LLM sentiment scorer (temperature=0.0)
│   ├── backtest.py                  # Long/short quantile backtester with transaction costs
│   └── responsible_ai.py            # Token attribution, negation/bias tests, failure modes
├── scripts/
│   └── run_pipeline.py              # End-to-end reproducible experiment runner
└── results/
    ├── metrics/                     # CSV/JSON evaluation tables
    └── figures/                     # Equity curves, IC plots, confusion matrices, SHAP
```

---

## 3. Setup & Reproducibility

### Create and activate the virtual environment
> **Windows note:** Because `torch` contains deep header paths, create the virtual environment in a short path outside OneDrive (to avoid Windows 260-char `MAX_PATH` limits and OneDrive sync bloat):
```powershell
python -m venv "$env:USERPROFILE\.venvs\nsms"
& "$env:USERPROFILE\.venvs\nsms\Scripts\Activate.ps1"
cd "News Sentiment and Market Signals"
pip install -r requirements.txt
```

### Run the End-to-End Experiment Pipeline
```powershell
python scripts/run_pipeline.py
```

### Generate Explainability & Model Comparison Visuals
```powershell
python scripts/generate_explainability_visuals.py
```

### Report & Model Card
See [`reports/PROJECT_REPORT.pdf`](reports/PROJECT_REPORT.pdf) (and [`reports/PROJECT_REPORT.md`](reports/PROJECT_REPORT.md)) for the full report, empirical tables, Responsible-AI audit, and Model Card.

### Fixed Random Seeds
All experiments fix `seed=42` across `random`, `numpy`, and `torch` via [`set_global_seed`](src/config.py).

---

## 4. Citations & References
* Malo, P., Sinha, A., Korhonen, P., Wallenius, J., & Takala, P. (2014). *Good debt or bad debt: Detecting semantic orientations in economic texts.* JASIST. (Financial PhraseBank)
* Maia, M., Handschuh, S., Freitas, A., Davis, B., McDermott, R., Zarrouk, M., & Balahur, A. (2018). *WWW'18 Open Challenge: Financial Opinion Mining and Question Answering.* (FiQA)
* Araci, D. (2019). *FinBERT: Financial Sentiment Analysis with Pre-trained Language Models.* arXiv:1908.10063.
* López de Prado, M. (2018). *Advances in Financial Machine Learning.* Wiley. (Purged walk-forward CV, Deflated Sharpe Ratio)
* Loughran, T., & McDonald, B. (2011). *When is a liability not a liability? Textual analysis, dictionaries, and 10-Ks.* Journal of Finance.

