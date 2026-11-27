# Step 1: Problem Formulation, Industry Precedent & Challenges (C1–C6)

## 1. Which of the Four Jobs of Finance This Serves
In modern financial systems, AI serves four core jobs: (1) risk & credit allocation, (2) fraud/crime detection, (3) **capital allocation, price discovery & asset management**, and (4) customer service & operations.

**News Sentiment and Market Signals** directly serves **price discovery and active capital allocation**. Financial markets incorporate public information continuously; unstructured text (breaking headlines, earnings releases, analyst commentary, macro announcements) contains tone and forward-looking expectations before or alongside structured fundamentals. Converting text into a calibrated cross-sectional signal allows portfolio managers to tilt capital toward undervalued positive-surprise firms (long) and away from deteriorating firms (short).

---

## 2. Industry Precedent
* **Bloomberg (Bloomberg News Sentiment / RavenPack-style Feeds):** Bloomberg parses millions of financial articles and press releases daily, attaching entity-level sentiment polarity and relevance/novelty scores with millisecond timestamps so institutional desks can filter news shocks and feed quantitative factor models.
* **Quantitative Hedge Funds (e.g., Two Sigma, Man AHL, D.E. Shaw):** Quant funds combine NLP sentiment factors with traditional price/fundamental factors in market-neutral long/short equity books. Crucially, quant funds treat NLP accuracy (F1) only as an intermediate diagnostic — what determines production viability is **cross-sectional Information Coefficient (IC)** and **Sharpe ratio net of transaction costs and market impact** under strict out-of-sample validation.

---

## 3. Diagnosis of the Six Challenges (C1–C6)

| Code | Challenge | Relevance to News Sentiment & Market Signals | Concrete Design Response in This Project |
| :--- | :--- | :--- | :--- |
| **C4** | **Low signal-to-noise (DOMINANT)** | Daily stock returns are mostly noise; backtests easily overfit hyperparameters, thresholds, or look-ahead leakage, inflating apparent Sharpe ratios. | **Purged Walk-Forward Cross-Validation** (with `purge_days=5` and `embargo_days=5`), **Deflated Sharpe Ratio (DSR)** adjusting for multiple testing, and **honest simple baselines** (TF-IDF + Logistic Regression & Loughran-McDonald lexicon). |
| **C1** | **Imbalance & asymmetric costs** | Financial news is heavily skewed toward `neutral` headlines; simultaneously, high-turnover trading creates asymmetric slippage/commission drag that wipes out weak sentiment alpha. | Evaluate NLP with **Macro-F1** (not accuracy alone); evaluate trading **after explicit transaction costs** across a sensitivity grid (`0, 5, 10, 20 bps` per side) and report turnover. |
| **C2** | **Drift & adversaries** | Macro regimes (rate hikes vs. bull markets) shift how headlines move prices; once a sentiment signal becomes crowded, alpha decays rapidly; fake/manipulative headlines pose adversarial risk. | Fold-by-fold walk-forward stability analysis across time regimes; robustness perturbation tests (negation, entity swap). |
| **C3** | **Delayed & biased labels** | News released after 16:00 ET cannot be traded at that day's close; matching post-close headlines to same-day close-to-close returns creates severe look-ahead leakage. | **Strict market-calendar timestamp alignment**: post-close/weekend news maps strictly to the *next* tradable session (`open-to-close` or `next close-to-close` forward return). |
| **C5** | **Explainability & fairness** | Portfolio managers and compliance require auditability for why a model went long/short on a stock, and whether the model harbors systematic bias toward mega-cap tech or specific tickers. | Token-level attribution (**SHAP / Integrated Gradients** on FinBERT; structured rationale checks on Zero-Shot LLM) and cross-ticker sentiment bias audit. |
| **C6** | **Latency, scale & privacy** | Alpha from breaking news decays within minutes to hours; heavy LLMs have high inference latency and API/compute costs compared to distilled encoders or linear baselines. | Benchmark inference latency (ms/headline) alongside Macro-F1 and net Sharpe across TF-IDF, FinBERT, and Zero-Shot LLM. |

