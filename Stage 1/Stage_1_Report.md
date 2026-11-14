# Stage 1 — Understand the Problem and Review Research
**AI-Assisted Portfolio Selection: From Predictions to Investment Decisions**
*Computational Finance — Group Assessment*

---

## 1. The Financial Problem

Investment management requires answering two fundamental questions simultaneously: **which assets to hold**, and **how much to allocate to each**. These decisions are inseparable — selecting the wrong weights for the right assets, or the right weights for the wrong assets, both lead to suboptimal outcomes.

Traditional portfolio construction methods rely on **historical returns, volatility, and correlations** to guide allocation decisions. The most widely used framework — Mean-Variance Optimization (Markowitz, 1952) — seeks to identify the combination of asset weights that maximises expected return for a given level of risk, or equivalently, minimises risk for a desired return level. However, this framework is limited by a fundamental weakness: it assumes that **historical return estimates are reliable proxies for future returns**. In practice, expected returns are extremely difficult to estimate accurately from historical data alone, and small estimation errors are amplified by the optimizer into highly unstable and poorly performing portfolio weights — a problem extensively documented by DeMiguel, Garlappi & Uppal (2009).

This creates the central financial problem our investigation addresses:

> **If the accuracy of return expectations directly determines the quality of portfolio weights, can Artificial Intelligence — specifically a neural network trained on historical market data — produce better return estimates than historical averages, and thereby lead to superior portfolio allocation decisions?**

Our investigation focuses on a universe of **10 Indian equities listed on the National Stock Exchange (NSE)**, selected from diverse sectors to ensure meaningful diversification:

| # | Stock | Sector |
|---|---|---|
| 1 | Federal Bank (FEDERALBNK) | Banking & Financial Services |
| 2 | Mphasis (MPHASIS) | Information Technology |
| 3 | IPCA Laboratories (IPCALAB) | Pharmaceuticals |
| 4 | Marico (MARICO) | FMCG / Consumer Goods |
| 5 | Ashok Leyland (ASHOKLEY) | Automobiles |
| 6 | Cummins India (CUMMINSIND) | Industrial Machinery |
| 7 | Voltas (VOLTAS) | Consumer Durables / Engineering |
| 8 | Tata Communications (TATACOMM) | Telecommunications |
| 9 | PI Industries (PIIND) | Agrochemicals |
| 10 | Indian Hotels (INDHOTEL) | Hospitality |

The portfolio construction question — how much to invest in each of these ten stocks each week — is at the heart of this assessment.

---

## 2. Importance of Expected Returns, Risk, and Diversification

Three financial concepts underpin every portfolio decision:

**Expected Return** is the anticipated gain from holding an asset over an investment period. It drives the "reward" side of the return-risk trade-off. In traditional approaches, expected return is estimated using historical weekly averages. In our AI-assisted approach, it will be estimated using a neural network trained on recent market signals.

**Risk (Volatility)** measures how widely an asset's returns fluctuate. High volatility implies greater uncertainty — the actual return may deviate substantially from what was expected. Portfolio risk is not simply the average of individual stock risks; it also depends on how stocks move relative to each other (covariance). A portfolio of highly correlated stocks offers little protection against broad market movements.

**Diversification** is the practice of combining assets whose returns do not move in perfect unison. When assets are imperfectly correlated, their individual fluctuations partially offset each other, reducing overall portfolio volatility without necessarily sacrificing expected return. Markowitz (1952) formalised this insight through the covariance matrix, showing mathematically why the composition of a portfolio — not just its individual assets — determines its risk profile.

These three concepts form the backbone of Mean-Variance Optimization, which will be used throughout this investigation as the common portfolio construction framework across all strategies.

---

## 3. Research Paper Review — Fischer & Krauss (2018)

> Fischer, T. & Krauss, C. (2018). *Deep learning with long short-term memory networks for financial market predictions.* European Journal of Operational Research, 270(2), 654–669.

### 3.1 Financial Problem Addressed

Fischer and Krauss investigate whether **deep learning — specifically Long Short-Term Memory (LSTM) networks** — can predict the directional movement of individual stock returns more accurately than traditional machine learning classifiers. The underlying financial motivation is the same as ours: if a model can anticipate which stocks are likely to perform well, that information can be translated into profitable portfolio decisions.

The paper focuses on the **S&P 500** stock universe (1992–2015), predicting daily up-or-down movements for each constituent stock and constructing a long-short trading portfolio based on those predictions.

### 3.2 Computational Methodology

**Architecture — LSTM Networks:**
LSTM is a specialised form of Recurrent Neural Network (RNN) designed to retain information across time steps. Unlike standard feedforward networks that treat each input independently, LSTMs maintain an internal memory cell that captures sequential dependencies — making them particularly suited to financial time-series data, where the recent history of prices may carry predictive information about the near future.

**Task:** Binary classification — predict whether each stock will generate a positive or negative return on the following day.

**Benchmarks compared:**
- Random Forest (RAF)
- Standard Deep Neural Network (feedforward DNN)
- Logistic Regression (LOG)

**Data split:** Strict chronological separation — training data precedes validation, which precedes testing. No future information leaks into earlier periods.

**Portfolio construction:** At each prediction date, the model ranks stocks by predicted probability of a positive return. It takes a long position in the top-ranked stocks and a short position in the bottom-ranked stocks.

### 3.3 Main Findings

1. **LSTM outperformed all three benchmarks** in terms of prediction accuracy and portfolio profitability, confirming that sequential memory provides meaningful advantages in financial forecasting.

2. **Strong financial returns (pre-2010):** The LSTM strategy generated an average daily return of 0.46% and an annualised Sharpe ratio of 5.8 — extraordinary by any standard.

3. **Performance degraded post-2010:** After 2010, excess returns fell sharply and approached zero after transaction costs. The authors attribute this to increased market efficiency — as algorithmic trading proliferated, the short-term statistical patterns the LSTM had learned were gradually arbitraged away.

4. **Source of profitability identified:** By examining which stocks the LSTM selected most frequently, Fischer and Krauss found that the network was implicitly exploiting a **short-term reversal effect** — stocks that had recently fallen tended to bounce back. This allowed the authors to partially replicate LSTM performance using a simple rules-based strategy.

5. **Low systematic risk exposure:** The LSTM portfolio did not simply load on known market risk factors (Fama-French), suggesting it captured genuine predictive signals beyond standard risk premia.

### 3.4 Limitations

- The study predicts **direction only** (up or down), not the magnitude of returns. For portfolio optimisation, knowing *how much* a stock is expected to return is more informative than knowing only the direction.
- Results are based on **U.S. daily data** — generalisability to weekly Indian equity data remains an open question.
- The edge eroded substantially after 2010, raising the question of whether the learned patterns will persist in contemporary markets.
- LSTMs are computationally expensive and sensitive to hyperparameter choices.
- **Short selling** is assumed in the trading strategy, which is restricted in our assessment.

### 3.5 Relevance to Our Investigation

| Idea from Fischer & Krauss | How We Apply It |
|---|---|
| Neural networks can learn predictive patterns from financial time-series | Validates our use of a neural network for weekly return prediction |
| Strict chronological train/validation/test split prevents data leakage | We adopt the same structure: training (2017–2022), validation (2023–2024), testing (Jan 2025–Sep 2026) |
| Directional accuracy as an optional evaluation metric | We will evaluate directional accuracy alongside MAE and RMSE |
| Short-term market signals carry predictive information | Motivates our choice of recent weekly return, 4-week return, and volatility as input features |
| Performance must be evaluated on out-of-sample data with realistic constraints | Our backtesting uses only previously unseen data; short selling is excluded |

> **Key adaptation:** Unlike Fischer & Krauss, we use a **feedforward neural network** (simpler architecture, appropriate for our weekly prediction task) and frame the problem as **regression** (predicting return magnitude), not classification. This is because our portfolio optimizer requires numerical return estimates, not binary directional signals.

---

## 4. Neural Networks for Estimating Future Stock Returns

A neural network is a computational model loosely inspired by biological neural systems. It consists of interconnected layers of processing units (neurons), where each layer transforms its inputs through a weighted sum followed by a non-linear activation function.

**How it learns:** During training, the network is shown many historical examples — input features (e.g., last week's return, 4-week cumulative return, recent volatility) paired with the actual return that followed. It adjusts its internal weights iteratively to minimise the prediction error (measured by Mean Squared Error) between its output and the true return.

**Why it is suitable for return prediction:**
- It can capture **non-linear relationships** between input features and future returns that linear regression cannot model
- It generalises from historical patterns to unseen future observations, provided it is properly regularised to avoid overfitting
- Multiple stocks can share a common model, allowing the network to learn cross-sectional patterns

**In our implementation:**
- **Inputs:** Most recent weekly return, 4-week cumulative return, 8-week historical volatility (required); Nifty 50 weekly return and trading volume (optional)
- **Output:** Predicted return for the following week (a continuous numerical value)
- **Architecture:** Feedforward neural network with one or two hidden layers
- **Training:** Minimise Mean Squared Error (MSE) loss using the Adam optimiser; apply dropout regularisation to reduce overfitting

---

## 5. Research Question, Proposed Methodology, and Computational Challenges

### 5.1 Research Question

> **Does an AI-assisted portfolio — constructed using neural network return predictions combined with Mean-Variance Optimization — deliver better risk-adjusted investment performance on Indian NSE equities than traditional portfolio strategies, including an equal-weight benchmark, a traditional historical-MVO portfolio, and an inverse market-capitalisation weighted portfolio?**

The inverse market-cap weighted portfolio is included as an additional benchmark. It allocates more weight to smaller-capitalisation stocks (which may carry higher return potential) and less to larger-cap stocks, providing a contrast to both equal weighting and pure optimisation.

### 5.2 Proposed Methodology

```
Stage 2  →  Collect weekly price data (2017–Sep 2026) for 10 NSE stocks
             Calculate features: weekly return, 4-week return, 8-week volatility
             Add optional features: Nifty 50 return, trading volume
             Split: Train (2017–2022) | Validate (2023–2024) | Test (2025–2026)

Stage 3  →  Implement three benchmark portfolios:
             (a) Equal-Weight (1/N)
             (b) Traditional MVO using historical return estimates
             (c) Inverse Market-Cap Weighted (additional benchmark)

Stage 4  →  Train feedforward neural network on training data
             Tune hyperparameters using validation data
             Evaluate: MAE, RMSE, directional accuracy vs. historical average benchmark

Stage 5  →  Replace historical return estimates in MVO with neural network predictions
             Apply same constraints: weights sum to 100%, no short selling, max 30% per stock
             Produce AI-assisted portfolio weights each week

Stage 6  →  Backtest all four portfolios across the testing period (Jan 2025–Sep 2026)
             Compare: Cumulative return, volatility, Sharpe ratio, max drawdown
             Interpret: Does AI improve portfolio selection for Indian equities?
```

### 5.3 Key Computational Challenges

| Challenge | Description | How We Plan to Address It |
|---|---|---|
| **Data leakage** | Using future information to make past predictions invalidates the backtest | Strict chronological split; features computed only from past observations |
| **Overfitting** | Neural network memorises training data, performs poorly on new data | Dropout regularisation; early stopping on validation loss |
| **Estimation error in covariance** | Covariance matrix estimated from limited data may be noisy | Use rolling 52-week window; consider shrinkage if needed |
| **Noisy financial data** | Weekly returns are highly unpredictable with low signal-to-noise ratio | Regularisation; compare carefully against simple benchmarks |
| **Numerical optimisation** | MVO may produce extreme weights without constraints | Enforce: sum-to-one, no short selling, max 30% per stock |
| **Market regime changes** | Patterns learned before 2022 may not hold post-2025 | Evaluate performance across sub-periods in the testing phase |

---

## 6. Summary

This investigation addresses the question of whether neural networks can improve portfolio selection decisions for Indian equities. Informed by Fischer & Krauss (2018) — which demonstrates that deep learning can extract meaningful predictive signals from financial time-series — we propose a feedforward neural network trained to predict weekly stock returns. These predictions will replace historical averages as inputs to Mean-Variance Optimization, keeping the risk estimation framework consistent with the traditional benchmark.

Performance will be evaluated across four portfolio strategies using out-of-sample data from January 2025 to September 2026, using cumulative return, volatility, Sharpe ratio, and maximum drawdown as performance measures. The goal is not simply to show that AI produces higher returns, but to rigorously investigate whether AI-based return predictions translate into genuinely better risk-adjusted investment outcomes.

---

*References:*
- *Fischer, T. & Krauss, C. (2018). Deep learning with long short-term memory networks for financial market predictions. European Journal of Operational Research, 270(2), 654–669.*
- *Markowitz, H. (1952). Portfolio Selection. The Journal of Finance, 7(1), 77–91.*
- *DeMiguel, V., Garlappi, L. & Uppal, R. (2009). Optimal versus naive diversification. The Review of Financial Studies, 22(5), 1915–1953.*
- *Gu, S., Kelly, B. & Xiu, D. (2020). Empirical asset pricing via machine learning. The Review of Financial Studies, 33(5), 2223–2273.*
