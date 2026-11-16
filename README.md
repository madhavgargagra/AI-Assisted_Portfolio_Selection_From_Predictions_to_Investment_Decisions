# AI-Assisted Portfolio Selection: From Predictions to Investment Decisions
**Computational Finance — Comprehensive Group Assessment Project**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](https://pytorch.org/)
[![Optimization](https://img.shields.io/badge/Optimizer-SciPy%20SLSQP-green.svg)](https://scipy.org/)
[![Market](https://img.shields.io/badge/Market-NSE%20India%20(Nifty%2050)-orange.svg)](https://www.nseindia.com/)
[![License](https://img.shields.io/badge/Status-Complete%20(Stages%201--6)-brightgreen.svg)]()

---

## 1. Executive Summary & Research Question

Can machine learning return predictions genuinely improve financial portfolio decisions, or do real-world transaction costs, concentration risks, and covariance structures negate forecasting advantages?

This repository contains the complete, reproducible 6-stage quantitative computational finance project investigating whether integrating deep neural network predictions into the **Markowitz Mean-Variance Optimization (MVO)** framework produces superior risk-adjusted performance on 10 equities from the National Stock Exchange of India (NSE) across a 10-year timeline (2017–2026).

### Definitive Research Findings (96-Week Out-of-Sample Test Period: Jan 2025 – Nov 2026):
- **AI-Assisted MVO (Max Sharpe)** generated **+54.54% cumulative return** (**26.59% CAGR**), more than doubling Traditional MVO (**+26.78%**, 13.72% CAGR) and outperforming the benchmark Nifty 50 index (**+7.31%**, 3.90% CAGR) by over 7x.
- **Superior Risk-Adjusted Quality:** AI-MVO realized a **Sharpe Ratio of 1.210** (nearly 3x Traditional MVO's 0.429), a **Sortino Ratio of 1.216** (vs. 0.425), and a lower maximum drawdown (**-10.34%** vs. -15.54%).
- **Transaction Friction Resilience:** After deducting institutional transaction costs and slippage of **15 basis points (0.15%)** per weekly trade across 45.9% average turnover, AI-MVO retained a **Net CAGR of 22.10%** and **Net Sharpe of 0.939** (vs. 12.95% Net CAGR and 0.383 Net Sharpe for Traditional MVO).

---

## 2. Project Architecture & 6-Stage Methodology

```
┌────────────────────────────────────────────────────────────────────────────────────────────────┐
│                              END-TO-END RESEARCH PIPELINE                                     │
├────────────────┬────────────────┬────────────────┬────────────────┬───────────────┬────────────┤
│    STAGE 1     │    STAGE 2     │    STAGE 3     │    STAGE 4     │    STAGE 5    │  STAGE 6   │
│  Problem &     │ Data Engine &  │  Traditional   │  PyTorch Deep  │  AI Portfolio │ Backtest & │
│ Asset Universe │ Feature Engg.  │ MVO Benchmarks │ Neural Network │  Construction │ Stress-Test│
└────────────────┴────────────────┴────────────────┴────────────────┴───────────────┴────────────┘
```

### Stage 1 — Problem Definition & Universe Selection
- **Objective:** Establish institutional investment mandate, mathematical problem statements, and real-world portfolio constraints.
- **Asset Universe:** 10 highly liquid NSE equities spanning 8 macroeconomic sectors:
  - Banking & Financials: `FEDERALBNK.NS`
  - Information Technology: `MPHASIS.NS`
  - Pharmaceuticals: `IPCALAB.NS`
  - FMCG / Staples: `MARICO.NS`
  - Automobiles: `ASHOKLEY.NS`
  - Capital Goods: `CUMMINSIND.NS`
  - Consumer Durables: `VOLTAS.NS`
  - Telecommunications: `TATACOMM.NS`
  - Agrochemicals: `PIIND.NS`
  - Hospitality & Services: `INDHOTEL.NS`
  - Market Benchmark: `^NSEI` (Nifty 50 Index)
- **Institutional Portfolio Constraints:**
  1. Full Investment (Budget): $\sum_{i=1}^{10} w_i = 1.0$
  2. Long-Only (No Short Selling): $w_i \ge 0 \quad \forall i$
  3. Single-Stock Concentration Limit: $w_i \le 0.30 \quad \forall i$
  4. Risk-Free Baseline: $R_f = 6.50\%$ annualized ($0.125\%$ weekly)

### Stage 2 — Data Engineering & Feature Pipeline
- **Dataset:** 528 weekly trading bars per ticker (Jan 2017 – Nov 2026) harvested via `yfinance`.
- **Temporal Barrier (Walk-Forward Split):**
  - **In-Sample Training Split:** 2017–2022 (313 weeks / 3,130 asset-rows) — Used for model training and historical estimation.
  - **Validation Split:** 2023–2024 (105 weeks / 1,050 asset-rows) — Used for hyperparameter tuning and early stopping.
  - **Out-of-Sample Testing Split:** 2025–2026 (96 weeks / 960 asset-rows) — Held strictly untouched for out-of-sample backtesting.
- **Engineered Feature Set (Z-score standardized strictly using training statistics):**
  1. `ret_1w`: 1-week past return (short-term momentum)
  2. `ret_4w`: 4-week cumulative return (monthly momentum)
  3. `vol_8w`: 8-week rolling return standard deviation (volatility regime)
  4. `nifty_ret_1w`: 1-week Nifty 50 benchmark return (systematic macro context)
  5. `log_volume`: Log-transformed weekly trading volume (liquidity proxy)
  - **Supervised Target:** `target_next_week_ret` = $\frac{P_{i, t+1} - P_{i, t}}{P_{i, t}}$

### Stage 3 — Traditional Portfolio Models & Benchmarks
- **Solvers & Formulations:**
  1. **Naive Equal-Weight ($1/N$):** $w_i = 0.10$ fixed across all assets.
  2. **Inverse Market-Cap:** $w_i \propto \frac{1}{\text{MCap}_i}$ (size-based heuristic).
  3. **Traditional MVO (Min Variance):** $\min_{\mathbf{w}} \mathbf{w}^T \mathbf{\Sigma} \mathbf{w}$.
  4. **Traditional MVO (Max Sharpe):** $\max_{\mathbf{w}} \frac{\mathbf{w}^T \boldsymbol{\mu}_{\text{hist}} - R_f}{\sqrt{\mathbf{w}^T \mathbf{\Sigma} \mathbf{w}}}$.
  5. **Quadratic Utility:** $\max_{\mathbf{w}} \mathbf{w}^T \boldsymbol{\mu}_{\text{hist}} - \frac{\lambda}{2} \mathbf{w}^T \mathbf{\Sigma} \mathbf{w}$ for $\lambda \in \{2.0, 5.0, 10.0\}$.
- **In-Sample Results (2017–2022):**
  - Equal-Weight $1/N$: Return: 23.15%, Vol: 19.88%, Sharpe: 0.837
  - Inverse Market-Cap: Return: 23.59%, Vol: 19.52%, Sharpe: 0.875
  - Traditional MVO Min Variance: Return: 22.19%, Vol: 16.75%, Sharpe: 0.937
  - Traditional MVO Max Sharpe: Return: 27.38%, Vol: 19.32%, Sharpe: 1.080

### Stage 4 — PyTorch Deep Neural Network Architecture
- **Architecture:** Feedforward Multi-Layer Perceptron (PyTorch CPU/GPU compatible):
  - Input Layer: 5 normalized features
  - Hidden Layer 1: 64 neurons, ReLU, Batch Normalization, Dropout (30%)
  - Hidden Layer 2: 32 neurons, ReLU, Batch Normalization, Dropout (20%)
  - Hidden Layer 3: 16 neurons, ReLU
  - Output Layer: 1 neuron (linear scalar forward return prediction)
- **Training Regularization:** Adam optimizer, MSE loss, Weight Decay $1 \times 10^{-4}$, Learning Rate $1 \times 10^{-3}$ with ReduceLROnPlateau, Early Stopping (patience = 20 epochs).
- **Model Checkpoint:** Best validation loss achieved at epoch 66 (`nn_model.pt`, 3,201 parameters).
- **Predictive Quality:**
  - Test MAE: 3.052% (vs. Naive 52-wk baseline: 3.071%)
  - Test RMSE: 4.106% (vs. Naive 52-wk baseline: 4.139%)
  - Test Directional Accuracy: 52.6%
  - Test Information Coefficient (Rank IC): **+0.1185**
  - Standalone Top-3 AI Conviction Sharpe on Test: **1.469** (vs. 0.191 for $1/N$)

### Stage 5 — AI-Assisted Portfolio Construction
- **Core Concept:** Replace backward-looking historical sample means $\boldsymbol{\mu}_{\text{hist}}$ with neural network predictions $\hat{\boldsymbol{\mu}}_{\text{NN}}$ inside the Markowitz optimization engine, holding risk parameters, constraints, and covariance matrix $\mathbf{\Sigma}$ identical to Stage 3.
- **Key Empirical Shift:**
  - Expected Sharpe Ratio increased from **1.080** (Traditional MVO) to **1.361** (AI-MVO) — a **+26.0% efficiency gain**.
  - Frontier shift: The AI Efficient Frontier expands upward and leftward, delivering higher expected return (29.46% vs 27.38%) at lower expected volatility (16.87% vs 19.32%).
- **Weekly Dynamic Rebalancing Engine:** Computes optimal allocations $w_t^*$ for all 96 out-of-sample weeks using expanding/rolling sample covariance and forward AI predictions.

### Stage 6 — Comprehensive Out-of-Sample Backtesting Suite
- **Strict Walk-Forward Protocol:** Portfolio weights decided at Friday close $t$ using information $\le t$ are applied strictly to realized returns across week $t+1$. Zero look-ahead bias.
- **7 Backtested Strategies:** Benchmark Nifty 50, Equal-Weight $1/N$, Inverse Market-Cap, Traditional MVO Max Sharpe, AI-Assisted MVO Max Sharpe, AI-Assisted MVO Utility $\lambda=2$, AI Rules-Based Top-3 Picks.
- **Institutional Realism:** Incorporates 15 bps (0.15%) round-trip institutional transaction fees and slippage on weekly rebalancing turnover.
- **Stress-Testing Regimes:** Evaluated across three distinct macroeconomic market phases (H1 2025 Correction, H2 2025 Consolidation, 2026 Dispersion).

---

## 3. Master Performance Scorecard (96 Out-of-Sample Weeks)

### Realized Gross Performance (Jan 2025 – Nov 2026)

| Strategy | Framework | Cumulative Return (%) | CAGR (%) | Realized Volatility (%) | Sharpe Ratio ($R_f=6.5\%$) | Sortino Ratio | Max Drawdown (%) | Calmar Ratio | Worst Week (%) | Win Rate (%) | Final Wealth (Rs. 10L Start) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **Nifty 50 Benchmark** | Market Passive | +7.31% | 3.90% | 14.27% | -0.183 | -0.208 | -14.84% | 0.26 | -5.31% | 47.9% | Rs. 10,73,098 |
| **Equal-Weight (1/N)** | Naive Heuristic | +16.50% | 8.62% | 15.76% | +0.135 | +0.130 | -11.57% | 0.75 | -6.28% | 55.2% | Rs. 11,64,994 |
| **Inverse Market-Cap** | Size Heuristic | +14.83% | 7.78% | 15.70% | +0.081 | +0.080 | -12.22% | 0.64 | -6.18% | 56.3% | Rs. 11,48,270 |
| **Traditional MVO (Max Sharpe)** | Classical Markowitz | +26.78% | 13.72% | 16.82% | +0.429 | +0.425 | -15.54% | 0.88 | -7.51% | 58.3% | Rs. 12,67,819 |
| **AI-Assisted MVO (Max Sharpe)** | **AI-Enhanced MVO** | **+54.54%** | **26.59%** | **16.60%** | **+1.210** | **+1.216** | **-10.34%** | **2.57** | **-5.89%** | **62.5%** | **Rs. 15,45,443** |
| **AI-Assisted MVO (Utility $\lambda=2$)** | Aggressive AI MVO | **+70.44%** | **33.48%** | 18.69% | **+1.444** | **+1.653** | -12.63% | **2.65** | -5.40% | 56.3% | **Rs. 17,04,363** |
| **AI Rules-Based Top-3 Picks** | High-Conviction AI | **+90.54%** | **41.79%** | 20.88% | **+1.690** | **+1.994** | -12.27% | **3.40** | -5.94% | 59.4% | **Rs. 19,05,383** |

---

### Net Performance After Institutional Frictions (15 bps / 0.15% per trade)

| Strategy | Avg Weekly Turnover (%) | Annualized Turnover (%) | Gross CAGR (%) | Net CAGR (%) | Gross Sharpe | Net Sharpe | Gross Final Wealth | Net Final Wealth (INR) | Net Excess Wealth vs. Trad MVO |
|---|---|---|---|---|---|---|---|---|---|
| **Equal-Weight (1/N)** | **0.00%** | 0.0% | 8.62% | 8.53% | 0.135 | 0.129 | Rs. 11,64,994 | Rs. 11,63,213 | -Rs. 88,882 |
| **Inverse Market-Cap** | **0.00%** | 0.0% | 7.78% | 7.69% | 0.081 | 0.076 | Rs. 11,48,270 | Rs. 11,46,508 | -Rs. 1,05,587 |
| **Traditional MVO (Max Sharpe)** | 7.71% | 400.8% | 13.72% | 12.95% | 0.429 | 0.383 | Rs. 12,67,819 | Rs. 12,52,095 | Baseline |
| **AI-Assisted MVO (Max Sharpe)** | 45.90% | 2,386.5% | **26.59%** | **22.10%** | **1.210** | **0.939** | **Rs. 15,45,443** | **Rs. 14,45,748** | **+Rs. 1,93,653** |
| **AI-Assisted MVO (Utility $\lambda=2$)**| 63.36% | 3,294.5% | **33.48%** | **27.04%** | **1.444** | **1.098** | **Rs. 17,04,363** | **Rs. 15,55,460** | **+Rs. 3,03,365** |
| **AI Rules-Based Top-3 Picks** | 69.82% | 3,630.9% | **41.79%** | **34.29%** | **1.690** | **1.331** | **Rs. 19,05,383** | **Rs. 17,23,345** | **+Rs. 4,71,250** |

---

## 4. Key Academic & Financial Insights

### 1. Predictions Alone Are Not Enough
While the naive Top-3 AI stock picker generated +90.54% cumulative return, its volatility surged to 20.88%. By combining AI return forecasts with **Markowitz covariance optimization and the 30% concentration constraint**, AI-Assisted MVO compressed volatility down to **16.60%** while retaining exceptional returns (+54.54%), delivering an institutional-grade Sharpe ratio of **1.210**.

### 2. Rotational Agility Overcomes Traditional Lag
Traditional MVO relies on trailing 52-week historical averages, causing it to overweight past momentum winners right before mean-reverting crashes. The neural network detected softening multi-week momentum and rising volatility regimes in real time, rotating out of weakening leaders before downturns materialized.

### 3. Crisis Defense (H1 2025 Stress Test)
During the severe market turbulence of H1 2025:
- Traditional MVO lost money (**-5.59%** cumulative, Sharpe = -0.953).
- Passive Nifty 50 was subdued (+7.33%).
- **AI-Assisted MVO gained +14.64%** (annualized return: **+31.42%**, Sharpe: **+1.267**), proving its active defensive capabilities during market corrections.

---

## 5. Repository Directory Structure

```
AI-Assisted_Portfolio_Selection_From_Predictions_to_Investment_Decisions/
├── README.md                                    # Consolidated Master Documentation (This file)
├── Stage 1/                                     # Problem Definition & Universe Setup
│   ├── AI_Assisted_Portfolio_Selection_Stage_1.pdf
│   └── Stage_1_Report.md
├── Stage 2/                                     # Data Pipeline & Feature Engineering
│   ├── data_pipeline.py                         # Complete data extraction & feature creation
│   ├── raw_weekly_prices.csv                    # 528-week OHLCV price matrix
│   ├── weekly_features_targets.csv              # Full dataset with engineered technical features
│   ├── train_data.csv / train_data_scaled.csv   # 2017-2022 Training partition
│   ├── val_data.csv / val_data_scaled.csv       # 2023-2024 Validation partition
│   ├── test_data.csv / test_data_scaled.csv     # 2025-2026 Out-of-sample testing partition
│   ├── scaler_params.json                       # Feature scaling parameters
│   ├── Stage_2_Report.md / Stage_2_Report.docx  # Academic Stage 2 Reports
│   └── eda_plots/                               # Visual data exploration charts
├── Stage 3/                                     # Traditional Portfolio Models & Benchmarks
│   ├── traditional_portfolio_models.py          # MVO optimization engine (SLSQP)
│   ├── portfolio_weights_summary.csv            # Allocations for 1/N, Inv MCap, Min Var, Max Sharpe
│   ├── portfolio_performance_metrics.csv        # Return, volatility, and Sharpe table
│   ├── efficient_frontier_points.csv            # 60 Pareto-optimal frontier coordinates
│   ├── rolling_weights_history.csv              # 476 weeks of rolling traditional weights
│   ├── generate_stage3_docx.py                  # Report generator script
│   ├── Stage_3_Report.md / Stage_3_Report.docx  # Academic Stage 3 Reports
│   └── plots/                                   # 5 High-resolution analytical charts
├── Stage 4/                                     # PyTorch Neural Network Implementation
│   ├── neural_network_model.py                  # PyTorch model architecture, training & evaluation
│   ├── nn_model.pt                              # PyTorch trained model weights checkpoint
│   ├── nn_predictions.csv                       # 5,140 rows of out-of-fold & out-of-sample forecasts
│   ├── nn_metrics_summary.json                  # MAE, RMSE, Directional Accuracy, IC metrics
│   ├── nn_per_stock_metrics.csv                 # Detailed per-stock prediction metrics
│   ├── generate_stage4_docx.py                  # Report generator script
│   ├── Stage_4_Report.md / Stage_4_Report.docx  # Academic Stage 4 Reports
│   └── plots/                                   # 5 High-resolution diagnostic charts
├── Stage 5/                                     # AI-Assisted Portfolio Construction
│   ├── ai_portfolio_construction.py             # AI-MVO integration & dynamic rebalancing
│   ├── ai_vs_traditional_weights_comparison.csv # Side-by-side weight comparison table
│   ├── ai_portfolio_performance_metrics.csv     # Expected risk/return metrics table
│   ├── ai_efficient_frontier_points.csv         # Comparative AI vs Traditional frontier points
│   ├── ai_weekly_dynamic_weights_test.csv       # 96 weeks of dynamic allocations across test set
│   ├── generate_stage5_docx.py                  # Report generator script
│   ├── Stage_5_Report.md / Stage_5_Report.docx  # Academic Stage 5 Reports
│   └── plots/                                   # 5 High-resolution analytical charts
└── Stage 6/                                     # Backtesting Engine & Stress Testing Suite
    ├── backtest_engine.py                       # 96-week out-of-sample backtest & friction engine
    ├── backtest_performance_summary.csv         # Complete 7-strategy metrics table
    ├── backtest_subperiod_regime_summary.csv    # 3-regime stress test performance breakdown
    ├── weekly_portfolio_returns_series.csv      # Realized weekly returns time-series panel
    ├── weekly_cumulative_wealth_series.csv      # Rs. 10,00,000 wealth progression time-series
    ├── generate_stage6_docx.py                  # Report generator script
    ├── Stage_6_Report.md / Stage_6_Report.docx  # Academic Stage 6 Reports
    └── plots/                                   # 6 Publication-grade charts (300 DPI)
```

---

## 6. Reproduction & Execution Guide

### Step 1: Environment Setup
Clone the repository and install the verified Python dependencies:
```bash
git clone https://github.com/madhavgargagra/AI-Assisted_Portfolio_Selection_From_Predictions_to_Investment_Decisions.git
cd AI-Assisted_Portfolio_Selection_From_Predictions_to_Investment_Decisions

# Recommended: Python 3.10+
pip install torch torchvision numpy pandas scipy matplotlib seaborn scikit-learn python-docx yfinance
```

### Step 2: Run End-to-End Execution Sequence
Each stage can be independently executed or re-run in sequential order:

```bash
# Stage 2: Data Extraction & Feature Engineering
python "Stage 2/data_pipeline.py"

# Stage 3: Traditional Portfolio Models & Benchmarks
python "Stage 3/traditional_portfolio_models.py"
python "Stage 3/generate_stage3_docx.py"

# Stage 4: Train PyTorch Neural Network & Forecast Returns
python "Stage 4/neural_network_model.py"
python "Stage 4/generate_stage4_docx.py"

# Stage 5: AI-Assisted Portfolio Construction
python "Stage 5/ai_portfolio_construction.py"
python "Stage 5/generate_stage5_docx.py"

# Stage 6: Institutional Out-of-Sample Backtesting & Stress-Testing
python "Stage 6/backtest_engine.py"
python "Stage 6/generate_stage6_docx.py"
```

All generated output CSV files and high-resolution PNG charts (300 DPI) will automatically populate inside each stage's directory.

---

## 7. Assessment Deliverables Checklist

- [x] **Stage 1:** Problem Formulation, Institutional Mandate, Math Definitions (`Stage_1_Report.md`)
- [x] **Stage 2:** Data Pipeline, Train/Val/Test Splits, Feature Engineering (`Stage_2_Report.md`, `.docx`)
- [x] **Stage 3:** Traditional Markowitz Models, $1/N$, Inverse MCap, Frontier Analysis (`Stage_3_Report.md`, `.docx`)
- [x] **Stage 4:** PyTorch Neural Network, Early Stopping, Loss Curves, Forecast Validation (`Stage_4_Report.md`, `.docx`)
- [x] **Stage 5:** AI-MVO Integration, Expected Return Upgrades, Dynamic Allocation Panel (`Stage_5_Report.md`, `.docx`)
- [x] **Stage 6:** 96-Week Out-of-Sample Backtest, 15 bps Frictions, Turnover, Stress Testing (`Stage_6_Report.md`, `.docx`)
- [x] **Consolidated Repository Documentation:** Master `README.md` with complete methodology and results tables.
