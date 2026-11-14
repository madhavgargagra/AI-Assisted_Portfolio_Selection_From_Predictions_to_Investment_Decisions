# Stage 2 — Financial Market Data Preparation and Exploratory Analysis
**AI-Assisted Portfolio Selection: From Predictions to Investment Decisions**
*Computational Finance — Group Assessment*

---

## 1. Executive Summary & Objective

The objective of Stage 2 is to design, construct, and validate an institutional-grade financial dataset suitable for both classical quantitative portfolio optimization and modern machine-learning return prediction.

In quantitative finance, the validity of predictive models and backtested trading strategies relies entirely on data integrity. Flawed data conventions, unadjusted price shocks (e.g., stock splits, bonus issues), survivorship bias, and lookahead leakage inevitably lead to spurious predictive power that collapses in live execution. 

To address these concerns rigorously, this stage implements a fully automated, reproducible Python data pipeline (`data_pipeline.py`) that:
1. Obtains 10 years of weekly historical market observations (December 2016 through November 2026) for **10 diverse Indian equities** listed on the National Stock Exchange (NSE), alongside the benchmark index **Nifty 50 (`^NSEI`)**.
2. Formulates and calculates required and optional **predictive features strictly using information available at week $t$**.
3. Formulates the **prediction target** as the one-week-ahead stock return ($r_{t+1}$) observed during week $t+1$.
4. Partitions the multi-asset panel chronologically into **Training (2017–2022)**, **Validation (2023–2024)**, and **Out-of-Sample Testing (2025–2026)** sets.
5. Implements a leak-free normalization protocol where feature scalers are fitted **exclusively on the training partition** and applied consistently to validation and test data.
6. Conducts extensive statistical and exploratory data analysis (EDA) to understand asset return dynamics, correlation structures, and risk-return trade-offs.

---

## 2. Selection of 10 Indian Equities & Sector Rationale

To ensure genuine diversification within the Markowitz (1952) framework, the portfolio universe comprises 10 high-liquidity, seasoned Indian corporations representing 10 distinct macroeconomic sectors:

| # | NSE Ticker | Company Name | Macro Sector | Industry Role & Diversification Profile |
|---|---|---|---|---|
| 1 | `FEDERALBNK.NS` | The Federal Bank Ltd. | Banking & Financials | Leading mid-size private commercial bank; sensitive to credit cycles and monetary policy. |
| 2 | `MPHASIS.NS` | Mphasis Ltd. | Information Technology | Cloud and cognitive software services; driven by global enterprise tech spending and USD/INR exchange rates. |
| 3 | `IPCALAB.NS` | IPCA Laboratories Ltd. | Pharmaceuticals | Active pharmaceutical ingredients (APIs) and formulations; defensive, non-cyclical healthcare demand. |
| 4 | `MARICO.NS` | Marico Ltd. | Fast-Moving Consumer Goods (FMCG) | Consumer staples (Parachute, Saffola); classic low-beta defensive asset with steady domestic demand. |
| 5 | `ASHOKLEY.NS` | Ashok Leyland Ltd. | Automobiles & Commercial Vehicles | Commercial vehicles and defense; highly cyclical, correlated with domestic industrial expansion. |
| 6 | `CUMMINSIND.NS` | Cummins India Ltd. | Industrial Capital Goods | Diesel engines and power generation; infrastructure capital expenditure proxy. |
| 7 | `VOLTAS.NS` | Voltas Ltd. | Consumer Durables / HVAC | Air conditioning, cooling, and mechanical engineering; seasonal consumer demand and real estate link. |
| 8 | `TATACOMM.NS` | Tata Communications Ltd. | Telecommunications & Data | Enterprise connectivity, cloud networking, and cyber security infrastructure. |
| 9 | `PIIND.NS` | PI Industries Ltd. | Agrochemicals & Specialty Chemicals | Custom synthesis manufacturing and agrochemicals; monsoon-linked and global chemical export exposure. |
| 10 | `INDHOTEL.NS` | The Indian Hotels Co. Ltd. | Hospitality, Tourism & Services | Luxury leisure and business travel (Taj Group); high operating leverage, driven by discretionary spending. |
| Ref | `^NSEI` | Nifty 50 Index | Benchmark Market Index | Broad market benchmark representing the 50 largest Indian companies; used for market state conditioning. |

### Data Quality & Corporate Actions Handling
All historical observations are retrieved using Yahoo Finance's auto-adjusted engine (`auto_adjust=True`). This guarantees that:
- Historical prices reflect all dividends, stock splits, rights issues, and bonus shares retroactively.
- Spurious price drops (such as a 2-for-1 split halving the nominal price) do not produce artificial negative return outliers.
- All 10 equities possess unbroken price and volume records from late 2016 through late 2026 without a single missing trading bar.

---

## 3. Data Collection & Preprocessing Architecture

### Frequency & Date Alignment
As mandated by the assessment, a **weekly return interval** is maintained across all models:
- Weekly observations are sampled at the **last trading session of each week** (Friday closing prices).
- If a trading holiday occurs on Friday, the closing price from the preceding trading day of that week is utilized.
- All 10 stocks and the Nifty 50 index share the exact same calendar week index, ensuring strict synchronicity across the multi-asset return matrix.

### Warm-up Period
To compute rolling features without producing missing values (`NaN`) in the official training period:
- Raw market data was downloaded starting from **October 2016**.
- The 9-week period from October to December 2016 acts as a historical warm-up buffer.
- This ensures that by the first trading week of January 2017, the 4-week cumulative return and 8-week rolling standard deviation are fully computed from real market data.

---

## 4. Mathematical Formulation of Predictive Features

At the conclusion of each trading week $t$, the investment manager possesses information up to and including the closing price $P_t$. The following 5 predictive features are engineered for each asset:

### Feature 1: Most Recent Weekly Return ($r_{1w, t}$) [Required]
Measures the percentage price change over the most recently completed single week:
$$r_{1w, t} = \frac{P_t - P_{t-1}}{P_{t-1}}$$
*Financial Rationale:* Captures immediate short-term price momentum, reversal pressure, or sentiment shock over the immediate 5 trading sessions.

### Feature 2: Return Over Previous Four Weeks ($r_{4w, t}$) [Required]
Measures the cumulative price performance over the preceding four completed weeks:
$$r_{4w, t} = \frac{P_t - P_{t-4}}{P_{t-4}}$$
*Financial Rationale:* Captures medium-term monthly momentum. As required, this is computed as the exact cumulative compound price change rather than a naive linear sum of four weekly returns.

### Feature 3: Recent Volatility ($\sigma_{8w, t}$) [Required]
Computes the sample standard deviation of weekly returns over the most recent 8 completed weeks (weeks $t-7$ through $t$):
$$\sigma_{8w, t} = \sqrt{\frac{1}{7} \sum_{k=0}^{7} \left( r_{1w, t-k} - \bar{r}_{8w, t} \right)^2}$$
where $\bar{r}_{8w, t} = \frac{1}{8} \sum_{k=0}^7 r_{1w, t-k}$.
*Financial Rationale:* Measures local return dispersion and regime shifts (calm trending vs. volatile turbulent market regimes).

### Feature 4: Nifty 50 Most Recent Weekly Return ($r_{mkt, t}$) [Optional Feature]
Measures the broader market index performance over the latest completed week:
$$r_{mkt, t} = \frac{I_t - I_{t-1}}{I_{t-1}}$$
where $I_t$ is the closing level of the Nifty 50 index at week $t$.
*Financial Rationale:* Conditions individual asset expectations on broader systemic liquidity and macroeconomic market direction.

### Feature 5: Log-Transformed Trading Volume ($\ln(V_t + 1)$) [Optional Feature]
Total weekly shares traded across all sessions of week $t$, stabilized via logarithmic transformation:
$$\text{LogVolume}_t = \ln(V_t + 1)$$
*Financial Rationale:* Raw share volume is heavily right-skewed and varies by orders of magnitude across equities. The log transform compresses volume into an approximately normal distribution suitable for neural network gradient updates.

---

## 5. Mathematical Formulation of the Prediction Target

The prediction target is the **one-week-ahead stock return** observed during week $t+1$:
$$\text{Target}_{i, t} = r_{i, t+1} = \frac{P_{i, t+1} - P_{i, t}}{P_{i, t}}$$

### The Information Barrier (Preventing Lookahead Bias)
A foundational principle of empirical quantitative finance is the absolute temporal separation between feature observation and target realization:
- **At Week $t$ (Decision Date):** Features $\{r_{1w, t}, r_{4w, t}, \sigma_{8w, t}, r_{mkt, t}, \text{LogVolume}_t\}$ are calculated and known. The future price $P_{t+1}$ does not exist.
- **At Week $t+1$ (Realization Date):** The market trades for an entire week, closing at $P_{t+1}$. The target return $r_{t+1}$ is realized.
- **Strict Implementation:** In our pipeline, the target is formed via an exact forward shift of $-1$ (`target = ret.shift(-1)`). The final trading week in November 2026 has no subsequent price bar and is strictly excluded from training/evaluation.

```
Week t-1          Week t (Investment Decision Date)         Week t+1 (Evaluation Date)
   │                       │                                    │
   ├────── Feature Window ─┤                                    │
   │   P_{t-1} ──────► P_t │                                    │
   │                       ├──────── Target Window ─────────────┤
   │                       │                  P_t ────────► P_{t+1}
   │                       │
Inputs known:              │ Target unknown:
r_1w, r_4w, vol_8w, mkt    │ r_{t+1} = (P_{t+1} - P_t) / P_t
```

---

## 6. Chronological Partitioning Protocol

Unlike standard machine-learning tasks where records are randomized across folds, financial time-series observations exhibit strong temporal autocorrelation, volatility clustering, and evolving regime structures. Random cross-validation leaks future information into past predictions.

Following the assessment specifications and Gu, Kelly & Xiu (2020), data is partitioned **strictly chronologically**:

| Dataset Partition | Calendar Timeframe | Number of Weeks | Observations (10 Stocks) | Function in Assessment |
|---|---|---|---|---|
| **Training Set** | January 2017 – December 2022 | 313 weeks | 3,130 samples | Model weight optimization and loss minimization via backpropagation. |
| **Validation Set** | January 2023 – December 2024 | 105 weeks | 1,050 samples | Hyperparameter selection, architecture tuning, early stopping to prevent overfitting. |
| **Testing Set** | January 2025 – November 2026 | 96 weeks | 960 samples | Completely unseen out-of-sample backtesting, strategy evaluation, and performance comparison. |
| **Total Master** | **January 2017 – November 2026** | **514 weeks** | **5,140 samples** | **10 Full Years of Structured Market Data** |

---

## 7. Feature Scaling & Normalization Protocol

Neural networks optimize their weights via gradient descent. When input features have disparate scales (e.g., volume is on the order of $10^6$ while weekly returns are on the order of $10^{-2}$), gradient steps oscillate wildly and learning becomes unstable.

### Standard Z-Score Normalization
Each feature $X_j$ is standardized to zero mean and unit variance:
$$z_j = \frac{X_j - \mu_{j, \text{train}}}{\sigma_{j, \text{train}}}$$

### Strict Leak-Free Parameter Fitting
To prevent data leakage, the mean $\mu_{j, \text{train}}$ and standard deviation $\sigma_{j, \text{train}}$ are **computed exclusively on the 3,130 training observations (2017–2022)**. The validation and test sets are transformed using these exact fixed parameters without updating.

The fitted scaling parameters are serialized in `scaler_params.json` for full auditability:

| Predictive Feature ($X_j$) | Training Mean ($\mu_{\text{train}}$) | Training Scale ($\sigma_{\text{train}}$) | Interpretation |
|---|---|---|---|
| `ret_1w` | $+0.003886$ (+0.39%) | $0.046522$ (4.65%) | Average weekly individual stock return in training regime. |
| `ret_4w` | $+0.015794$ (+1.58%) | $0.094593$ (9.46%) | Average monthly cumulative momentum. |
| `vol_8w` | $+0.042502$ (4.25%) | $0.019520$ (1.95%) | Average 8-week baseline weekly return volatility. |
| `nifty_ret_1w` | $+0.002221$ (+0.22%) | $0.022986$ (2.30%) | Benchmark market weekly return and volatility. |
| `log_volume` | $14.475631$ | $1.264628$ | Log-transformed weekly volume distribution parameters. |

---

## 8. Exploratory Data Analysis & Empirical Insights

The data pipeline generated five high-resolution exploratory visualizations in `Stage 2/eda_plots/`:

### 8.1 Long-Term Cumulative Growth of Rs. 10,000 (2017–2026)
- **Chart:** `eda_plots/cumulative_returns.png`
- **Empirical Observation:** An initial investment of Rs. 10,000 in January 2017 grew dramatically across the 10 selected equities, with high-alpha performers such as **INDHOTEL** (Hospitality) and **CUMMINSIND** (Capital Goods) significantly outperforming the Nifty 50 benchmark over the 10-year cycle.
- **Regime Shifts:** Clear drawdowns coincide with the March 2020 COVID-19 liquidity shock, followed by a robust bull run from mid-2020 through 2024, and consolidating markets in 2025–2026.

### 8.2 Inter-Asset Correlation Matrix & Diversification Potential
- **Chart:** `eda_plots/correlation_heatmap.png`
- **Empirical Observation:** Pairwise return correlations among the 10 assets range from a low of $0.18$ (between defensive consumer staple `MARICO` and industrial `ASHOKLEY`) to moderate highs of $0.48$ (between `CUMMINSIND` and `VOLTAS`).
- **Diversification Confirmation:** No pairwise correlation exceeds $0.50$. In Markowitz's framework, low cross-asset correlation ensures that portfolio variance $\sigma_p^2 = \mathbf{w}^T \mathbf{\Sigma} \mathbf{w}$ is substantially lower than individual constituent volatilities, providing a fertile ground for Mean-Variance Optimization.

### 8.3 Annualized Risk vs. Return Profile
- **Chart:** `eda_plots/risk_return_scatter.png`
- Summary metrics across the full 10-year period:

| Stock Symbol | Annualized Return ($\mu \times 52$) | Annualized Volatility ($\sigma \times \sqrt{52}$) | Return-to-Risk Ratio |
|---|---|---|---|
| `INDHOTEL` | **+29.60%** | 34.65% | 0.85 |
| `IPCALAB` | **+24.97%** | 30.34% | 0.82 |
| `ASHOKLEY` | **+24.39%** | 38.27% | 0.64 |
| `CUMMINSIND` | **+23.06%** | 31.49% | 0.73 |
| `TATACOMM` | **+22.76%** | 36.51% | 0.62 |
| `MPHASIS` | **+22.74%** | 31.82% | 0.71 |
| `FEDERALBNK` | **+22.66%** | 33.02% | 0.69 |
| `VOLTAS` | **+17.16%** | 30.90% | 0.56 |
| `MARICO` | **+16.28%** | **22.02%** | 0.74 |
| `PIIND` | **+12.37%** | 29.95% | 0.41 |
| `NIFTY 50` | **+12.52%** | **15.57%** | 0.80 |

- **Insight:** `MARICO` exhibited the lowest volatility (22.02%), validating its defensive consumer role. `INDHOTEL` delivered the highest annualized return (+29.60%). All stocks individual volatilities exceed the market index (15.57%), reflecting idiosyncratic firm-level risk that diversification can mitigate.

### 8.4 Distributional Characteristics of Features and Target
- **Chart:** `eda_plots/feature_distributions.png`
- **Skewness & Kurtosis:** Weekly returns exhibit negative skewness and leptokurtic (fat-tailed) behavior compared to a Gaussian distribution, reflecting market gap moves during macroeconomic events.
- **8-Week Volatility:** Exhibits a classic right-skewed lognormal profile, remaining around 2.8% to 4.8% during normal periods and spiking above 15% during crises.

### 8.5 Chronological Partition Timeline
- **Chart:** `eda_plots/chronological_split_timeline.png`
- Visualizes the unbroken, continuous progression from the 313-week training period, through the 105-week validation window, to the 96-week testing horizon.

---

## 9. Stage 2 File Inventory & Pipeline Reproducibility

All code, data files, and visualizations are organized within the `Stage 2/` project directory:

```
Stage 2/
├── data_pipeline.py                 # Fully automated Python pipeline script
├── raw_weekly_prices.csv            # 10-year raw adjusted weekly price matrix
├── weekly_features_targets.csv      # Master panel dataset (5,140 rows, 10 stocks)
├── train_data.csv                   # Raw training partition (2017-2022)
├── val_data.csv                     # Raw validation partition (2023-2024)
├── test_data.csv                    # Raw testing partition (2025-2026)
├── train_data_scaled.csv            # Standardized training set (Z-score normalized)
├── val_data_scaled.csv              # Standardized validation set
├── test_data_scaled.csv             # Standardized testing set
├── scaler_params.json               # Serialized mean/std scaling parameters
├── eda_plots/                       # High-resolution publication charts
│   ├── cumulative_returns.png
│   ├── correlation_heatmap.png
│   ├── risk_return_scatter.png
│   ├── feature_distributions.png
│   └── chronological_split_timeline.png
├── Stage_2_Report.md                # Markdown technical report
├── Stage_2_Report.docx              # Microsoft Word document version
└── Stage_2_Report.pdf               # Verified PDF document version
```

### Reproducibility Command
To reproduce the entire dataset, feature calculations, and charts from scratch, run:
```powershell
python "e:\AI-Assisted_Portfolio_Selection_From_Predictions_to_Investment_Decisions\Stage 2\data_pipeline.py"
```

---

## 10. Conclusion & Handoff to Stage 3 and Stage 4

Stage 2 has successfully established a clean, validated financial dataset:
1. **For Stage 3 (Traditional Portfolio Models):** The unscaled weekly return panel (`train_data.csv`) provides the exact historical return vectors and covariance matrices ($\mathbf{\Sigma}$) required to construct the Equal-Weight (1/N), Traditional Mean-Variance, and Inverse Market-Cap Weighted benchmark portfolios.
2. **For Stage 4 (Neural Network Development):** The scaled datasets (`train_data_scaled.csv` and `val_data_scaled.csv`) provide the feature tensors ($\mathbf{X}$) and target return vectors ($\mathbf{y}$) ready for feedforward neural network training and validation.
3. **For Stage 6 (Backtesting):** The out-of-sample testing partition (`test_data.csv` and `test_data_scaled.csv`) stands untouched, preserving zero lookahead bias for the final comparative backtest.
