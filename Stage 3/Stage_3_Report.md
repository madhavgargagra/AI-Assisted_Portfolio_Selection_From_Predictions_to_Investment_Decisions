# Stage 3 — Traditional Portfolio Selection Models
**AI-Assisted Portfolio Selection: From Predictions to Investment Decisions**  
*Computational Finance — Group Assessment*

---

## 1. Executive Summary & Objective

The primary objective of **Stage 3** is to establish classical, quantitative portfolio selection benchmarks using historical market statistics **without relying on artificial intelligence or machine learning predictions**. 

In investment management, any novel quantitative technique—such as the feedforward neural network we develop in Stage 4—must be rigorously measured against established institutional baselines. If a machine learning strategy fails to outperform a naive equally weighted allocation or a classic **Traditional Mean-Variance Optimization (MVO)** portfolio after accounting for risk, its practical utility is nullified.

To construct these benchmarks, Stage 3 develops a complete computational optimization framework that:
1. Operates on the **10 diverse Indian equities** listed on the National Stock Exchange (NSE) selected and engineered in Stage 2.
2. Computes the baseline parameter inputs—expected return vector ($\boldsymbol{\mu}$) and sample covariance matrix ($\mathbf{\Sigma}$)—strictly using historical weekly observations from the **Training period (2017–2022)**.
3. Formulates and solves traditional portfolio strategies:
   - **Equal-Weight (1/N) Naive Diversification** (DeMiguel et al., 2009 benchmark).
   - **Inverse Market-Capitalization Weighted** (size-premia factor benchmark).
   - **Traditional MVO (Minimum Variance Profile)** (pure risk-minimization within MVO).
   - **Traditional MVO (Maximum Sharpe / Tangency Profile)** (optimal risk-adjusted trade-off).
   - **Traditional MVO (Quadratic Utility Maximization)** across varying risk-aversion levels ($\lambda \in \{2, 5, 10\}$).
4. Strictly enforces the **three institutional investment constraints** mandated by the assessment:
   $$\sum_{i=1}^{10} w_i = 1.0 \quad (\text{100\% capital allocation}), \quad w_i \ge 0 \quad (\text{no short selling}), \quad w_i \le 0.30 \quad (\text{30\% individual stock cap})$$
5. Traces the **Constrained Markowitz MVO Efficient Frontier** alongside a 10,000-point Monte Carlo feasible opportunity set.
6. Simulates a **dynamic 52-week rolling estimation and rebalancing framework** across 476 weeks to analyze weight stability, turnover, and the sensitivity of traditional optimization to historical estimation error.

---

## 2. Theoretical Foundations of Traditional Portfolio Allocation

### 2.1 Markowitz Modern Portfolio Theory & Mean-Variance Optimization (MVO, 1952)
Harry Markowitz established that an investor evaluates individual securities not in isolation, but by their contribution to an overall portfolio's aggregate risk and return. The expected return of a portfolio is a linear combination of constituent expected returns:
$$\mu_p = \mathbf{w}^T \boldsymbol{\mu} = \sum_{i=1}^N w_i \mu_i$$
However, because asset returns are imperfectly correlated ($\rho_{ij} < 1$), portfolio variance is strictly non-linear:
$$\sigma_p^2 = \mathbf{w}^T \mathbf{\Sigma} \mathbf{w} = \sum_{i=1}^N \sum_{j=1}^N w_i w_j \text{Cov}(R_i, R_j) = \sum_{i=1}^N w_i^2 \sigma_i^2 + 2 \sum_{i=1}^N \sum_{j < i} w_i w_j \sigma_i \sigma_j \rho_{ij}$$

When assets exhibit low pairwise correlations, the cross-product terms ($\sigma_i \sigma_j \rho_{ij}$) dampen the overall variance, enabling risk reduction without a commensurate sacrifice in expected return.

### 2.2 Naive Diversification and the 1/N Benchmark
DeMiguel, Garlappi, and Uppal (2009) famously demonstrated that sophisticated mean-variance optimizers frequently underperform a naive $1/N$ rule out-of-sample across empirical datasets. The $1/N$ heuristic completely avoids estimation error: it requires estimating zero parameters ($\boldsymbol{\mu}$ and $\mathbf{\Sigma}$ are ignored). For an MVO model to beat $1/N$, the gain from optimal weighting must exceed the loss induced by estimation error.

### 2.3 The "Error Maximizer" Phenomenon & Estimation Risk
Traditional Mean-Variance Optimization treats historical sample means ($\hat{\boldsymbol{\mu}}$) and historical sample covariance ($\hat{\mathbf{\Sigma}}$) as the true future distributions. However, historical sample means are notoriously noisy estimators of future returns. 

As demonstrated by Michaud (1989) and Best & Grauer (1991), classical MVO acts as an **"error maximizer"**: it disproportionately allocates capital to assets with the largest positive estimation errors (overestimated returns) and lowest estimated variances. This creates unstable, extreme allocations and poor out-of-sample performance—a fundamental flaw that neural-network forward return predictions (Stage 4 & 5) aim to resolve.

---

## 3. Mathematical Formulation of the Traditional Benchmark Strategies

Let $N = 10$ represent the number of NSE equities, $\mathbf{w} = [w_1, w_2, \dots, w_N]^T$ the portfolio weight vector, $\boldsymbol{\mu} \in \mathbb{R}^N$ the vector of weekly expected returns, $\mathbf{\Sigma} \in \mathbb{R}^{N \times N}$ the weekly covariance matrix, and $R_f$ the risk-free rate.

```
┌──────────────────────────────────────────────────────────────────────────────────┐
│                     TRADITIONAL PORTFOLIO & MVO MODELS                           │
├───────────────────────────────┬──────────────────────────────────────────────────┤
│ Model                         │ Mathematical Objective Function                  │
├───────────────────────────────┼──────────────────────────────────────────────────┤
│ 1. Equal-Weight (1/N)         │ w_i = 1 / N = 0.10 (No optimization)            │
│ 2. Inverse Market-Cap         │ w_i ∝ 1 / MCap_i (Size-tilt heuristic)          │
│ 3. Traditional MVO (Min Var)  │ min w^T Σ w                                      │
│ 4. Traditional MVO (Max Shrp) │ max (w^T μ - R_f) / sqrt(w^T Σ w)                │
│ 5. Traditional MVO (Utility)  │ max w^T μ - (λ / 2) * w^T Σ w                    │
└───────────────────────────────┴──────────────────────────────────────────────────┘
```

### Strategy 1: Equal-Weight Portfolio (1/N Naive Diversification)
Allocates capital symmetrically across all assets:
$$w_i = \frac{1}{N} = \frac{1}{10} = 0.10 \quad \forall i \in \{1, \dots, 10\}$$
- **Assumptions:** Complete agnosticism regarding asset expected returns and risk differentials.
- **Properties:** Maximum Shannon entropy and minimum Herfindahl-Hirschman Index ($\text{HHI} = 0.10$, $N_{\text{eff}} = 10$).

### Strategy 2: Inverse Market-Capitalization Weighted Portfolio
Allocates capital inversely proportional to firm size (market capitalization $\text{MCap}_i$):
$$w_i^{\text{raw}} = \frac{1}{\text{MCap}_i}, \quad w_i = \frac{w_i^{\text{raw}}}{\sum_{j=1}^N w_j^{\text{raw}}}$$
- **Assumptions:** Smaller-capitalization enterprises within a large-cap universe offer higher growth potential (size premium) while diversifying away from mega-cap index concentration.
- **Constraint Handling:** If any raw inverse weight exceeds $0.30$, weights are clipped at $0.30$ and iteratively renormalized.

### Strategy 3: Traditional MVO (Minimum Variance Profile)
Finds the single allocation on the MVO efficient frontier that achieves the lowest possible portfolio volatility, regardless of expected return:
$$\min_{\mathbf{w}} \quad \sigma_p^2 = \mathbf{w}^T \mathbf{\Sigma} \mathbf{w}$$
$$\text{subject to} \quad \sum_{i=1}^N w_i = 1, \quad 0 \le w_i \le 0.30 \quad \forall i$$
- **Advantage:** Requires estimating only the covariance matrix $\mathbf{\Sigma}$, avoiding the substantially noisier expected return vector $\boldsymbol{\mu}$.

### Strategy 4: Traditional MVO (Maximum Sharpe / Tangency Profile)
Finds the allocation that maximizes excess return per unit of volatility relative to the risk-free benchmark:
$$\max_{\mathbf{w}} \quad \text{SR}(\mathbf{w}) = \frac{\mathbf{w}^T \boldsymbol{\mu} - R_{f, \text{weekly}}}{\sqrt{\mathbf{w}^T \mathbf{\Sigma} \mathbf{w}}}$$
$$\text{subject to} \quad \sum_{i=1}^N w_i = 1, \quad 0 \le w_i \le 0.30 \quad \forall i$$
where $R_{f, \text{weekly}} = 6.50\% / 52 = 0.125\%$ per week (derived from India's 91-day Treasury Bill rate).
- **Equivalence:** In Python, this is solved by minimizing the negative Sharpe ratio:
  $$\min_{\mathbf{w}} \quad -\frac{\mathbf{w}^T \boldsymbol{\mu} - R_{f, \text{weekly}}}{\sqrt{\mathbf{w}^T \mathbf{\Sigma} \mathbf{w}}}$$

### Strategy 5: Traditional MVO (Quadratic Utility Maximization)
Determines optimal weights based on an explicit investor risk-tolerance parameter $\lambda > 0$:
$$\max_{\mathbf{w}} \quad U(\mathbf{w}) = \mathbf{w}^T \boldsymbol{\mu} - \frac{\lambda}{2} \mathbf{w}^T \mathbf{\Sigma} \mathbf{w}$$
$$\text{subject to} \quad \sum_{i=1}^N w_i = 1, \quad 0 \le w_i \le 0.30 \quad \forall i$$
We evaluate three institutional risk-aversion profiles:
- **Aggressive ($\lambda = 2.0$):** High appetite for return; tolerates substantial portfolio variance.
- **Moderate ($\lambda = 5.0$):** Standard institutional pension/endowment risk-return trade-off.
- **Conservative ($\lambda = 10.0$):** Heavy penalty on portfolio variance; converges toward the minimum-risk MVO portfolio.

---

## 4. Optimization Engine & Numerical Formulation

All constrained optimization problems are solved numerically using **Sequential Quadratic Programming (SLSQP)** via `scipy.optimize.minimize`.

### 4.1 Constraint Specification
The constraints are formulated into standard mathematical optimization vectors:
1. **Equality Constraint:**
   $$g(\mathbf{w}) = \sum_{i=1}^{10} w_i - 1.0 = 0$$
2. **Box Bounds:**
   $$l_i \le w_i \le u_i \quad \text{where} \quad l_i = 0.0, \; u_i = 0.30 \quad \forall i \in \{1, \dots, 10\}$$
3. **Initial Guess:** Uniform starting point $\mathbf{w}_0 = [0.10, 0.10, \dots, 0.10]^T$.

### 4.2 Portfolio Evaluation Metrics
For any optimal weight vector $\mathbf{w}^*$:
- **Annualized Expected Return:** $\mu_{\text{ann}} = (\mathbf{w}^{*T} \boldsymbol{\mu}) \times 52$
- **Annualized Volatility:** $\sigma_{\text{ann}} = \sqrt{\mathbf{w}^{*T} \mathbf{\Sigma} \mathbf{w}^*} \times \sqrt{52}$
- **Annualized Sharpe Ratio:** $\text{SR}_{\text{ann}} = \frac{\mu_{\text{ann}} - 0.065}{\sigma_{\text{ann}}}$
- **Herfindahl-Hirschman Index (Concentration):** $\text{HHI} = \sum_{i=1}^{10} (w_i^*)^2$
- **Effective Number of Constituents:** $N_{\text{eff}} = \frac{1}{\text{HHI}}$

---

## 5. In-Sample Empirical Optimization Results (2017–2022)

Using the 312 weekly observations from the training period (January 2017 to December 2022), the baseline input statistics for each of the 10 NSE assets are summarized below:

### 5.1 Individual Asset Historical Statistics (2017–2022)

| Symbol | Sector | Weekly Mean (%) | Annualized Return (%) | Annualized Volatility (%) | Historical Sharpe Ratio |
|---|---|---|---|---|---|
| `FEDERALBNK` | Banking & Financials | 0.39% | 20.32% | 37.93% | 0.36 |
| `MPHASIS` | Information Technology | 0.57% | 29.60% | 31.62% | 0.73 |
| `IPCALAB` | Pharmaceuticals | 0.46% | 24.01% | 31.23% | 0.56 |
| `MARICO` | FMCG / Consumer Goods | 0.29% | 15.32% | **22.82%** | 0.39 |
| `ASHOKLEY` | Automobiles | 0.37% | 19.24% | 42.08% | 0.30 |
| `CUMMINSIND` | Industrial Machinery | 0.31% | 16.36% | 33.05% | 0.30 |
| `VOLTAS` | Consumer Durables / HVAC | 0.38% | 19.71% | 30.55% | 0.43 |
| `TATACOMM` | Telecommunications | 0.56% | 28.90% | 40.59% | 0.55 |
| `PIIND` | Agrochemicals / Chemicals | 0.55% | 28.63% | 31.50% | 0.70 |
| `INDHOTEL` | Hospitality & Services | 0.56% | 29.38% | 38.39% | 0.60 |

---

### 5.2 Traditional MVO Strategy Performance Comparison

| Portfolio Strategy | Annualized Return (%) | Annualized Volatility (%) | Sharpe Ratio ($R_f = 6.5\%$) | HHI Concentration | Effective Assets ($N_{\text{eff}}$) |
|---|---|---|---|---|---|
| **Equal-Weight (1/N)** | 23.15% | 19.88% | 0.837 | **0.100** | **10.00** |
| **Inverse Market-Cap** | 23.59% | 19.52% | 0.875 | 0.113 | 8.89 |
| **Traditional MVO (Min Variance)** | 22.19% | **16.75%** | 0.937 | 0.181 | 5.52 |
| **Traditional MVO (Max Sharpe Tangency)** | 27.38% | 19.32% | **1.080** | 0.212 | 4.71 |
| **Traditional MVO Utility ($\lambda = 2.0$)** | **28.75%** | 21.07% | 1.056 | 0.244 | 4.09 |
| **Traditional MVO Utility ($\lambda = 5.0$)** | 27.87% | 19.80% | 1.079 | 0.223 | 4.48 |
| **Traditional MVO Utility ($\lambda = 10.0$)** | 25.19% | 17.69% | 1.056 | 0.192 | 5.21 |

```
Key Empirical Observations:
1. Volatility Reduction via Diversification:
   Individual stock volatilities ranged from 22.8% to 42.1%. Traditional MVO (Min Variance) reduced annualized volatility to 16.75% — a massive 26.6% risk reduction relative to MARICO alone, demonstrating the power of cross-asset covariance cancellation.
2. The 30% Ceiling Prevents Corner Solutions:
   Without the 30% upper bound constraint, Traditional MVO Max Sharpe would concentrate 85%+ in MPHASIS and PIIND alone. Under our institutional constraint, MPHASIS and PIIND hit the 30.0% cap, forcing the optimizer to distribute remaining capital into IPCALAB (18.0%), INDHOTEL (16.5%), and MARICO (6.4%).
3. Risk-Aversion Sensitivity:
   As lambda increases from 2.0 to 10.0 in Traditional MVO Utility Maximization, MARICO allocation expands from 0.0% to 21.6%, while high-volatility INDHOTEL drops from 21.8% to 13.6%.
```

---

### 5.3 Optimal Asset Allocation Weights Across Strategies

The exact allocation percentages across all 10 equities are detailed below (exported to `portfolio_weights_summary.csv`):

| Symbol | Sector | Equal-Weight (1/N) | Inverse Market-Cap | Traditional MVO (Min Var) | Traditional MVO (Max Shrp) | Traditional MVO ($\lambda=2$) | Traditional MVO ($\lambda=5$) | Traditional MVO ($\lambda=10$) |
|---|---|---|---|---|---|---|---|---|
| `FEDERALBNK` | Banking | 10.0% | 12.15% | 4.40% | 0.00% | 0.00% | 0.00% | 1.36% |
| `MPHASIS` | IT | 10.0% | 11.22% | 19.37% | **30.00%** | **30.00%** | **30.00%** | 25.58% |
| `IPCALAB` | Pharma | 10.0% | 18.23% | 17.48% | 18.03% | 7.88% | 18.42% | 17.60% |
| `MARICO` | FMCG | 10.0% | 6.86% | **30.00%** | 6.40% | 0.00% | 2.62% | 21.60% |
| `ASHOKLEY` | Auto | 10.0% | 8.58% | 0.04% | 0.00% | 0.00% | 0.00% | 0.00% |
| `CUMMINSIND` | Machinery | 10.0% | 5.72% | 6.83% | 0.00% | 0.00% | 0.00% | 0.00% |
| `VOLTAS` | Consumer Dur. | 10.0% | 10.61% | 7.45% | 0.00% | 0.00% | 0.00% | 0.00% |
| `TATACOMM` | Telecom | 10.0% | 11.01% | 0.00% | 5.50% | 10.32% | 6.20% | 3.13% |
| `PIIND` | Chemicals | 10.0% | 10.06% | 8.68% | 23.54% | **30.00%** | 25.34% | 17.13% |
| `INDHOTEL` | Hospitality | 10.0% | 5.56% | 5.75% | 16.52% | 21.79% | 17.42% | 13.59% |
| **Sum** | | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** |
| **HHI Index** | | **0.100** | **0.113** | **0.181** | **0.212** | **0.244** | **0.223** | **0.192** |
| **$N_{\text{eff}}$** | | **10.00** | **8.89** | **5.52** | **4.71** | **4.09** | **4.48** | **5.21** |

---

## 6. Graphical Analysis & Visualizations

Stage 3 generated five high-resolution publication charts in `Stage 3/plots/`:

### 6.1 Markowitz MVO Efficient Frontier & Feasible Opportunity Set
- **Chart:** `plots/efficient_frontier.png`
- **Insights:**
  - The crimson curve plots the **Constrained Traditional MVO Efficient Frontier** across 60 target returns between 22.19% and 29.23%.
  - The 10,000 Monte Carlo simulated portfolios visually confirm that no portfolio can achieve lower risk for a given return than the MVO frontier.
  - The **Traditional MVO (Min Variance)** portfolio sits at the leftmost tip ($\sigma = 16.75\%$).
  - The **Traditional MVO (Max Sharpe Tangency)** portfolio sits where the golden Capital Allocation Line (CAL) is tangent to the frontier, achieving a Sharpe ratio of 1.080.
  - The **Equal-Weight (1/N)** and **Inverse Market-Cap** portfolios lie slightly inside the frontier, demonstrating that while naive allocations are well-diversified, they are mathematically sub-optimal in-sample.

### 6.2 Portfolio Weights Comparison
- **Chart:** `plots/portfolio_weights_comparison.png`
- **Insights:**
  - Clearly displays how the 30% cap acts as a ceiling for `MARICO` in MVO Min-Variance and `MPHASIS` / `PIIND` in MVO Max Sharpe.
  - Highlights the zero-weight exclusions: classical MVO completely discards `ASHOKLEY`, `CUMMINSIND`, `FEDERALBNK`, and `VOLTAS` in the Max Sharpe allocation due to their lower historical Sharpe ratios.

### 6.3 Dynamic 52-Week Rolling MVO Weights Evolution
- **Chart:** `plots/rolling_weights_evolution.png`
- **Insights:**
  - Evaluates dynamic rebalancing across 476 trading weeks from 2017 through 2026.
  - **Traditional MVO Min-Variance Stability:** The Min-Variance portfolio weights evolve smoothly over time because covariance matrices change slowly.
  - **Traditional MVO Max-Sharpe Instability (Estimation Noise):** In contrast, the Max Sharpe portfolio exhibits extreme regime shifts. A stock that outperforms for several months suddenly spikes to the 30% cap, only to plummet to 0% after a single poor quarter. This vividly portrays the "error maximizer" problem and motivates regularized forward predictions.

### 6.4 Risk, Return, and Diversification Comparison
- **Chart:** `plots/risk_return_comparison.png`
- **Insights:**
  - Four-panel visual comparing Annualized Return, Volatility, Sharpe Ratio, and Effective Number of Assets ($N_{\text{eff}}$).
  - Demonstrates the trade-off: higher returns in Tangency come at the expense of lower effective diversification ($N_{\text{eff}} = 4.71$ vs. $10.0$ for $1/N$).

### 6.5 Covariance and Correlation Matrix Structure
- **Chart:** `plots/covariance_correlation_structure.png`
- **Insights:**
  - The correlation matrix shows that pairwise correlations range between 0.18 and 0.48.
  - The annualized covariance matrix (in basis points) shows how variance is concentrated along the diagonal while cross-asset covariances remain modest, which is the exact mathematical condition required for effective Markowitz diversification.

---

## 7. Dynamic 52-Week Rolling MVO Estimation & Rebalancing

To satisfy the assessment requirement:
> *"Specify the historical estimation period (for example, the previous 52 weeks) and use a consistent approach across all selected stocks... At each portfolio construction date, historical estimates must be calculated using only information available at that time."*

We simulated a weekly rolling rebalancing pipeline:
1. **Window Size:** $T = 52$ completed trading weeks.
2. **Temporal Boundary:** At week $t$, only observations from week $t-51$ through $t$ are utilized. Future prices are strictly sequestered.
3. **Weekly Re-estimation:** At each week, the rolling expected return vector $\boldsymbol{\mu}_t$ and sample covariance matrix $\mathbf{\Sigma}_t$ are updated, and the constrained SLSQP optimization is solved for both Min-Variance and Max-Sharpe MVO profiles.
4. **Output Dataset:** The complete time-series of 476 rolling allocation vectors is recorded in `Stage 3/rolling_weights_history.csv`.

---

## 8. Critical Evaluation: The Limits of Traditional MVO

Stage 3 reveals four critical limitations of traditional portfolio selection:

1. **Backward-Looking Bias:**
   Traditional MVO assumes that past winners will continue to outperform. If a stock generated high returns during 2017–2021 due to cyclical expansion, MVO overweights it just as the cycle tops.
2. **Extreme Sensitivity to Return Forecasts:**
   Chopra and Ziemba (1993) demonstrated that estimation errors in expected returns are **ten times more destructive** to portfolio performance than errors in variances, and forty times more destructive than errors in covariances.
3. **Corner Solutions Without Artificial Constraints:**
   Without our 30% concentration limit, Markowitz optimization routinely allocates 100% of capital to 2 or 3 assets, destroying diversification.
4. **Vulnerability of Unconstrained Tangency Portfolios to Market Shocks:**
   Because Max Sharpe weights heavily rely on recent returns, unforeseen macroeconomic shifts trigger severe drawdowns in historical high-momentum assets.

---

## 9. Stage 3 File Inventory & Reproducibility

All code, data outputs, and visualizations are organized within the `Stage 3/` project directory:

```
Stage 3/
├── traditional_portfolio_models.py       # Complete Python optimization & simulation script
├── portfolio_weights_summary.csv        # Allocation weights across all traditional MVO models
├── portfolio_performance_metrics.csv    # Annualized return, volatility, Sharpe, HHI, N_eff
├── efficient_frontier_points.csv        # 60 optimal points along the MVO Efficient Frontier
├── rolling_weights_history.csv          # 476 weeks of rolling 52-week dynamic MVO weights
├── plots/                               # High-resolution publication visualizations
│   ├── efficient_frontier.png
│   ├── portfolio_weights_comparison.png
│   ├── rolling_weights_evolution.png
│   ├── risk_return_comparison.png
│   └── covariance_correlation_structure.png
├── Stage_3_Report.md                    # Technical Markdown report
└── Stage_3_Report.docx                  # Formatted Microsoft Word document version
```

### Reproducibility Command
To re-run the entire Stage 3 optimization, re-estimate all portfolios, and regenerate all charts and datasets from scratch, execute:
```powershell
python "AI-Assisted_Portfolio_Selection_From_Predictions_to_Investment_Decisions\Stage 3\traditional_portfolio_models.py"
```

---

## 10. Conclusion & Handoff to Stage 4 and Stage 5

Stage 3 has established the quantitative benchmarks for the entire assessment:
1. **The Traditional Baselines to Beat:**
   - **Equal-Weight (1/N):** Benchmark return = **23.15%**, volatility = **19.88%**, Sharpe ratio = **0.837**, with perfect 10-asset diversification.
   - **Traditional MVO (Min Variance):** Risk benchmark volatility = **16.75%**, Sharpe ratio = **0.937**.
   - **Traditional MVO (Max Sharpe Tangency):** Target benchmark return = **27.38%**, volatility = **19.32%**, Sharpe ratio = **1.080**.
2. **The Exact Architecture for Stage 5:**
   In Stage 5, we will keep the exact same MVO optimizer, the exact same covariance matrix calculation ($\mathbf{\Sigma}$), the exact same SLSQP solver, and the exact same investment constraints ($\sum w_i = 1, 0 \le w_i \le 0.30$). The **only variable we will replace is the expected return vector $\boldsymbol{\mu}$**—substituting noisy historical averages with the neural network's forward-looking predictions from Stage 4.
3. **The Core Question for Stage 4 & 5:**
   Can a feedforward neural network trained on multi-feature market signals predict next-week returns with sufficient accuracy to produce an AI-assisted MVO portfolio that beats the $1/N$ Sharpe of 0.837 and the traditional Tangency Sharpe of 1.080 out-of-sample?
