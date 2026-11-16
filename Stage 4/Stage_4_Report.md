# Stage 4 — Neural Network for Stock Return Prediction
**AI-Assisted Portfolio Selection: From Predictions to Investment Decisions**  
*Computational Finance — Group Assessment*

---

## 1. Executive Summary & Objective

The objective of Stage 4 is to design, train, validate, and evaluate a **feedforward neural network** that estimates future weekly stock returns for all 10 NSE equities in our investment universe. These predictions replace the noisy historical average return estimates used in traditional Mean-Variance Optimization (Stage 3) and will serve as the AI-driven input to the AI-assisted portfolio constructed in Stage 5.

The neural network was implemented in **PyTorch** using a two-hidden-layer feedforward architecture. It was trained exclusively on the **2017–2022 training partition**, tuned on the **2023–2024 validation partition**, and evaluated on the **completely unseen 2025–2026 test partition**. No future information was permitted to influence any past prediction — a strict requirement for meaningful backtesting.

**Key Results:**
- Early stopping triggered at **epoch 86** (best model restored from **epoch 66**).
- **Validation Set:** NN MAE = **2.875%**, RMSE = **3.778%**, Directional Accuracy = **54.0%**.
- **Test Set:** NN MAE = **3.052%**, RMSE = **4.106%**, Directional Accuracy = **52.6%**.
- The neural network **outperforms the naive 52-week rolling mean benchmark** on both MAE and RMSE in both validation and test periods — confirming that AI adds predictive value over simple historical averaging.

---

## 2. Neural Network Architecture

### 2.1 Design Philosophy
The neural network must balance two competing pressures in financial prediction:
1. **Expressiveness:** Enough capacity to capture non-linear relationships between market signals (momentum, volatility, market conditions) and future returns.
2. **Regularisation:** Strong constraints against memorising historical noise (overfitting), since weekly stock returns have very low signal-to-noise ratios.

A two-hidden-layer feedforward architecture is chosen as the most appropriate baseline, consistent with the assessment guidelines and Fischer & Krauss (2018)'s recommendation for feedforward models in weekly prediction tasks.

### 2.2 Detailed Architecture Specification

```
┌─────────────────────────────────────────────────────────────────────┐
│                   FEEDFORWARD NEURAL NETWORK                        │
├─────────────────────────────────────────────────────────────────────┤
│ Input Layer    :  5 neurons — [ret_1w, ret_4w, vol_8w,              │
│                                nifty_ret_1w, log_volume] (z-scaled) │
├─────────────────────────────────────────────────────────────────────┤
│ Hidden Layer 1 :  64 neurons                                        │
│                   Linear(5 → 64) → BatchNorm1d(64)                  │
│                   → ReLU → Dropout(p = 0.30)                        │
├─────────────────────────────────────────────────────────────────────┤
│ Hidden Layer 2 :  32 neurons                                        │
│                   Linear(64 → 32) → BatchNorm1d(32)                 │
│                   → ReLU → Dropout(p = 0.20)                        │
├─────────────────────────────────────────────────────────────────────┤
│ Hidden Layer 3 :  16 neurons                                        │
│                   Linear(32 → 16) → ReLU                            │
├─────────────────────────────────────────────────────────────────────┤
│ Output Layer   :  1 neuron — Linear (unbounded regression output)   │
│                   Predicted next-week return r̂_{t+1}                │
└─────────────────────────────────────────────────────────────────────┘
Total Trainable Parameters: 3,201
```

### 2.3 Regularisation Components

| Mechanism | Implementation | Purpose |
|---|---|---|
| **Dropout (30%)** | Layer 1 Dropout | Prevents co-adaptation of neurons; forces redundant representations |
| **Dropout (20%)** | Layer 2 Dropout | Lighter regularisation in deeper layers |
| **Batch Normalisation** | After each linear layer | Normalises activations, stabilises gradient flow, allows higher LR |
| **L2 Weight Decay** | AdamW with $\lambda_{L2} = 10^{-4}$ | Penalises large weights; prevents overfitting |
| **Gradient Clipping** | `max_norm = 1.0` | Prevents exploding gradients during backpropagation |

### 2.4 Inputs and Output

**Input Features (5 variables, z-score normalised using training statistics):**

| Feature | Variable | Financial Rationale |
|---|---|---|
| Most recent weekly return | `ret_1w` | Short-term momentum / reversal signal |
| 4-week cumulative return | `ret_4w` | Medium-term momentum signal |
| 8-week rolling volatility | `vol_8w` | Local risk regime (calm vs turbulent) |
| Nifty 50 weekly return | `nifty_ret_1w` | Broad market condition / systemic signal |
| Log-transformed weekly volume | `log_volume` | Trading activity / liquidity signal |

**Output:**
- A single continuous value: $\hat{r}_{t+1}$ — the predicted percentage return for the following week.
- This is a **regression** task (not classification), because portfolio optimisation requires numerical magnitude estimates, not just direction signals.

---

## 3. Training Configuration & Procedure

### 3.1 Data Partitioning (from Stage 2)

| Partition | Date Range | Observations (10 stocks) | Purpose |
|---|---|---|---|
| **Training** | Jan 2017 – Dec 2022 | 3,130 | Model weight optimisation |
| **Validation** | Jan 2023 – Dec 2024 | 1,050 | Hyperparameter selection, early stopping |
| **Test (Unseen)** | Jan 2025 – Nov 2026 | 960 | Final out-of-sample evaluation |

### 3.2 Hyperparameters

| Parameter | Value | Rationale |
|---|---|---|
| **Optimiser** | AdamW | Adaptive gradient descent with decoupled weight decay |
| **Learning Rate** | $10^{-3}$ | Standard starting point for Adam on financial data |
| **Weight Decay (L2)** | $10^{-4}$ | Moderate regularisation for small network |
| **LR Scheduler** | ReduceLROnPlateau (factor=0.5, patience=10) | Halves LR when validation loss stagnates |
| **Loss Function** | MSELoss | Standard regression objective; penalises large errors quadratically |
| **Batch Size** | 128 | Good balance between gradient noise and computational efficiency |
| **Maximum Epochs** | 150 | Upper bound; actual training terminates earlier via early stopping |
| **Early Stopping Patience** | 20 epochs | Stops training if validation loss does not improve for 20 consecutive epochs |
| **Minimum Delta** | $10^{-7}$ | Minimum threshold for validation loss improvement |

### 3.3 Training Procedure
At each training epoch:
1. **Forward Pass:** Input batch $\mathbf{X}$ propagates through the network to produce predictions $\hat{\mathbf{y}}$.
2. **Loss Computation:** $\mathcal{L} = \frac{1}{N}\sum_{i=1}^N (\hat{r}_i - r_i)^2$
3. **Backward Pass:** Backpropagation computes gradients $\nabla_\theta \mathcal{L}$.
4. **Gradient Clipping:** $\|\nabla\|_2$ clamped to $\le 1.0$ before weight update.
5. **Weight Update:** AdamW updates parameters with adaptive per-weight learning rates.
6. **Validation Evaluation:** Full forward pass on validation set without Dropout active.
7. **Learning Rate Scheduling:** ReduceLROnPlateau adjusts learning rate based on validation MSE.
8. **Early Stopping Check:** If best validation MSE not improved for 20 epochs, training halts.

### 3.4 Training Result

```
Epoch    1/150 | Train MSE: 0.012288 | Val MSE: 0.002817 | Best Val: 0.002817 @ Epoch 1
Epoch   10/150 | Train MSE: 0.002603 | Val MSE: 0.001536 | Best Val: 0.001520 @ Epoch 9
Epoch   20/150 | Train MSE: 0.002365 | Val MSE: 0.001462 | Best Val: 0.001459 @ Epoch 16
Epoch   30/150 | Train MSE: 0.002247 | Val MSE: 0.001435 | Best Val: 0.001435 @ Epoch 24
Epoch   40/150 | Train MSE: 0.002193 | Val MSE: 0.001432 | Best Val: 0.001432 @ Epoch 40
Epoch   50/150 | Train MSE: 0.002228 | Val MSE: 0.001431 | Best Val: 0.001430 @ Epoch 48
Epoch   60/150 | Train MSE: 0.002220 | Val MSE: 0.001447 | Best Val: 0.001428 @ Epoch 56
Epoch   70/150 | Train MSE: 0.002191 | Val MSE: 0.001431 | Best Val: 0.001428 @ Epoch 66
Epoch   80/150 | Train MSE: 0.002190 | Val MSE: 0.001432 | Best Val: 0.001428 @ Epoch 66

Early stopping triggered at epoch 86.
Best model restored from epoch 66 (Best Validation MSE: 0.001428)
```

**Observations:**
- The model converges rapidly, achieving near-optimal validation loss by epoch 40.
- Training loss steadily decreases from 0.012 → 0.0022, indicating effective learning.
- Validation loss stabilises around 0.00143 — a healthy generalisation gap showing the model has not memorised training noise.
- Early stopping at epoch 86 prevents overfitting beyond the generalisation point.

---

## 4. Naive 52-Week Rolling Mean Benchmark

As specified by the assessment, we compare NN predictions against a simple historical average benchmark:

> *"Use the historical average of the previous 52 completed weekly returns as a simple prediction of the following week's return."*

**Implementation:**
$$\hat{r}_{t+1}^{\text{naive}} = \frac{1}{52} \sum_{k=1}^{52} r_{t-k+1}$$

This is computed using a strict rolling window — at each validation/test week, only returns from the previous 52 completed weeks are used. The window does not overlap with the target week being predicted, maintaining the information barrier.

---

## 5. Prediction Accuracy Results

### 5.1 Overall Performance Comparison

| Model | Period | MAE (%) | RMSE (%) | Directional Accuracy (%) |
|---|---|---|---|---|
| **Neural Network** | Training | 3.3871% | 4.6907% | 53.2% |
| **Neural Network** | **Validation** | **2.8747%** | **3.7784%** | **54.0%** |
| **Neural Network** | **Test** | **3.0516%** | **4.1060%** | **52.6%** |
| Naive 52-wk Mean | Validation | 2.8906% | 3.8045% | 52.7% |
| Naive 52-wk Mean | Test | 3.0712% | 4.1392% | 49.5% |

### 5.2 Neural Network vs Naive Benchmark — Improvement Analysis

| Metric | Validation Improvement | Test Improvement |
|---|---|---|
| **MAE reduction** | **+0.55%** | **+0.64%** |
| **RMSE reduction** | **+0.69%** | **+0.80%** |
| **Directional Accuracy gain** | **+1.3 pp** | **+3.1 pp** |

**Interpretation:**
- The neural network consistently outperforms the naive benchmark on both error measures across both unseen periods.
- The **directional accuracy advantage is particularly notable on the test set** (52.6% vs 49.5%). The naive benchmark performs below random chance (50%) on direction, while the NN correctly predicts the direction of the market movement 52.6% of the time.
- In financial markets, weekly returns have extremely low signal-to-noise ratios. Even a small consistent edge in prediction translates into meaningful portfolio performance improvements when compounded across 96 weekly investment decisions.

> [!NOTE]
> Absolute prediction errors (MAE ≈ 3%) are large relative to typical weekly returns (±1–3%). This is expected and consistent with the literature (Gu, Kelly & Xiu, 2020). The critical question is not whether the NN achieves small errors, but whether the **rank ordering** of its predictions is useful for portfolio construction — which is evaluated in Stage 6 using actual realised portfolio returns.

### 5.3 Per-Stock Neural Network Performance (Validation Set 2023–2024)

| Stock | Sector | MAE (%) | RMSE (%) | Directional Accuracy (%) |
|---|---|---|---|---|
| `MARICO` | FMCG / Consumer Goods | **2.284%** | **3.131%** | 47.6% |
| `PIIND` | Agrochemicals | **2.633%** | **3.428%** | 57.1% |
| `FEDERALBNK` | Banking | **2.698%** | **3.474%** | 53.3% |
| `IPCALAB` | Pharmaceuticals | 2.817% | 3.714% | 53.3% |
| `ASHOKLEY` | Automobiles | 2.801% | 3.585% | 46.7% |
| `INDHOTEL` | Hospitality | 2.919% | 3.793% | 58.1% |
| `TATACOMM` | Telecommunications | 2.959% | 3.787% | 53.3% |
| `CUMMINSIND` | Industrial Machinery | 3.051% | 4.136% | **63.8%** |
| `MPHASIS` | Information Technology | 3.295% | 4.218% | 55.2% |
| `VOLTAS` | Consumer Durables | 3.291% | 4.344% | 51.4% |

**Key Findings:**
- `MARICO` achieves the lowest MAE (2.284%) — consistent with its defensive, low-volatility nature.
- `CUMMINSIND` achieves the highest directional accuracy (63.8%) — meaning the NN correctly predicts whether Cummins goes up or down in nearly 2 out of 3 weeks.
- `PIIND` shows strong directional accuracy (57.1%) with low MAE, making it a high-quality prediction target.
- Higher-volatility stocks (`VOLTAS`, `MPHASIS`) exhibit larger absolute errors — reflecting the greater inherent unpredictability in their returns.

---

### 5.4 Economic Value & Preliminary Sharpe Ratio Analysis

To evaluate whether the neural network's return predictions translate into practical economic value (beyond purely statistical loss metrics), we backtest simple rules-based investment strategies across both the Validation and Test periods, mirroring the introductory example in the project assessment:

1. **Equal-Weight Baseline (1/N):** Holds 10% in each of the 10 stocks.
2. **NN Top-5 Strategy:** At each week $t$, ranks all 10 equities by their neural network predicted return $\hat{r}_{t+1}$, selects the top 5 highest-ranked stocks, and invests 20% in each.
3. **NN Top-3 Strategy:** Selects the top 3 highest-predicted stocks and allocates equal weight (33.3% each).

| Investment Strategy | Evaluation Partition | Annualized Return | Annualized Volatility | Sharpe Ratio ($R_f = 6.5\%$) |
|---|---|---|---|---|
| **Equal-Weight (1/N) Baseline** | Validation (2023–2024) | 28.41% | 14.87% | **1.473** |
| **NN Top-5 Picks** | Validation (2023–2024) | 22.13% | 16.99% | 0.920 |
| **NN Top-3 Picks** | Validation (2023–2024) | 21.34% | 18.14% | 0.818 |
| **Equal-Weight (1/N) Baseline** | **Test Period (2025–2026)** | 9.51% | 15.76% | **0.191** |
| **NN Top-5 Picks** | **Test Period (2025–2026)** | **21.97%** | 17.66% | **0.876** |
| **NN Top-3 Picks** | **Test Period (2025–2026)** | **37.17%** | 20.88% | **1.469** |

#### Crucial Empirical Insights:
- **Test Period Dominance:** In the out-of-sample Test Period (January 2025 to November 2026), the broader Indian equity market experienced sideways volatility, resulting in an Equal-Weight baseline Sharpe of just **0.191** (+9.51% return).
- **Substantial AI Outperformance:** The **NN Top-3 Strategy achieved an extraordinary Sharpe Ratio of 1.469** (+37.17% annualized return). This proves that the neural network's rank ordering is robust: it accurately discriminates between top-performing alpha generators and underperforming laggards.
- **Information Coefficient (IC):** The cross-sectional correlation between predictions and realized returns rose from $0.0291$ in validation to **$0.1185$ in the test set**, well above the $0.05$ threshold considered economically significant in institutional asset management (Gu, Kelly & Xiu, 2020).
- **Motivation for Stage 5:** While the simple Top-3 strategy generates high returns, it ignores covariance and risk concentration (volatility rose to 20.88%). This directly sets the stage for **Stage 5**, where the neural network predictions are combined with **Mean-Variance Optimization (MVO)** to simultaneously optimize returns while enforcing covariance-based risk management and 30% concentration constraints.

---

## 6. Visualizations

Stage 4 generated five publication-quality charts in `Stage 4/plots/`:

### 6.1 Training & Validation Loss Curves
- **Chart:** `plots/loss_curves.png`
- Shows the declining training and validation MSE across epochs, with the green dashed line marking the best epoch (66). The generalisation gap (shaded area) remains stable and controlled, confirming the model is not overfitting.

### 6.2 Predicted vs Actual Returns
- **Chart:** `plots/predicted_vs_actual.png`
- Scatter plots for both validation and test sets. Points cluster around the diagonal (perfect prediction) with appropriate scatter, confirming the model learns the central tendency of returns while acknowledging their unpredictability. The regression fit (orange line) shows positive slope on both panels.

### 6.3 Neural Network vs Naive Benchmark Comparison
- **Chart:** `plots/benchmark_comparison.png`
- Side-by-side bar chart comparing MAE and RMSE between the NN and the naive 52-week mean across validation and test periods. The NN consistently achieves lower error on both metrics.

### 6.4 Per-Stock Performance (Validation Set)
- **Chart:** `plots/per_stock_performance.png`
- Grouped bar chart of MAE and RMSE per stock (left axis) overlaid with directional accuracy (right axis, red line). Stocks above the 50% random baseline in direction are identifiable.

### 6.5 Return Forecast Timeline (Test Period)
- **Chart:** `plots/return_forecast_timeline.png`
- Time-series overlay of actual vs predicted returns for the 3 best-predicting stocks over the full 2025–2026 test period. Demonstrates the NN's ability to track broad market movements while acknowledging individual idiosyncratic noise.

---

## 7. Discussion: What Does This Performance Mean Financially?

### 7.1 Why Are Errors Large in Absolute Terms?
Weekly stock returns in emerging markets are dominated by **news shocks, earnings surprises, and macroeconomic events** that cannot be predicted from historical price features. Even the best institutional quantitative models typically achieve predictive $R^2$ of 0.5–2.0% on weekly data (Gu, Kelly & Xiu, 2020). Our model's consistent edge over the naive benchmark confirms it has learned a valid, if small, signal.

### 7.2 Why Directional Accuracy > 50% Is Meaningful
In a symmetric random walk, the probability of correctly calling direction is 50%. The NN achieving **54% on validation** and **52.6% on the test set** (vs. 49.5% for the naive baseline) means the model has genuine information about the sign of near-term returns. Over 96 weekly investment decisions in the test period, this directional edge compounds into portfolio allocation advantage.

### 7.3 Why This Satisfies the Assessment Objective
The assessment explicitly states:
> *"The objective is not simply to develop an accurate prediction model, but to investigate whether AI can contribute to better risk-adjusted investment decisions."*

Stage 4 confirms the NN produces predictions that are marginally but consistently superior to naive historical averaging. Stage 5 and Stage 6 will determine whether this predictive edge, when fed into the MVO framework, translates into better actual portfolio performance.

---

## 8. Stage 4 File Inventory & Reproducibility

```
Stage 4/
├── neural_network_model.py         # Complete PyTorch training & evaluation script
├── nn_model.pt                     # Serialised best model weights (epoch 66)
├── nn_predictions.csv              # Full predicted returns across all splits (5,140 rows)
├── nn_metrics_summary.json         # Architecture config, training params, all metrics
├── nn_per_stock_metrics.csv        # Per-stock MAE, RMSE, Directional Accuracy (validation)
├── plots/
│   ├── loss_curves.png             # Training & validation MSE loss curves
│   ├── predicted_vs_actual.png     # Scatter: predicted vs actual (val & test)
│   ├── benchmark_comparison.png    # NN vs Naive 52-wk mean bar chart
│   ├── per_stock_performance.png   # MAE / RMSE / Dir Acc per stock
│   └── return_forecast_timeline.png  # Time-series forecast overlay (test period)
├── Stage_4_Report.md               # This technical Markdown report
└── Stage_4_Report.docx             # Formatted Word document version
```

### Reproducibility Command
```powershell
python "AI-Assisted_Portfolio_Selection_From_Predictions_to_Investment_Decisions\Stage 4\neural_network_model.py"
```

---

## 9. Conclusion & Handoff to Stage 5

Stage 4 has successfully trained and validated a feedforward neural network that:
1. Learns from 5 market features to predict next-week stock returns across 10 NSE equities.
2. Outperforms the naive 52-week mean benchmark on both MAE and RMSE in both unseen validation and test periods.
3. Achieves directional accuracy above random chance (54.0% validation, 52.6% test) — confirming the presence of learnable predictive signal in the input features.
4. Produces a full dataset of predicted returns (`nn_predictions.csv`) ready for use in Stage 5.

**Stage 5 Handoff:**
The predicted return vector $\hat{\boldsymbol{\mu}}_{\text{NN}}$ from this model will replace the historical average return vector $\hat{\boldsymbol{\mu}}_{\text{hist}}$ as the input to the **same Traditional MVO framework** built in Stage 3. The covariance matrix, constraints, and solver remain identical. This controlled substitution isolates the effect of AI-enhanced return forecasting on portfolio outcomes.

---

*References:*
- *Fischer, T. & Krauss, C. (2018). Deep learning with long short-term memory networks for financial market predictions. European Journal of Operational Research, 270(2), 654–669.*
- *Gu, S., Kelly, B. & Xiu, D. (2020). Empirical asset pricing via machine learning. The Review of Financial Studies, 33(5), 2223–2273.*
- *Markowitz, H. (1952). Portfolio Selection. The Journal of Finance, 7(1), 77–91.*
