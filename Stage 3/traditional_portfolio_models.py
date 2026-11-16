"""
Stage 3: Traditional Portfolio Selection Models
Computational Finance Group Assessment
AI-Assisted Portfolio Selection: From Predictions to Investment Decisions

This script implements classical portfolio construction and optimization strategies
without machine learning, establishing rigorous benchmarks for later stages:
1. Equal-Weight (1/N Naive Diversification) Benchmark
2. Inverse Market-Capitalization Weighted Benchmark
3. Traditional Mean-Variance Optimization (MVO) Portfolios (Markowitz, 1952):
   - Traditional MVO (Minimum Variance Profile)
   - Traditional MVO (Maximum Sharpe / Tangency Profile)
   - Traditional MVO (Quadratic Utility Maximization for risk-aversion lambda = 2, 5, 10)
4. Markowitz Efficient Frontier Construction & Feasible Investment Opportunity Set (Monte Carlo)
5. Dynamic 52-Week Rolling Estimation & Rebalancing Weight Evolution
6. Comprehensive Visualizations and Performance Metrics Export
"""

import os
import sys
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.optimize import minimize

warnings.filterwarnings('ignore')

# ---------------------------------------------------------
# 1. Directory Setup & Path Resolution
# ---------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
STAGE2_DIR = os.path.join(PROJECT_ROOT, "Stage 2")
STAGE3_DIR = SCRIPT_DIR
PLOTS_DIR = os.path.join(STAGE3_DIR, "plots")

os.makedirs(STAGE3_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

print("=" * 85)
print("STAGE 3: TRADITIONAL PORTFOLIO SELECTION MODELS (MVO BENCHMARKS)")
print(f"Stage 3 Directory: {STAGE3_DIR}")
print(f"Plots Directory:   {PLOTS_DIR}")
print("=" * 85)

# ---------------------------------------------------------
# 2. Universe Definition & Metadata
# ---------------------------------------------------------
TICKER_MAP = {
    'FEDERALBNK.NS': ('FEDERALBNK', 'Banking & Financials'),
    'MPHASIS.NS':    ('MPHASIS', 'Information Technology'),
    'IPCALAB.NS':    ('IPCALAB', 'Pharmaceuticals'),
    'MARICO.NS':     ('MARICO', 'FMCG / Consumer Goods'),
    'ASHOKLEY.NS':   ('ASHOKLEY', 'Automobiles'),
    'CUMMINSIND.NS': ('CUMMINSIND', 'Industrial Machinery'),
    'VOLTAS.NS':     ('VOLTAS', 'Consumer Durables / HVAC'),
    'TATACOMM.NS':   ('TATACOMM', 'Telecommunications'),
    'PIIND.NS':      ('PIIND', 'Agrochemicals / Chemicals'),
    'INDHOTEL.NS':   ('INDHOTEL', 'Hospitality & Services')
}

# Market Capitalization estimates in INR Crores (approximate institutional reference)
MARKET_CAPS_CR = {
    'FEDERALBNK': 48000,
    'MPHASIS':    52000,
    'IPCALAB':    32000,
    'MARICO':     85000,
    'ASHOKLEY':   68000,
    'CUMMINSIND': 102000,
    'VOLTAS':     55000,
    'TATACOMM':   53000,
    'PIIND':      58000,
    'INDHOTEL':   105000
}

# Annualized Indian Risk-Free Rate (91-day T-Bill average)
RISK_FREE_ANNUAL = 0.065  # 6.50% p.a.
RISK_FREE_WEEKLY = RISK_FREE_ANNUAL / 52.0

# ---------------------------------------------------------
# 3. Load Market Data & Returns
# ---------------------------------------------------------
raw_prices_path = os.path.join(STAGE2_DIR, "raw_weekly_prices.csv")
if not os.path.exists(raw_prices_path):
    raise FileNotFoundError(f"Could not find raw weekly prices at: {raw_prices_path}")

raw_df = pd.read_csv(raw_prices_path, index_col=0, parse_dates=True)
ticker_cols = [t for t in TICKER_MAP.keys() if t in raw_df.columns]

# Rename columns to short symbols
clean_prices = raw_df[ticker_cols].copy()
clean_prices.columns = [TICKER_MAP[t][0] for t in ticker_cols]
symbols = list(clean_prices.columns)
N_ASSETS = len(symbols)

print(f"Loaded weekly price series for {N_ASSETS} assets from {clean_prices.index.min().date()} to {clean_prices.index.max().date()}.")

# Filter baseline in-sample training period (2017-01-01 to 2022-12-31)
train_prices = clean_prices.loc['2017-01-01':'2022-12-31'].copy()
train_returns = train_prices.pct_change().dropna()

print(f"In-sample training observations: {len(train_returns)} weeks ({len(train_returns)//52} full trading years).")

# Compute baseline historical mean vector and covariance matrix
mu_train_weekly = train_returns.mean().values
sigma_train_weekly = train_returns.cov().values

# Annualized equivalents
mu_train_ann = mu_train_weekly * 52.0
sigma_train_ann = sigma_train_weekly * 52.0
std_train_ann = np.sqrt(np.diag(sigma_train_ann))

print("\nAsset Historical In-Sample Statistics (2017 - 2022):")
summary_df = pd.DataFrame({
    'Symbol': symbols,
    'Sector': [TICKER_MAP[f"{s}.NS"][1] for s in symbols],
    'Weekly Mean (%)': mu_train_weekly * 100,
    'Annualized Return (%)': mu_train_ann * 100,
    'Annualized Volatility (%)': std_train_ann * 100,
    'Historical Sharpe': (mu_train_ann - RISK_FREE_ANNUAL) / std_train_ann
}).round(2)
print(summary_df.to_string(index=False))

# ---------------------------------------------------------
# 4. Optimization Engine Setup
# ---------------------------------------------------------
# Practical Constraints as specified in assessment:
# 1. Sum of weights = 100%
# 2. No short-selling (w_i >= 0)
# 3. Maximum allocation to an individual stock is 30% (w_i <= 0.30)
WEIGHT_BOUNDS = [(0.0, 0.30) for _ in range(N_ASSETS)]
EQUALITY_CONSTRAINT = {'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0}
INITIAL_WEIGHTS = np.ones(N_ASSETS) / N_ASSETS

def calc_portfolio_performance(weights, mu, sigma, rf=RISK_FREE_WEEKLY):
    """Calculates weekly and annualized portfolio expected return, volatility, and Sharpe ratio."""
    ret_wk = np.dot(weights, mu)
    var_wk = np.dot(weights.T, np.dot(sigma, weights))
    vol_wk = np.sqrt(max(var_wk, 1e-10))
    sharpe_wk = (ret_wk - rf) / vol_wk
    
    ret_ann = ret_wk * 52.0
    vol_ann = vol_wk * np.sqrt(52.0)
    sharpe_ann = (ret_ann - RISK_FREE_ANNUAL) / vol_ann
    
    # Diversification Metrics: Herfindahl-Hirschman Index & Effective Number of Assets
    hhi = np.sum(weights ** 2)
    n_eff = 1.0 / max(hhi, 1e-6)
    
    return {
        'return_weekly': ret_wk,
        'volatility_weekly': vol_wk,
        'return_annual': ret_ann,
        'volatility_annual': vol_ann,
        'sharpe_annual': sharpe_ann,
        'hhi': hhi,
        'n_eff': n_eff
    }

# ---------------------------------------------------------
# 5. Model 1: Equal-Weight Portfolio (1/N)
# ---------------------------------------------------------
weights_ew = np.ones(N_ASSETS) / N_ASSETS
metrics_ew = calc_portfolio_performance(weights_ew, mu_train_weekly, sigma_train_weekly)

# ---------------------------------------------------------
# 6. Model 2: Inverse Market-Cap Weighted Portfolio
# ---------------------------------------------------------
raw_inv_mcaps = np.array([1.0 / MARKET_CAPS_CR[s] for s in symbols])
weights_inv_mcap = raw_inv_mcaps / np.sum(raw_inv_mcaps)

# Ensure no individual weight breaches the 30% ceiling (clip and renormalize)
if np.any(weights_inv_mcap > 0.30):
    weights_inv_mcap = np.clip(weights_inv_mcap, 0.0, 0.30)
    weights_inv_mcap = weights_inv_mcap / np.sum(weights_inv_mcap)

metrics_inv_mcap = calc_portfolio_performance(weights_inv_mcap, mu_train_weekly, sigma_train_weekly)

# ---------------------------------------------------------
# 7. Model 3: Traditional MVO (Minimum Variance Profile)
# ---------------------------------------------------------
def objective_mvo_min_var(w):
    return np.dot(w.T, np.dot(sigma_train_weekly, w))

res_mvo_min_var = minimize(
    objective_mvo_min_var,
    INITIAL_WEIGHTS,
    method='SLSQP',
    bounds=WEIGHT_BOUNDS,
    constraints=EQUALITY_CONSTRAINT,
    options={'ftol': 1e-12, 'maxiter': 1000}
)
weights_mvo_min_var = res_mvo_min_var.x
metrics_mvo_min_var = calc_portfolio_performance(weights_mvo_min_var, mu_train_weekly, sigma_train_weekly)

# ---------------------------------------------------------
# 8. Model 4: Traditional MVO (Maximum Sharpe / Tangency Profile)
# ---------------------------------------------------------
def objective_neg_sharpe(w):
    ret = np.dot(w, mu_train_weekly)
    vol = np.sqrt(np.dot(w.T, np.dot(sigma_train_weekly, w)))
    return -(ret - RISK_FREE_WEEKLY) / max(vol, 1e-8)

res_mvo_tangency = minimize(
    objective_neg_sharpe,
    INITIAL_WEIGHTS,
    method='SLSQP',
    bounds=WEIGHT_BOUNDS,
    constraints=EQUALITY_CONSTRAINT,
    options={'ftol': 1e-12, 'maxiter': 1000}
)
weights_mvo_tangency = res_mvo_tangency.x
metrics_mvo_tangency = calc_portfolio_performance(weights_mvo_tangency, mu_train_weekly, sigma_train_weekly)

# ---------------------------------------------------------
# 9. Model 5: Traditional MVO (Quadratic Utility Maximization)
# ---------------------------------------------------------
# Objective: max w^T mu - (lambda / 2) * w^T Sigma w
# Equivalently minimize: (lambda / 2) * w^T Sigma w - w^T mu
def solve_mvo_quadratic_utility(risk_aversion_lambda):
    def objective_utility(w):
        ret = np.dot(w, mu_train_weekly)
        var = np.dot(w.T, np.dot(sigma_train_weekly, w))
        return (risk_aversion_lambda / 2.0) * var - ret

    res = minimize(
        objective_utility,
        INITIAL_WEIGHTS,
        method='SLSQP',
        bounds=WEIGHT_BOUNDS,
        constraints=EQUALITY_CONSTRAINT,
        options={'ftol': 1e-12, 'maxiter': 1000}
    )
    return res.x

weights_mvo_util_2 = solve_mvo_quadratic_utility(risk_aversion_lambda=2.0)
metrics_mvo_util_2 = calc_portfolio_performance(weights_mvo_util_2, mu_train_weekly, sigma_train_weekly)

weights_mvo_util_5 = solve_mvo_quadratic_utility(risk_aversion_lambda=5.0)
metrics_mvo_util_5 = calc_portfolio_performance(weights_mvo_util_5, mu_train_weekly, sigma_train_weekly)

weights_mvo_util_10 = solve_mvo_quadratic_utility(risk_aversion_lambda=10.0)
metrics_mvo_util_10 = calc_portfolio_performance(weights_mvo_util_10, mu_train_weekly, sigma_train_weekly)

# ---------------------------------------------------------
# 10. Compile Portfolio Weights & Performance Summary
# ---------------------------------------------------------
all_weights_dict = {
    'Symbol': symbols,
    'Sector': [TICKER_MAP[f"{s}.NS"][1] for s in symbols],
    'Equal_Weight_1_N': weights_ew,
    'Inverse_Market_Cap': weights_inv_mcap,
    'Traditional_MVO_Min_Variance': weights_mvo_min_var,
    'Traditional_MVO_Max_Sharpe': weights_mvo_tangency,
    'Traditional_MVO_Utility_Lambda_2': weights_mvo_util_2,
    'Traditional_MVO_Utility_Lambda_5': weights_mvo_util_5,
    'Traditional_MVO_Utility_Lambda_10': weights_mvo_util_10
}
weights_summary_df = pd.DataFrame(all_weights_dict)
weights_summary_csv = os.path.join(STAGE3_DIR, "portfolio_weights_summary.csv")
weights_summary_df.to_csv(weights_summary_csv, index=False)
print(f"\nSaved portfolio weights summary to: {weights_summary_csv}")

strategy_metrics = [
    {'Strategy': 'Equal-Weight (1/N)', **metrics_ew},
    {'Strategy': 'Inverse Market-Cap', **metrics_inv_mcap},
    {'Strategy': 'Traditional MVO (Min Variance)', **metrics_mvo_min_var},
    {'Strategy': 'Traditional MVO (Max Sharpe Tangency)', **metrics_mvo_tangency},
    {'Strategy': 'Traditional MVO Utility (λ = 2.0)', **metrics_mvo_util_2},
    {'Strategy': 'Traditional MVO Utility (λ = 5.0)', **metrics_mvo_util_5},
    {'Strategy': 'Traditional MVO Utility (λ = 10.0)', **metrics_mvo_util_10}
]
metrics_summary_df = pd.DataFrame(strategy_metrics)
metrics_summary_csv = os.path.join(STAGE3_DIR, "portfolio_performance_metrics.csv")
metrics_summary_df.to_csv(metrics_summary_csv, index=False)
print(f"Saved performance metrics summary to: {metrics_summary_csv}")

print("\n" + "=" * 85)
print("TRADITIONAL MVO PORTFOLIO PERFORMANCE COMPARISON (IN-SAMPLE 2017-2022)")
print("=" * 85)
display_metrics = metrics_summary_df[[
    'Strategy', 'return_annual', 'volatility_annual', 'sharpe_annual', 'hhi', 'n_eff'
]].copy()
display_metrics.columns = ['Strategy', 'Ann Return (%)', 'Ann Volatility (%)', 'Sharpe Ratio', 'HHI Index', 'Eff. Assets']
display_metrics['Ann Return (%)'] *= 100
display_metrics['Ann Volatility (%)'] *= 100
print(display_metrics.round(3).to_string(index=False))

# ---------------------------------------------------------
# 11. Markowitz Efficient Frontier Construction
# ---------------------------------------------------------
print("\nTracing the Constrained Markowitz MVO Efficient Frontier...")
min_ret = metrics_mvo_min_var['return_weekly']
# Maximum constrained return achievable with individual weight <= 0.30
sorted_indices = np.argsort(mu_train_weekly)[::-1]
max_possible_weights = np.zeros(N_ASSETS)
rem = 1.0
for idx in sorted_indices:
    alloc = min(0.30, rem)
    max_possible_weights[idx] = alloc
    rem -= alloc
    if rem <= 1e-6:
        break
max_ret = np.dot(max_possible_weights, mu_train_weekly)

target_returns = np.linspace(min_ret, max_ret, 60)
frontier_vols = []
frontier_returns = []
frontier_weights = []

for target_r in target_returns:
    constraints = [
        EQUALITY_CONSTRAINT,
        {'type': 'eq', 'fun': lambda w, r=target_r: np.dot(w, mu_train_weekly) - r}
    ]
    res_front = minimize(
        objective_mvo_min_var,
        INITIAL_WEIGHTS,
        method='SLSQP',
        bounds=WEIGHT_BOUNDS,
        constraints=constraints,
        options={'ftol': 1e-12, 'maxiter': 1000}
    )
    if res_front.success:
        w_sol = res_front.x
        v_wk = np.sqrt(np.dot(w_sol.T, np.dot(sigma_train_weekly, w_sol)))
        frontier_vols.append(v_wk * np.sqrt(52.0) * 100.0)
        frontier_returns.append(target_r * 52.0 * 100.0)
        frontier_weights.append(w_sol)

frontier_df = pd.DataFrame({
    'target_return_annual_pct': frontier_returns,
    'volatility_annual_pct': frontier_vols
})
frontier_csv = os.path.join(STAGE3_DIR, "efficient_frontier_points.csv")
frontier_df.to_csv(frontier_csv, index=False)
print(f"Generated {len(frontier_returns)} optimal points on the MVO Efficient Frontier.")

# ---------------------------------------------------------
# 12. Monte Carlo Simulation of Feasible Opportunity Set
# ---------------------------------------------------------
print("Running Monte Carlo simulation (10,000 portfolios) for feasible opportunity set...")
np.random.seed(42)
N_SIMS = 10000
mc_returns = []
mc_vols = []
mc_sharpes = []

sim_count = 0
while sim_count < N_SIMS:
    raw_w = np.random.exponential(scale=1.0, size=N_ASSETS)
    w_cand = raw_w / np.sum(raw_w)
    if np.all(w_cand <= 0.30):
        ret_ann = np.dot(w_cand, mu_train_ann) * 100
        vol_ann = np.sqrt(np.dot(w_cand.T, np.dot(sigma_train_ann, w_cand))) * 100
        sr = (ret_ann / 100.0 - RISK_FREE_ANNUAL) / (vol_ann / 100.0)
        mc_returns.append(ret_ann)
        mc_vols.append(vol_ann)
        mc_sharpes.append(sr)
        sim_count += 1

# ---------------------------------------------------------
# 13. Dynamic Rolling 52-Week MVO Estimation Simulation
# ---------------------------------------------------------
print("\nSimulating Dynamic Rolling 52-Week Traditional MVO Rebalancing...")
WINDOW = 52
all_dates = clean_prices.index
rolling_records = []

for t in range(WINDOW, len(clean_prices)):
    date_t = all_dates[t]
    window_prices = clean_prices.iloc[t-WINDOW:t]
    window_rets = window_prices.pct_change().dropna()
    
    mu_roll = window_rets.mean().values
    sigma_roll = window_rets.cov().values
    
    # 1. Rolling Traditional MVO (Min Variance Profile)
    res_roll_mvo_min = minimize(
        lambda w: np.dot(w.T, np.dot(sigma_roll, w)),
        INITIAL_WEIGHTS,
        method='SLSQP',
        bounds=WEIGHT_BOUNDS,
        constraints=EQUALITY_CONSTRAINT,
        options={'ftol': 1e-9, 'maxiter': 500}
    )
    
    # 2. Rolling Traditional MVO (Max Sharpe Tangency Profile)
    res_roll_mvo_ms = minimize(
        lambda w: -(np.dot(w, mu_roll) - RISK_FREE_WEEKLY) / max(np.sqrt(np.dot(w.T, np.dot(sigma_roll, w))), 1e-8),
        INITIAL_WEIGHTS,
        method='SLSQP',
        bounds=WEIGHT_BOUNDS,
        constraints=EQUALITY_CONSTRAINT,
        options={'ftol': 1e-9, 'maxiter': 500}
    )
    
    rec = {'date': date_t}
    for i, sym in enumerate(symbols):
        rec[f"mvo_min_w_{sym}"] = res_roll_mvo_min.x[i] if res_roll_mvo_min.success else 1.0/N_ASSETS
        rec[f"mvo_ms_w_{sym}"] = res_roll_mvo_ms.x[i] if res_roll_mvo_ms.success else 1.0/N_ASSETS
    
    rolling_records.append(rec)

rolling_df = pd.DataFrame(rolling_records)
rolling_df.set_index('date', inplace=True)
rolling_csv = os.path.join(STAGE3_DIR, "rolling_weights_history.csv")
rolling_df.to_csv(rolling_csv)
print(f"Computed dynamic 52-week rolling MVO allocations across {len(rolling_df)} trading weeks.")
print(f"Saved rolling history to: {rolling_csv}")

# ---------------------------------------------------------
# 14. Publication-Quality Visualizations
# ---------------------------------------------------------
print("\nGenerating publication-grade charts with MVO designations...")
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams['font.sans-serif'] = 'Arial'
plt.rcParams['font.family'] = 'sans-serif'

# ---------------------------------------------------------
# Plot 1: Markowitz MVO Efficient Frontier
# ---------------------------------------------------------
plt.figure(figsize=(12, 8), dpi=300)

scatter = plt.scatter(
    mc_vols, mc_returns,
    c=mc_sharpes, cmap='viridis',
    alpha=0.25, s=12, label='Feasible Portfolios (Monte Carlo, w ≤ 30%)'
)
cbar = plt.colorbar(scatter)
cbar.set_label('Sharpe Ratio (Rf = 6.5%)', fontsize=11)

plt.plot(
    frontier_vols, frontier_returns,
    color='crimson', linewidth=3.2, linestyle='-',
    label='Traditional MVO Efficient Frontier (Markowitz, 1952)'
)

# Plot Individual Equities
for i, sym in enumerate(symbols):
    plt.scatter(
        std_train_ann[i] * 100, mu_train_ann[i] * 100,
        color='dimgray', s=80, edgecolors='black', zorder=5
    )
    plt.text(
        std_train_ann[i] * 100 + 0.4, mu_train_ann[i] * 100 - 0.2,
        sym, fontsize=8.5, fontweight='bold', color='#2D3748', zorder=6
    )

# Highlight Key Portfolios
# 1. Traditional MVO (Min Variance)
mvo_min_vol = metrics_mvo_min_var['volatility_annual'] * 100
mvo_min_ret = metrics_mvo_min_var['return_annual'] * 100
plt.scatter(mvo_min_vol, mvo_min_ret, color='#3182CE', s=220, edgecolors='black', marker='o', zorder=7,
            label=f"Traditional MVO (Min Variance: Vol {mvo_min_vol:.1f}%, Ret {mvo_min_ret:.1f}%)")

# 2. Traditional MVO (Max Sharpe Tangency)
mvo_ms_vol = metrics_mvo_tangency['volatility_annual'] * 100
mvo_ms_ret = metrics_mvo_tangency['return_annual'] * 100
plt.scatter(mvo_ms_vol, mvo_ms_ret, color='#D69E2E', s=240, edgecolors='black', marker='*', zorder=7,
            label=f"Traditional MVO (Max Sharpe Tangency: Vol {mvo_ms_vol:.1f}%, Ret {mvo_ms_ret:.1f}%, SR {metrics_mvo_tangency['sharpe_annual']:.2f})")

# 3. Equal-Weight (1/N)
ew_vol = metrics_ew['volatility_annual'] * 100
ew_ret = metrics_ew['return_annual'] * 100
plt.scatter(ew_vol, ew_ret, color='#E53E3E', s=180, edgecolors='black', marker='s', zorder=7,
            label=f"Equal-Weight 1/N Benchmark (Vol {ew_vol:.1f}%, Ret {ew_ret:.1f}%)")

# 4. Inverse Market-Cap
inv_vol = metrics_inv_mcap['volatility_annual'] * 100
inv_ret = metrics_inv_mcap['return_annual'] * 100
plt.scatter(inv_vol, inv_ret, color='#805AD5', s=180, edgecolors='black', marker='D', zorder=7,
            label=f"Inverse Market-Cap Benchmark (Vol {inv_vol:.1f}%, Ret {inv_ret:.1f}%)")

# Capital Allocation Line (CAL)
cal_vols = np.linspace(0, max(frontier_vols), 50)
cal_returns = (RISK_FREE_ANNUAL + metrics_mvo_tangency['sharpe_annual'] * (cal_vols / 100.0)) * 100.0
plt.plot(cal_vols, cal_returns, color='goldenrod', linestyle='--', linewidth=1.8, alpha=0.85, label='Capital Allocation Line (CAL)')

plt.title("Constrained Traditional MVO Efficient Frontier & Benchmarks (2017–2022)", fontsize=14, fontweight='bold', pad=14)
plt.xlabel("Annualized Volatility (%)", fontsize=12)
plt.ylabel("Annualized Expected Return (%)", fontsize=12)
plt.xlim(12, 45)
plt.ylim(8, 38)
plt.legend(loc='upper left', frameon=True, framealpha=0.92, fontsize=9)
plt.tight_layout()
p1_path = os.path.join(PLOTS_DIR, "efficient_frontier.png")
plt.savefig(p1_path)
plt.close()
print(f"  [1/5] Generated: {p1_path}")

# ---------------------------------------------------------
# Plot 2: Portfolio Weights Comparison (Grouped Bar Chart)
# ---------------------------------------------------------
fig, ax = plt.subplots(figsize=(14, 7), dpi=300)
strategy_keys = ['Equal_Weight_1_N', 'Inverse_Market_Cap', 'Traditional_MVO_Min_Variance', 'Traditional_MVO_Max_Sharpe', 'Traditional_MVO_Utility_Lambda_2']
strategy_labels = ['Equal-Weight (1/N)', 'Inverse Market-Cap', 'Traditional MVO (Min Variance)', 'Traditional MVO (Max Sharpe)', 'Traditional MVO Utility (λ = 2.0)']
colors = ['#4A5568', '#805AD5', '#3182CE', '#D69E2E', '#38A169']

x = np.arange(N_ASSETS)
width = 0.16

for idx, (strat, label, col) in enumerate(zip(strategy_keys, strategy_labels, colors)):
    w_vals = weights_summary_df[strat].values * 100.0
    rects = ax.bar(x + (idx - 2) * width, w_vals, width, label=label, color=col, alpha=0.9, edgecolor='black', linewidth=0.6)

ax.axhline(30, color='red', linestyle='--', linewidth=1.5, alpha=0.7, label='Max Allocation Ceiling (30%)')
ax.axhline(10, color='gray', linestyle=':', linewidth=1.2, alpha=0.6, label='Equal-Weight Baseline (10%)')

ax.set_title("Asset Allocation Weights Across Traditional MVO Models (10 Indian Equities)", fontsize=14, fontweight='bold', pad=14)
ax.set_xlabel("NSE Stock Universe", fontsize=12)
ax.set_ylabel("Portfolio Weight (%)", fontsize=12)
ax.set_xticks(x)
ax.set_xticklabels(symbols, rotation=25, ha='right', fontsize=10, fontweight='semibold')
ax.set_ylim(0, 35)
ax.legend(loc='upper right', frameon=True, fontsize=9.5)
plt.tight_layout()
p2_path = os.path.join(PLOTS_DIR, "portfolio_weights_comparison.png")
plt.savefig(p2_path)
plt.close()
print(f"  [2/5] Generated: {p2_path}")

# ---------------------------------------------------------
# Plot 3: Dynamic 52-Week Rolling MVO Weights Evolution
# ---------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), dpi=300, sharex=True)
palette = sns.color_palette("tab10", N_ASSETS)

# Area plot for MVO Min Variance weights
mvo_min_cols = [f"mvo_min_w_{sym}" for sym in symbols]
ax1.stackplot(rolling_df.index, [rolling_df[c] * 100 for c in mvo_min_cols], labels=symbols, colors=palette, alpha=0.85)
ax1.set_title("Dynamic 52-Week Rolling Weights: Traditional MVO (Minimum Variance Profile)", fontsize=13, fontweight='bold', pad=10)
ax1.set_ylabel("Allocation Weight (%)", fontsize=11)
ax1.set_ylim(0, 100)
ax1.legend(loc='upper left', bbox_to_anchor=(1.01, 1), fontsize=8.5, frameon=True)

# Area plot for MVO Max Sharpe weights
mvo_ms_cols = [f"mvo_ms_w_{sym}" for sym in symbols]
ax2.stackplot(rolling_df.index, [rolling_df[c] * 100 for c in mvo_ms_cols], labels=symbols, colors=palette, alpha=0.85)
ax2.set_title("Dynamic 52-Week Rolling Weights: Traditional MVO (Maximum Sharpe Profile)", fontsize=13, fontweight='bold', pad=10)
ax2.set_xlabel("Trading Date", fontsize=11)
ax2.set_ylabel("Allocation Weight (%)", fontsize=11)
ax2.set_ylim(0, 100)

plt.tight_layout()
p3_path = os.path.join(PLOTS_DIR, "rolling_weights_evolution.png")
plt.savefig(p3_path)
plt.close()
print(f"  [3/5] Generated: {p3_path}")

# ---------------------------------------------------------
# Plot 4: Risk, Return, and Diversification Comparison
# ---------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=300)

strat_names = [m['Strategy'] for m in strategy_metrics]
ann_rets = [m['return_annual'] * 100 for m in strategy_metrics]
ann_vols = [m['volatility_annual'] * 100 for m in strategy_metrics]
sharpes  = [m['sharpe_annual'] for m in strategy_metrics]
n_effs   = [m['n_eff'] for m in strategy_metrics]

axes[0, 0].barh(strat_names, ann_rets, color='#2B6CB0', edgecolor='black')
axes[0, 0].set_title("Annualized Expected Return (%)", fontweight='bold')
axes[0, 0].set_xlabel("Return (%)")

axes[0, 1].barh(strat_names, ann_vols, color='#C53030', edgecolor='black')
axes[0, 1].set_title("Annualized Volatility / Risk (%)", fontweight='bold')
axes[0, 1].set_xlabel("Volatility (%)")

axes[1, 0].barh(strat_names, sharpes, color='#D69E2E', edgecolor='black')
axes[1, 0].axvline(0, color='gray', linestyle='--')
axes[1, 0].set_title("Sharpe Ratio (Rf = 6.5%)", fontweight='bold')
axes[1, 0].set_xlabel("Sharpe Ratio")

axes[1, 1].barh(strat_names, n_effs, color='#38A169', edgecolor='black')
axes[1, 1].axvline(10, color='red', linestyle='--', label='Max Diversification (10 Assets)')
axes[1, 1].set_title("Effective Number of Assets (N_eff = 1 / HHI)", fontweight='bold')
axes[1, 1].set_xlabel("Effective Assets")
axes[1, 1].legend(loc='lower right', fontsize=8.5)

plt.suptitle("Quantitative Performance & Diversification Profile Across Traditional MVO Models", fontsize=14, fontweight='bold', y=0.98)
plt.tight_layout()
p4_path = os.path.join(PLOTS_DIR, "risk_return_comparison.png")
plt.savefig(p4_path)
plt.close()
print(f"  [4/5] Generated: {p4_path}")

# ---------------------------------------------------------
# Plot 5: Covariance & Correlation Structure
# ---------------------------------------------------------
fig, (ax_corr, ax_cov) = plt.subplots(1, 2, figsize=(16, 7), dpi=300)

corr_train = train_returns.corr()
cov_ann_pct = (sigma_train_ann * 10000).round(1)

sns.heatmap(corr_train, annot=True, fmt=".2f", cmap="Blues", ax=ax_corr, cbar_kws={'label': 'Correlation'})
ax_corr.set_title("Pairwise Return Correlation Matrix (2017–2022)", fontsize=12, fontweight='bold', pad=10)

sns.heatmap(cov_ann_pct, annot=True, fmt=".0f", cmap="YlOrRd", ax=ax_cov,
            xticklabels=symbols, yticklabels=symbols, cbar_kws={'label': 'Covariance (bps)'})
ax_cov.set_title("Annualized Return Covariance Matrix (bps)", fontsize=12, fontweight='bold', pad=10)

plt.tight_layout()
p5_path = os.path.join(PLOTS_DIR, "covariance_correlation_structure.png")
plt.savefig(p5_path)
plt.close()
print(f"  [5/5] Generated: {p5_path}")

print("=" * 85)
print("STAGE 3 TRADITIONAL MVO PORTFOLIO MODEL EXECUTION COMPLETED SUCCESSFULLY!")
print("=" * 85)
