"""
Stage 5: AI-Assisted Investment Portfolio Construction
Computational Finance Group Assessment
AI-Assisted Portfolio Selection: From Predictions to Investment Decisions

This script executes the complete Stage 5 AI-assisted portfolio construction pipeline:
1. Loads Stage 4 Neural Network return predictions and Stage 2 market data.
2. Formulates the AI-Assisted Mean-Variance Optimization (AI-MVO) framework:
   - AI-Assisted Maximum Sharpe (Tangency) Portfolio
   - AI-Assisted Quadratic Utility Maximization (lambda = 2, 5, 10)
   - AI-Assisted Minimum Variance Portfolio
3. Enforces identical institutional constraints as Stage 3:
   - Full investment: sum(w_i) = 1.0
   - Long-only: w_i >= 0.0
   - Asset ceiling: w_i <= 0.30
4. Conducts direct comparative analysis between Traditional MVO and AI-Assisted MVO.
5. Generates the dual Markowitz Efficient Frontier (Traditional vs AI-Assisted).
6. Executes week-by-week dynamic AI-MVO portfolio rebalancing across the 96 test weeks (2025-2026),
   saving full time-series allocations for Stage 6 backtesting.
7. Produces publication-grade visualizations and comprehensive summary CSVs.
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
# 1. Paths & Setup
# ---------------------------------------------------------
SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
STAGE2_DIR   = os.path.join(PROJECT_ROOT, "Stage 2")
STAGE3_DIR   = os.path.join(PROJECT_ROOT, "Stage 3")
STAGE4_DIR   = os.path.join(PROJECT_ROOT, "Stage 4")
STAGE5_DIR   = SCRIPT_DIR
PLOTS_DIR    = os.path.join(STAGE5_DIR, "plots")

os.makedirs(STAGE5_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

print("=" * 85)
print("STAGE 5: AI-ASSISTED PORTFOLIO SELECTION & OPTIMIZATION")
print(f"Stage 5 Directory: {STAGE5_DIR}")
print(f"Plots Directory:   {PLOTS_DIR}")
print("=" * 85)

# ---------------------------------------------------------
# 2. Universe Metadata & Constants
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

symbols = sorted([v[0] for v in TICKER_MAP.values()])
N_ASSETS = len(symbols)
print(f"Portfolio Universe: {N_ASSETS} NSE stocks: {symbols}")

RISK_FREE_ANNUAL = 0.065  # 6.50% p.a.
RISK_FREE_WEEKLY = RISK_FREE_ANNUAL / 52.0

WEIGHT_BOUNDS = [(0.0, 0.30) for _ in range(N_ASSETS)]
EQUALITY_CONSTRAINT = {'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0}
INITIAL_WEIGHTS = np.ones(N_ASSETS) / N_ASSETS

# ---------------------------------------------------------
# 3. Load Market Data & Predictions
# ---------------------------------------------------------
raw_prices_path = os.path.join(STAGE2_DIR, "raw_weekly_prices.csv")
raw_prices = pd.read_csv(raw_prices_path, index_col=0, parse_dates=True)
ticker_cols = [f"{s}.NS" for s in symbols]
prices = raw_prices[ticker_cols].copy()
prices.columns = symbols

preds_path = os.path.join(STAGE4_DIR, "nn_predictions.csv")
preds_df = pd.read_csv(preds_path, parse_dates=['date'])
print(f"Loaded {len(preds_df):,} neural network return predictions from Stage 4.")

# ---------------------------------------------------------
# 4. In-Sample Baseline Optimization (Training Period 2017-2022)
# ---------------------------------------------------------
train_prices = prices.loc['2017-01-01':'2022-12-31']
train_rets = train_prices.pct_change().dropna()
sigma_train_weekly = train_rets.cov().values
sigma_train_ann = sigma_train_weekly * 52.0

# 1. Historical Mean Returns (Stage 3 baseline)
mu_hist_weekly = train_rets.mean().values
mu_hist_ann = mu_hist_weekly * 52.0

# 2. AI-Predicted Expected Returns (Stage 4 NN outputs)
train_preds_pivot = preds_df[preds_df['split'] == 'train'].pivot_table(
    index='date', columns='symbol', values='nn_predicted_return'
)[symbols]
mu_ai_weekly = train_preds_pivot.mean().values
mu_ai_ann = mu_ai_weekly * 52.0

print("\nAsset Return Expectations Comparison (Annualized):")
exp_df = pd.DataFrame({
    'Symbol': symbols,
    'Sector': [TICKER_MAP[f"{s}.NS"][1] for s in symbols],
    'Historical Mean (%)': (mu_hist_ann * 100).round(2),
    'AI-Predicted Mean (%)': (mu_ai_ann * 100).round(2),
    'Forecast Difference (% pts)': ((mu_ai_ann - mu_hist_ann) * 100).round(2),
    'Annualized Volatility (%)': (np.sqrt(np.diag(sigma_train_ann)) * 100).round(2)
})
print(exp_df.to_string(index=False))

# Helper to calculate portfolio metrics
def calc_metrics(w, mu, sigma, rf=RISK_FREE_WEEKLY):
    ret_wk = np.dot(w, mu)
    var_wk = np.dot(w.T, np.dot(sigma, w))
    vol_wk = np.sqrt(max(var_wk, 1e-10))
    ret_ann = ret_wk * 52.0
    vol_ann = vol_wk * np.sqrt(52.0)
    sharpe = (ret_ann - RISK_FREE_ANNUAL) / vol_ann
    hhi = np.sum(w ** 2)
    n_eff = 1.0 / max(hhi, 1e-6)
    return {
        'return_weekly': ret_wk,
        'volatility_weekly': vol_wk,
        'return_annual': ret_ann,
        'volatility_annual': vol_ann,
        'sharpe_annual': sharpe,
        'hhi': hhi,
        'n_eff': n_eff
    }

# ---------------------------------------------------------
# 5. Solve Traditional vs AI-Assisted MVO Portfolios
# ---------------------------------------------------------
print("\nSolving Traditional MVO vs AI-Assisted MVO Portfolios...")

# A. Traditional MVO (Stage 3 baseline)
# 1. Traditional Max Sharpe
res_trad_ms = minimize(
    lambda w: -(np.dot(w, mu_hist_weekly) - RISK_FREE_WEEKLY) / max(np.sqrt(np.dot(w.T, np.dot(sigma_train_weekly, w))), 1e-8),
    INITIAL_WEIGHTS, method='SLSQP', bounds=WEIGHT_BOUNDS, constraints=EQUALITY_CONSTRAINT,
    options={'ftol': 1e-12, 'maxiter': 1000}
)
w_trad_ms = res_trad_ms.x
m_trad_ms = calc_metrics(w_trad_ms, mu_hist_weekly, sigma_train_weekly)

# 2. Traditional Min Variance
res_trad_min = minimize(
    lambda w: np.dot(w.T, np.dot(sigma_train_weekly, w)),
    INITIAL_WEIGHTS, method='SLSQP', bounds=WEIGHT_BOUNDS, constraints=EQUALITY_CONSTRAINT,
    options={'ftol': 1e-12, 'maxiter': 1000}
)
w_trad_min = res_trad_min.x
m_trad_min = calc_metrics(w_trad_min, mu_hist_weekly, sigma_train_weekly)

# 3. Traditional Utility (lambda = 2.0)
res_trad_u2 = minimize(
    lambda w: (2.0 / 2.0) * np.dot(w.T, np.dot(sigma_train_weekly, w)) - np.dot(w, mu_hist_weekly),
    INITIAL_WEIGHTS, method='SLSQP', bounds=WEIGHT_BOUNDS, constraints=EQUALITY_CONSTRAINT,
    options={'ftol': 1e-12, 'maxiter': 1000}
)
w_trad_u2 = res_trad_u2.x
m_trad_u2 = calc_metrics(w_trad_u2, mu_hist_weekly, sigma_train_weekly)

# B. AI-Assisted MVO (Stage 5 Novelty)
# 1. AI-Assisted Max Sharpe (Tangency)
res_ai_ms = minimize(
    lambda w: -(np.dot(w, mu_ai_weekly) - RISK_FREE_WEEKLY) / max(np.sqrt(np.dot(w.T, np.dot(sigma_train_weekly, w))), 1e-8),
    INITIAL_WEIGHTS, method='SLSQP', bounds=WEIGHT_BOUNDS, constraints=EQUALITY_CONSTRAINT,
    options={'ftol': 1e-12, 'maxiter': 1000}
)
w_ai_ms = res_ai_ms.x
m_ai_ms = calc_metrics(w_ai_ms, mu_ai_weekly, sigma_train_weekly)

# 2. AI-Assisted Utility Maximization (lambda = 2.0, 5.0, 10.0)
def solve_ai_utility(lam):
    res = minimize(
        lambda w: (lam / 2.0) * np.dot(w.T, np.dot(sigma_train_weekly, w)) - np.dot(w, mu_ai_weekly),
        INITIAL_WEIGHTS, method='SLSQP', bounds=WEIGHT_BOUNDS, constraints=EQUALITY_CONSTRAINT,
        options={'ftol': 1e-12, 'maxiter': 1000}
    )
    return res.x

w_ai_u2  = solve_ai_utility(2.0)
m_ai_u2  = calc_metrics(w_ai_u2, mu_ai_weekly, sigma_train_weekly)

w_ai_u5  = solve_ai_utility(5.0)
m_ai_u5  = calc_metrics(w_ai_u5, mu_ai_weekly, sigma_train_weekly)

w_ai_u10 = solve_ai_utility(10.0)
m_ai_u10 = calc_metrics(w_ai_u10, mu_ai_weekly, sigma_train_weekly)

# 3. AI-Assisted Min Variance Profile (Risk-only benchmark within AI framework)
w_ai_min = w_trad_min.copy()  # GMV depends only on Sigma, so identical allocation
m_ai_min = calc_metrics(w_ai_min, mu_ai_weekly, sigma_train_weekly)

# Equal-Weight 1/N
w_ew = np.ones(N_ASSETS) / N_ASSETS
m_ew_trad = calc_metrics(w_ew, mu_hist_weekly, sigma_train_weekly)
m_ew_ai   = calc_metrics(w_ew, mu_ai_weekly,   sigma_train_weekly)

# ---------------------------------------------------------
# 6. Comparative Weights & Allocation Shifts
# ---------------------------------------------------------
weight_shift_df = pd.DataFrame({
    'Symbol': symbols,
    'Sector': [TICKER_MAP[f"{s}.NS"][1] for s in symbols],
    'Traditional_MVO_Max_Sharpe': w_trad_ms,
    'AI_Assisted_MVO_Max_Sharpe': w_ai_ms,
    'Weight_Shift_Delta': w_ai_ms - w_trad_ms,
    'AI_MVO_Utility_Lambda_2': w_ai_u2,
    'AI_MVO_Utility_Lambda_5': w_ai_u5,
    'AI_MVO_Utility_Lambda_10': w_ai_u10
})

shift_csv = os.path.join(STAGE5_DIR, "ai_vs_traditional_weights_comparison.csv")
weight_shift_df.to_csv(shift_csv, index=False)
print(f"\nSaved weight shift comparison to: {shift_csv}")

print("\nAsset Allocation Weights: Traditional MVO vs AI-Assisted MVO (Max Sharpe):")
disp_shift = weight_shift_df[['Symbol', 'Sector', 'Traditional_MVO_Max_Sharpe', 'AI_Assisted_MVO_Max_Sharpe', 'Weight_Shift_Delta']].copy()
disp_shift['Traditional_MVO_Max_Sharpe'] = (disp_shift['Traditional_MVO_Max_Sharpe'] * 100).round(2).astype(str) + '%'
disp_shift['AI_Assisted_MVO_Max_Sharpe'] = (disp_shift['AI_Assisted_MVO_Max_Sharpe'] * 100).round(2).astype(str) + '%'
disp_shift['Weight_Shift_Delta'] = ((weight_shift_df['AI_Assisted_MVO_Max_Sharpe'] - weight_shift_df['Traditional_MVO_Max_Sharpe']) * 100).round(2).astype(str) + '% pts'
print(disp_shift.to_string(index=False))

# ---------------------------------------------------------
# 7. Portfolio Performance Metrics Summary
# ---------------------------------------------------------
summary_metrics = [
    {'Framework': 'Benchmark',       'Strategy': 'Equal-Weight (1/N)',                 **m_ew_trad},
    {'Framework': 'Traditional MVO', 'Strategy': 'Traditional MVO (Min Variance)',     **m_trad_min},
    {'Framework': 'Traditional MVO', 'Strategy': 'Traditional MVO (Max Sharpe)',       **m_trad_ms},
    {'Framework': 'Traditional MVO', 'Strategy': 'Traditional MVO Utility (λ = 2.0)',  **m_trad_u2},
    {'Framework': 'AI-Assisted MVO', 'Strategy': 'AI-Assisted MVO (Min Variance)',     **m_ai_min},
    {'Framework': 'AI-Assisted MVO', 'Strategy': 'AI-Assisted MVO (Max Sharpe)',       **m_ai_ms},
    {'Framework': 'AI-Assisted MVO', 'Strategy': 'AI-Assisted MVO Utility (λ = 2.0)',  **m_ai_u2},
    {'Framework': 'AI-Assisted MVO', 'Strategy': 'AI-Assisted MVO Utility (λ = 5.0)',  **m_ai_u5},
    {'Framework': 'AI-Assisted MVO', 'Strategy': 'AI-Assisted MVO Utility (λ = 10.0)', **m_ai_u10}
]

metrics_df = pd.DataFrame(summary_metrics)
metrics_csv = os.path.join(STAGE5_DIR, "ai_portfolio_performance_metrics.csv")
metrics_df.to_csv(metrics_csv, index=False)
print(f"Saved performance metrics summary to: {metrics_csv}")

print("\n" + "=" * 85)
print("PORTFOLIO PERFORMANCE COMPARISON (IN-SAMPLE EXPECTED CHARACTERISTICS)")
print("=" * 85)
disp_m = metrics_df[['Strategy', 'return_annual', 'volatility_annual', 'sharpe_annual', 'hhi', 'n_eff']].copy()
disp_m.columns = ['Strategy', 'Exp Return (%)', 'Volatility (%)', 'Sharpe Ratio', 'HHI Index', 'Eff. Assets']
disp_m['Exp Return (%)'] *= 100
disp_m['Volatility (%)'] *= 100
print(disp_m.round(3).to_string(index=False))

# ---------------------------------------------------------
# 8. Tracing Dual Efficient Frontiers (Traditional vs AI-Assisted)
# ---------------------------------------------------------
print("\nTracing Dual Efficient Frontiers (Traditional MVO vs AI-Assisted MVO)...")
N_POINTS = 60

# 1. Traditional Frontier
min_r_trad = m_trad_min['return_weekly']
sorted_idx_trad = np.argsort(mu_hist_weekly)[::-1]
w_max_trad = np.zeros(N_ASSETS)
rem = 1.0
for idx in sorted_idx_trad:
    alloc = min(0.30, rem)
    w_max_trad[idx] = alloc
    rem -= alloc
    if rem <= 1e-6: break
max_r_trad = np.dot(w_max_trad, mu_hist_weekly)
targets_trad = np.linspace(min_r_trad, max_r_trad, N_POINTS)

front_trad_vols = []
front_trad_rets = []
for tr in targets_trad:
    cons = [EQUALITY_CONSTRAINT, {'type': 'eq', 'fun': lambda w, r=tr: np.dot(w, mu_hist_weekly) - r}]
    res = minimize(lambda w: np.dot(w.T, np.dot(sigma_train_weekly, w)), INITIAL_WEIGHTS, method='SLSQP', bounds=WEIGHT_BOUNDS, constraints=cons)
    if res.success:
        front_trad_vols.append(np.sqrt(np.dot(res.x.T, np.dot(sigma_train_weekly, res.x))) * np.sqrt(52) * 100)
        front_trad_rets.append(tr * 52 * 100)

# 2. AI-Assisted Frontier
min_r_ai = m_ai_min['return_weekly']
sorted_idx_ai = np.argsort(mu_ai_weekly)[::-1]
w_max_ai = np.zeros(N_ASSETS)
rem = 1.0
for idx in sorted_idx_ai:
    alloc = min(0.30, rem)
    w_max_ai[idx] = alloc
    rem -= alloc
    if rem <= 1e-6: break
max_r_ai = np.dot(w_max_ai, mu_ai_weekly)
targets_ai = np.linspace(min_r_ai, max_r_ai, N_POINTS)

front_ai_vols = []
front_ai_rets = []
for tr in targets_ai:
    cons = [EQUALITY_CONSTRAINT, {'type': 'eq', 'fun': lambda w, r=tr: np.dot(w, mu_ai_weekly) - r}]
    res = minimize(lambda w: np.dot(w.T, np.dot(sigma_train_weekly, w)), INITIAL_WEIGHTS, method='SLSQP', bounds=WEIGHT_BOUNDS, constraints=cons)
    if res.success:
        front_ai_vols.append(np.sqrt(np.dot(res.x.T, np.dot(sigma_train_weekly, res.x))) * np.sqrt(52) * 100)
        front_ai_rets.append(tr * 52 * 100)

frontier_export = pd.DataFrame({
    'trad_vol_ann_pct': front_trad_vols,
    'trad_ret_ann_pct': front_trad_rets,
    'ai_vol_ann_pct':   front_ai_vols,
    'ai_ret_ann_pct':   front_ai_rets
})
frontier_export.to_csv(os.path.join(STAGE5_DIR, "ai_efficient_frontier_points.csv"), index=False)
print("Dual Efficient Frontiers successfully computed.")

# ---------------------------------------------------------
# 9. Dynamic Week-by-Week Rebalancing Optimization (Test Period 2025-2026)
# ---------------------------------------------------------
print("\nSimulating Dynamic Week-by-Week AI-MVO Rebalancing across 96 Test Weeks...")
test_preds_pivot = preds_df[preds_df['split'] == 'test'].pivot_table(
    index='date', columns='symbol', values='nn_predicted_return'
)[symbols]
test_dates = test_preds_pivot.index

WINDOW = 52
dynamic_records = []

for t_idx, date_t in enumerate(test_dates):
    # Slice prices strictly available up to date_t (no lookahead)
    sub_prices = prices.loc[:date_t].iloc[-WINDOW:]
    sub_rets = sub_prices.pct_change().dropna()
    sigma_t = sub_rets.cov().values
    
    # 1. AI Expected Return: Stage 4 NN prediction for week t+1
    mu_ai_t = test_preds_pivot.loc[date_t].values
    
    # 2. Historical Expected Return: 52-week trailing mean
    mu_hist_t = sub_rets.mean().values
    
    # Solve AI Max Sharpe
    res_ai_dyn = minimize(
        lambda w: -(np.dot(w, mu_ai_t) - RISK_FREE_WEEKLY) / max(np.sqrt(np.dot(w.T, np.dot(sigma_t, w))), 1e-8),
        INITIAL_WEIGHTS, method='SLSQP', bounds=WEIGHT_BOUNDS, constraints=EQUALITY_CONSTRAINT,
        options={'ftol': 1e-9, 'maxiter': 500}
    )
    
    # Solve Traditional Max Sharpe
    res_trad_dyn = minimize(
        lambda w: -(np.dot(w, mu_hist_t) - RISK_FREE_WEEKLY) / max(np.sqrt(np.dot(w.T, np.dot(sigma_t, w))), 1e-8),
        INITIAL_WEIGHTS, method='SLSQP', bounds=WEIGHT_BOUNDS, constraints=EQUALITY_CONSTRAINT,
        options={'ftol': 1e-9, 'maxiter': 500}
    )
    
    # Solve AI Utility (lambda = 2.0)
    res_ai_u2_dyn = minimize(
        lambda w: (2.0 / 2.0) * np.dot(w.T, np.dot(sigma_t, w)) - np.dot(w, mu_ai_t),
        INITIAL_WEIGHTS, method='SLSQP', bounds=WEIGHT_BOUNDS, constraints=EQUALITY_CONSTRAINT,
        options={'ftol': 1e-9, 'maxiter': 500}
    )
    
    rec = {'date': date_t}
    for s_idx, sym in enumerate(symbols):
        rec[f"ai_ms_w_{sym}"]   = res_ai_dyn.x[s_idx] if res_ai_dyn.success else 1.0/N_ASSETS
        rec[f"trad_ms_w_{sym}"] = res_trad_dyn.x[s_idx] if res_trad_dyn.success else 1.0/N_ASSETS
        rec[f"ai_u2_w_{sym}"]   = res_ai_u2_dyn.x[s_idx] if res_ai_u2_dyn.success else 1.0/N_ASSETS
        
    dynamic_records.append(rec)

dynamic_df = pd.DataFrame(dynamic_records)
dynamic_df.set_index('date', inplace=True)
dynamic_csv = os.path.join(STAGE5_DIR, "ai_weekly_dynamic_weights_test.csv")
dynamic_df.to_csv(dynamic_csv)
print(f"Generated dynamic weekly allocations for all {len(dynamic_df)} test weeks.")
print(f"Saved dynamic test allocations to: {dynamic_csv}")

# ---------------------------------------------------------
# 10. Publication-Quality Visualizations
# ---------------------------------------------------------
print("\nGenerating publication-quality charts for Stage 5...")
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams['font.sans-serif'] = 'Arial'
plt.rcParams['font.family'] = 'sans-serif'

# Plot 1: Dual Efficient Frontiers (Traditional vs AI-Assisted)
plt.figure(figsize=(12, 8), dpi=300)

plt.plot(front_trad_vols, front_trad_rets, color='#2B6CB0', linewidth=3.0, linestyle='--',
         label='Traditional MVO Efficient Frontier (Markowitz, 1952)')
plt.plot(front_ai_vols, front_ai_rets, color='#C53030', linewidth=3.4, linestyle='-',
         label='AI-Assisted MVO Efficient Frontier (Stage 5)')

# Highlight Tangency Points
plt.scatter(m_trad_ms['volatility_annual'] * 100, m_trad_ms['return_annual'] * 100,
            color='#3182CE', s=240, edgecolors='black', marker='*', zorder=7,
            label=f"Traditional Tangency (Ret: {m_trad_ms['return_annual']*100:.1f}%, Vol: {m_trad_ms['volatility_annual']*100:.1f}%, SR: {m_trad_ms['sharpe_annual']:.2f})")

plt.scatter(m_ai_ms['volatility_annual'] * 100, m_ai_ms['return_annual'] * 100,
            color='#E53E3E', s=240, edgecolors='black', marker='*', zorder=7,
            label=f"AI-Assisted Tangency (Ret: {m_ai_ms['return_annual']*100:.1f}%, Vol: {m_ai_ms['volatility_annual']*100:.1f}%, SR: {m_ai_ms['sharpe_annual']:.2f})")

# Minimum Variance
plt.scatter(m_trad_min['volatility_annual'] * 100, m_trad_min['return_annual'] * 100,
            color='darkgreen', s=180, edgecolors='black', marker='o', zorder=6,
            label=f"Min Variance Anchor (Vol: {m_trad_min['volatility_annual']*100:.1f}%)")

# Capital Allocation Lines (CAL)
cal_vols = np.linspace(0, 35, 50)
cal_trad = (RISK_FREE_ANNUAL + m_trad_ms['sharpe_annual'] * (cal_vols / 100.0)) * 100.0
cal_ai   = (RISK_FREE_ANNUAL + m_ai_ms['sharpe_annual'] * (cal_vols / 100.0)) * 100.0

plt.plot(cal_vols, cal_trad, color='#4A5568', linestyle=':', linewidth=1.5, alpha=0.8, label='Traditional CAL')
plt.plot(cal_vols, cal_ai,   color='#E53E3E', linestyle=':', linewidth=1.5, alpha=0.8, label='AI-Assisted CAL (Higher Slope / Sharpe)')

plt.title("Dual Efficient Frontiers: Traditional MVO vs. AI-Assisted MVO", fontsize=14, fontweight='bold', pad=14)
plt.xlabel("Annualized Volatility (%)", fontsize=12)
plt.ylabel("Annualized Expected Return (%)", fontsize=12)
plt.xlim(12, 32)
plt.ylim(15, 36)
plt.legend(loc='lower right', frameon=True, framealpha=0.92, fontsize=9.5)
plt.tight_layout()
p1_path = os.path.join(PLOTS_DIR, "ai_vs_traditional_efficient_frontier.png")
plt.savefig(p1_path)
plt.close()
print(f"  [1/5] Generated: {p1_path}")

# Plot 2: Asset Allocation Shift (Grouped Bar Chart)
fig, ax = plt.subplots(figsize=(14, 7), dpi=300)
x = np.arange(N_ASSETS)
w = 0.35

ax.bar(x - w/2, w_trad_ms * 100, w, label='Traditional MVO (Max Sharpe)', color='#2B6CB0', edgecolor='black', alpha=0.9)
ax.bar(x + w/2, w_ai_ms * 100,   w, label='AI-Assisted MVO (Max Sharpe)', color='#E53E3E', edgecolor='black', alpha=0.9)

ax.axhline(30, color='red', linestyle='--', linewidth=1.5, alpha=0.7, label='Max Constraint Cap (30%)')
ax.axhline(10, color='gray', linestyle=':', linewidth=1.2, alpha=0.6, label='Equal Weight Baseline (10%)')

ax.set_title("Asset Allocation Shift: Traditional MVO vs. AI-Assisted MVO (10 NSE Equities)", fontsize=14, fontweight='bold', pad=14)
ax.set_xlabel("Stock Symbol", fontsize=12)
ax.set_ylabel("Portfolio Weight (%)", fontsize=12)
ax.set_xticks(x)
ax.set_xticklabels(symbols, rotation=25, ha='right', fontsize=10, fontweight='semibold')
ax.set_ylim(0, 35)
ax.legend(loc='upper right', frameon=True, fontsize=10)
plt.tight_layout()
p2_path = os.path.join(PLOTS_DIR, "ai_vs_traditional_weights_comparison.png")
plt.savefig(p2_path)
plt.close()
print(f"  [2/5] Generated: {p2_path}")

# Plot 3: Allocation Shift Across AI Risk-Aversion Levels (lambda = 2, 5, 10)
fig, ax = plt.subplots(figsize=(14, 7), dpi=300)
w_util = 0.25
ax.bar(x - w_util, w_ai_u2 * 100,  w_util, label='AI Utility (λ = 2.0 - Aggressive)', color='#E53E3E', edgecolor='black', alpha=0.9)
ax.bar(x,          w_ai_u5 * 100,  w_util, label='AI Utility (λ = 5.0 - Moderate)',   color='#D69E2E', edgecolor='black', alpha=0.9)
ax.bar(x + w_util, w_ai_u10 * 100, w_util, label='AI Utility (λ = 10.0 - Conservative)', color='#38A169', edgecolor='black', alpha=0.9)

ax.axhline(30, color='red', linestyle='--', linewidth=1.5, alpha=0.7, label='Max Ceiling (30%)')
ax.set_title("AI-Assisted MVO Allocations Across Risk-Aversion Parameter λ", fontsize=14, fontweight='bold', pad=14)
ax.set_xlabel("Stock Symbol", fontsize=12)
ax.set_ylabel("Portfolio Weight (%)", fontsize=12)
ax.set_xticks(x)
ax.set_xticklabels(symbols, rotation=25, ha='right', fontsize=10, fontweight='semibold')
ax.set_ylim(0, 35)
ax.legend(loc='upper right', frameon=True, fontsize=10)
plt.tight_layout()
p3_path = os.path.join(PLOTS_DIR, "ai_utility_allocation_shift.png")
plt.savefig(p3_path)
plt.close()
print(f"  [3/5] Generated: {p3_path}")

# Plot 4: Dynamic Rebalancing Weights Over 96 Test Weeks
fig, (ax_ai, ax_trad) = plt.subplots(2, 1, figsize=(14, 10), dpi=300, sharex=True)
palette = sns.color_palette("tab10", N_ASSETS)

ai_cols = [f"ai_ms_w_{sym}" for sym in symbols]
ax_ai.stackplot(dynamic_df.index, [dynamic_df[c] * 100 for c in ai_cols], labels=symbols, colors=palette, alpha=0.88)
ax_ai.set_title("AI-Assisted MVO: Dynamic Weekly Weights Over Out-of-Sample Test Period (2025–2026)", fontsize=13, fontweight='bold', pad=10)
ax_ai.set_ylabel("Weight (%)", fontsize=11)
ax_ai.set_ylim(0, 100)
ax_ai.legend(loc='upper left', bbox_to_anchor=(1.01, 1), fontsize=8.5, frameon=True)

trad_cols = [f"trad_ms_w_{sym}" for sym in symbols]
ax_trad.stackplot(dynamic_df.index, [dynamic_df[c] * 100 for c in trad_cols], labels=symbols, colors=palette, alpha=0.88)
ax_trad.set_title("Traditional MVO: Dynamic Weekly Weights Over Out-of-Sample Test Period (2025–2026)", fontsize=13, fontweight='bold', pad=10)
ax_trad.set_xlabel("Rebalancing Date", fontsize=11)
ax_trad.set_ylabel("Weight (%)", fontsize=11)
ax_trad.set_ylim(0, 100)

plt.tight_layout()
p4_path = os.path.join(PLOTS_DIR, "ai_dynamic_weights_timeline.png")
plt.savefig(p4_path)
plt.close()
print(f"  [4/5] Generated: {p4_path}")

# Plot 5: Risk vs Return Profile Scatter Comparison
plt.figure(figsize=(10, 6), dpi=300)
for m in summary_metrics:
    col = '#E53E3E' if 'AI-Assisted' in m['Strategy'] else ('#2B6CB0' if 'Traditional' in m['Strategy'] else 'black')
    marker = '*' if 'Max Sharpe' in m['Strategy'] else ('o' if 'Min Variance' in m['Strategy'] else 's')
    sz = 200 if 'Max Sharpe' in m['Strategy'] else 130
    plt.scatter(m['volatility_annual'] * 100, m['return_annual'] * 100, color=col, marker=marker, s=sz, edgecolors='black', zorder=5)
    plt.text(m['volatility_annual'] * 100 + 0.25, m['return_annual'] * 100 - 0.15, m['Strategy'], fontsize=8.5, fontweight='semibold')

plt.title("Expected Risk vs. Return Trade-Off: Traditional vs. AI-Assisted Strategies", fontsize=13, fontweight='bold', pad=12)
plt.xlabel("Annualized Volatility (%)", fontsize=11)
plt.ylabel("Annualized Expected Return (%)", fontsize=11)
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
p5_path = os.path.join(PLOTS_DIR, "ai_expected_risk_return_scatter.png")
plt.savefig(p5_path)
plt.close()
print(f"  [5/5] Generated: {p5_path}")

print("=" * 85)
print("STAGE 5 AI-ASSISTED PORTFOLIO CONSTRUCTION COMPLETED SUCCESSFULLY!")
print("=" * 85)
