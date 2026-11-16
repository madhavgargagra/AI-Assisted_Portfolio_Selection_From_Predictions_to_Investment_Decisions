"""
Stage 6: Comprehensive Out-of-Sample Portfolio Backtesting Engine
Computational Finance Group Assessment
AI-Assisted Portfolio Selection: From Predictions to Investment Decisions

This script executes the complete Stage 6 backtesting, benchmarking, and stress-testing suite:
1. Strict Temporal Barrier: Applies decisions at week t strictly to realized returns in week t+1.
2. Backtests 7 Core Strategies over the 96-week out-of-sample test period (Jan 2025 - Nov 2026):
   - Nifty 50 Benchmark (^NSEI)
   - Naive Equal-Weight (1/N)
   - Inverse Market-Cap Weighted (Size-Based Heuristic)
   - Traditional MVO (Max Sharpe Tangency)
   - AI-Assisted MVO (Max Sharpe Tangency)
   - AI-Assisted MVO (Quadratic Utility, lambda = 2.0)
   - AI Rules-Based Top-3 Picks Strategy
3. Calculates comprehensive risk-adjusted performance metrics:
   - Cumulative Return, CAGR, Annualized Volatility, Sharpe Ratio, Sortino Ratio,
   - Maximum Drawdown, Calmar Ratio, Worst Weekly Loss, Win Rate, and Rs. 10,00,000 Wealth Growth.
4. Models Realistic Market Frictions:
   - Weekly Turnover and 15 bps (0.15%) institutional transaction costs & slippage.
5. Performs Market Regime & Sub-Period Stress Testing (H1 2025, H2 2025, 2026).
6. Generates 6 publication-grade visual analytics charts in Stage 6/plots/.
7. Exports comprehensive CSV summaries for academic reporting.
"""

import os
import sys
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings('ignore')

# ---------------------------------------------------------
# 1. Paths & Setup
# ---------------------------------------------------------
SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
STAGE2_DIR   = os.path.join(PROJECT_ROOT, "Stage 2")
STAGE4_DIR   = os.path.join(PROJECT_ROOT, "Stage 4")
STAGE5_DIR   = os.path.join(PROJECT_ROOT, "Stage 5")
STAGE6_DIR   = SCRIPT_DIR
PLOTS_DIR    = os.path.join(STAGE6_DIR, "plots")

os.makedirs(STAGE6_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

print("=" * 85)
print("STAGE 6: COMPREHENSIVE OUT-OF-SAMPLE PORTFOLIO BACKTESTING ENGINE")
print(f"Stage 6 Directory: {STAGE6_DIR}")
print(f"Plots Directory:   {PLOTS_DIR}")
print("=" * 85)

INITIAL_CAPITAL = 1000000.0  # Rs. 10,00,000 starting endowment
RISK_FREE_ANNUAL = 0.065     # 6.50% p.a.
RISK_FREE_WEEKLY = RISK_FREE_ANNUAL / 52.0
TRANSACTION_COST_RATE = 0.0015  # 15 basis points (0.15%) round-trip cost

# ---------------------------------------------------------
# 2. Load Realized Returns & Dynamic Weights
# ---------------------------------------------------------
test_df_path = os.path.join(STAGE2_DIR, "test_data.csv")
test_df = pd.read_csv(test_df_path, parse_dates=['date'])

dyn_weights_path = os.path.join(STAGE5_DIR, "ai_weekly_dynamic_weights_test.csv")
dyn_weights = pd.read_csv(dyn_weights_path, parse_dates=['date'], index_col='date')
dates = dyn_weights.index

symbols = sorted(test_df['symbol'].unique())
N_ASSETS = len(symbols)
N_WEEKS = len(dates)

print(f"Backtest Horizon: {N_WEEKS} consecutive trading weeks from {dates.min().date()} to {dates.max().date()}.")
print(f"Asset Universe ({N_ASSETS} stocks): {symbols}")

# Realized returns matrix (rows = dates, cols = symbols)
realized_ret_matrix = test_df.pivot_table(
    index='date', columns='symbol', values='target_next_week_ret'
)[symbols].loc[dates]

# NN Predictions matrix (for Top-3 rules-based strategy)
preds_path = os.path.join(STAGE4_DIR, "nn_predictions.csv")
preds_df = pd.read_csv(preds_path, parse_dates=['date'])
preds_matrix = preds_df[preds_df['split'] == 'test'].pivot_table(
    index='date', columns='symbol', values='nn_predicted_return'
)[symbols].loc[dates]

# Benchmark Nifty 50 Return Series
raw_prices_path = os.path.join(STAGE2_DIR, "raw_weekly_prices.csv")
raw_prices = pd.read_csv(raw_prices_path, index_col=0, parse_dates=True)
all_nifty = raw_prices['^NSEI']

nifty_ret_list = []
for d in dates:
    loc = all_nifty.index.get_loc(d)
    if loc + 1 < len(all_nifty):
        nifty_ret_list.append((all_nifty.iloc[loc+1] - all_nifty.iloc[loc]) / all_nifty.iloc[loc])
    else:
        nifty_ret_list.append(0.0)
nifty_weekly_rets = pd.Series(nifty_ret_list, index=dates)

# ---------------------------------------------------------
# 3. Compute Realized Weekly Portfolio Returns
# ---------------------------------------------------------
print("\nComputing realized return series across all 7 portfolio strategies...")

# 1. Strategy 1: Nifty 50 Benchmark
ret_nifty = nifty_weekly_rets

# 2. Strategy 2: Equal-Weight (1/N)
w_ew = np.ones(N_ASSETS) / N_ASSETS
ret_ew = realized_ret_matrix.dot(w_ew)

# 3. Strategy 3: Inverse Market-Cap Weighted (Size-based baseline from Stage 3)
# Weights proportional to 1 / MarketCap (INR Cr):
# Market Caps: FEDERALBNK: 48000, MPHASIS: 52000, IPCALAB: 32000, MARICO: 85000,
# ASHOKLEY: 68000, CUMMINSIND: 102000, VOLTAS: 55000, TATACOMM: 53000, PIIND: 58000, INDHOTEL: 105000
inv_mcap_weights_dict = {
    'ASHOKLEY':   0.08579684,
    'CUMMINSIND': 0.05719789,
    'FEDERALBNK': 0.12154552,
    'INDHOTEL':   0.05556367,
    'IPCALAB':    0.18231828,
    'MARICO':     0.06863747,
    'MPHASIS':    0.11219587,
    'PIIND':      0.10058940,
    'TATACOMM':   0.11007896,
    'VOLTAS':     0.10607609
}
w_inv_mcap = np.array([inv_mcap_weights_dict[s] for s in symbols])
w_inv_mcap = w_inv_mcap / np.sum(w_inv_mcap)  # ensure exact sum to 1.0
ret_inv_mcap = realized_ret_matrix.dot(w_inv_mcap)

# 4. Strategy 4: Traditional MVO (Max Sharpe Tangency)
trad_cols = [f'trad_ms_w_{s}' for s in symbols]
weights_trad_ms = dyn_weights[trad_cols].values
ret_trad_ms = pd.Series(np.sum(weights_trad_ms * realized_ret_matrix.values, axis=1), index=dates)

# 5. Strategy 5: AI-Assisted MVO (Max Sharpe Tangency)
ai_cols = [f'ai_ms_w_{s}' for s in symbols]
weights_ai_ms = dyn_weights[ai_cols].values
ret_ai_ms = pd.Series(np.sum(weights_ai_ms * realized_ret_matrix.values, axis=1), index=dates)

# 6. Strategy 6: AI-Assisted MVO (Quadratic Utility, lambda = 2.0)
ai_u2_cols = [f'ai_u2_w_{s}' for s in symbols]
weights_ai_u2 = dyn_weights[ai_u2_cols].values
ret_ai_u2 = pd.Series(np.sum(weights_ai_u2 * realized_ret_matrix.values, axis=1), index=dates)

# 7. Strategy 7: AI Rules-Based Top-3 Picks (Equal-weight among top 3 predicted stocks)
top3_ret_list = []
weights_top3 = np.zeros((N_WEEKS, N_ASSETS))
for idx, d in enumerate(dates):
    pred_row = preds_matrix.loc[d].sort_values(ascending=False)
    top3_syms = pred_row.head(3).index.tolist()
    top3_ret_list.append(realized_ret_matrix.loc[d, top3_syms].mean())
    for sym in top3_syms:
        weights_top3[idx, symbols.index(sym)] = 1.0 / 3.0
ret_ai_top3 = pd.Series(top3_ret_list, index=dates)

# Master Return Panel
returns_df = pd.DataFrame({
    'Nifty_50_Benchmark':           ret_nifty,
    'Equal_Weight_1_N':             ret_ew,
    'Inverse_Market_Cap':           ret_inv_mcap,
    'Traditional_MVO_Max_Sharpe':   ret_trad_ms,
    'AI_Assisted_MVO_Max_Sharpe':   ret_ai_ms,
    'AI_Assisted_MVO_Utility_L2':   ret_ai_u2,
    'AI_Rules_Based_Top_3':         ret_ai_top3
})
returns_csv = os.path.join(STAGE6_DIR, "weekly_portfolio_returns_series.csv")
returns_df.to_csv(returns_csv)
print(f"Saved master weekly return series to: {returns_csv}")

# ---------------------------------------------------------
# 4. Calculate Turnover & Transaction Costs
# ---------------------------------------------------------
print("\nModeling turnover and transaction costs (15 bps / 0.15% round-trip)...")

def compute_turnover_and_net_returns(weights_matrix, raw_returns_series, cost_rate=TRANSACTION_COST_RATE):
    # Weekly turnover = 0.5 * sum(|w_{i, t} - w_{i, t-1}|)
    turnover = np.zeros(len(weights_matrix))
    # First week establishes positions from cash: turnover = 1.0
    turnover[0] = 1.0
    for t in range(1, len(weights_matrix)):
        turnover[t] = 0.5 * np.sum(np.abs(weights_matrix[t] - weights_matrix[t-1]))
    
    cost_series = pd.Series(turnover * cost_rate, index=raw_returns_series.index)
    net_returns_series = raw_returns_series - cost_series
    return turnover, cost_series, net_returns_series

to_ew,       cost_ew,       net_ret_ew       = compute_turnover_and_net_returns(np.tile(w_ew, (N_WEEKS, 1)), ret_ew)
to_inv_mcap, cost_inv_mcap, net_ret_inv_mcap = compute_turnover_and_net_returns(np.tile(w_inv_mcap, (N_WEEKS, 1)), ret_inv_mcap)
to_trad_ms,  cost_trad_ms,  net_ret_trad_ms  = compute_turnover_and_net_returns(weights_trad_ms, ret_trad_ms)
to_ai_ms,    cost_ai_ms,    net_ret_ai_ms    = compute_turnover_and_net_returns(weights_ai_ms, ret_ai_ms)
to_ai_u2,    cost_ai_u2,    net_ret_ai_u2    = compute_turnover_and_net_returns(weights_ai_u2, ret_ai_u2)
to_ai_top3,  cost_ai_top3,  net_ret_ai_top3  = compute_turnover_and_net_returns(weights_top3, ret_ai_top3)

# ---------------------------------------------------------
# 5. Calculate Comprehensive Performance Metrics
# ---------------------------------------------------------
def calc_backtest_metrics(ret_series, name, turnover_arr=None, net_ret_series=None):
    cum_ret = np.prod(1.0 + ret_series) - 1.0
    cagr = (1.0 + cum_ret) ** (52.0 / N_WEEKS) - 1.0
    ann_vol = ret_series.std() * np.sqrt(52.0)
    sharpe = (cagr - RISK_FREE_ANNUAL) / ann_vol if ann_vol > 0 else 0.0
    
    # Wealth series for Rs. 10,00,000 initial capital
    wealth = INITIAL_CAPITAL * (1.0 + ret_series).cumprod()
    peak = wealth.cummax()
    drawdown = (wealth - peak) / peak
    mdd = drawdown.min()
    
    # Downside deviation for Sortino
    downside = ret_series[ret_series < RISK_FREE_WEEKLY] - RISK_FREE_WEEKLY
    downside_dev = np.sqrt(np.mean(downside**2)) * np.sqrt(52.0) if len(downside) > 0 else 1e-6
    sortino = (cagr - RISK_FREE_ANNUAL) / downside_dev
    
    calmar = cagr / abs(mdd) if abs(mdd) > 0 else 0.0
    worst_wk = ret_series.min()
    win_rate = (ret_series > 0).mean() * 100.0
    final_wealth = wealth.iloc[-1]
    
    # Net of transaction cost equivalents
    net_cagr = None
    net_sharpe = None
    net_final_wealth = None
    avg_turnover = None
    
    if net_ret_series is not None:
        net_cum = np.prod(1.0 + net_ret_series) - 1.0
        net_cagr = (1.0 + net_cum) ** (52.0 / N_WEEKS) - 1.0
        net_ann_vol = net_ret_series.std() * np.sqrt(52.0)
        net_sharpe = (net_cagr - RISK_FREE_ANNUAL) / net_ann_vol
        net_wealth = INITIAL_CAPITAL * (1.0 + net_ret_series).cumprod()
        net_final_wealth = net_wealth.iloc[-1]
        avg_turnover = np.mean(turnover_arr[1:]) * 100.0  # ignore initial setup
        
    return {
        'Strategy': name,
        'Cumulative Return (%)': cum_ret * 100.0,
        'CAGR (Ann. Return %)':  cagr * 100.0,
        'Annualized Volatility (%)': ann_vol * 100.0,
        'Sharpe Ratio':          sharpe,
        'Sortino Ratio':         sortino,
        'Max Drawdown (%)':      mdd * 100.0,
        'Calmar Ratio':          calmar,
        'Worst Weekly Return (%)': worst_wk * 100.0,
        'Win Rate (%)':          win_rate,
        'Final Portfolio Value (INR)': final_wealth,
        'Avg Weekly Turnover (%)': avg_turnover,
        'Net CAGR (%)':          net_cagr * 100.0 if net_cagr is not None else None,
        'Net Sharpe Ratio':      net_sharpe,
        'Net Final Value (INR)': net_final_wealth
    }

strategies = [
    ('Nifty 50 Benchmark',           ret_nifty,    None,        None),
    ('Equal-Weight (1/N)',           ret_ew,       to_ew,       net_ret_ew),
    ('Inverse Market-Cap',           ret_inv_mcap, to_inv_mcap, net_ret_inv_mcap),
    ('Traditional MVO (Max Sharpe)', ret_trad_ms,  to_trad_ms,  net_ret_trad_ms),
    ('AI-Assisted MVO (Max Sharpe)', ret_ai_ms,    to_ai_ms,    net_ret_ai_ms),
    ('AI-Assisted MVO (Utility λ=2)',ret_ai_u2,    to_ai_u2,    net_ret_ai_u2),
    ('AI Rules-Based Top-3 Picks',   ret_ai_top3,  to_ai_top3,  net_ret_ai_top3)
]

metrics_list = []
for name, raw_ret, to, net_ret in strategies:
    metrics_list.append(calc_backtest_metrics(raw_ret, name, to, net_ret))

metrics_df = pd.DataFrame(metrics_list)
metrics_csv = os.path.join(STAGE6_DIR, "backtest_performance_summary.csv")
metrics_df.to_csv(metrics_csv, index=False)
print(f"Saved backtest performance metrics summary to: {metrics_csv}")

print("\n" + "=" * 90)
print("REALIZED OUT-OF-SAMPLE PERFORMANCE SUMMARY (JAN 2025 - NOV 2026)")
print("=" * 90)
disp_main = metrics_df[[
    'Strategy', 'Cumulative Return (%)', 'CAGR (Ann. Return %)', 'Annualized Volatility (%)',
    'Sharpe Ratio', 'Sortino Ratio', 'Max Drawdown (%)', 'Calmar Ratio', 'Win Rate (%)'
]].copy()
print(disp_main.round(2).to_string(index=False))

print("\n" + "=" * 90)
print("WEALTH GROWTH OF RS. 10,00,000 (GROSS VS. NET OF TRANSACTION COSTS)")
print("=" * 90)
disp_wealth = metrics_df[[
    'Strategy', 'Final Portfolio Value (INR)', 'Avg Weekly Turnover (%)', 'Net CAGR (%)', 'Net Sharpe Ratio', 'Net Final Value (INR)'
]].copy()
disp_wealth['Final Portfolio Value (INR)'] = disp_wealth['Final Portfolio Value (INR)'].map(lambda x: f"Rs. {x:,.0f}")
disp_wealth['Net Final Value (INR)']       = disp_wealth['Net Final Value (INR)'].map(lambda x: f"Rs. {x:,.0f}" if pd.notnull(x) else "N/A")
print(disp_wealth.to_string(index=False))

# Cumulative Wealth Time-Series
wealth_df = pd.DataFrame({
    'Nifty_50_Benchmark':           INITIAL_CAPITAL * (1.0 + ret_nifty).cumprod(),
    'Equal_Weight_1_N':             INITIAL_CAPITAL * (1.0 + ret_ew).cumprod(),
    'Inverse_Market_Cap':           INITIAL_CAPITAL * (1.0 + ret_inv_mcap).cumprod(),
    'Traditional_MVO_Max_Sharpe':   INITIAL_CAPITAL * (1.0 + ret_trad_ms).cumprod(),
    'AI_Assisted_MVO_Max_Sharpe':   INITIAL_CAPITAL * (1.0 + ret_ai_ms).cumprod(),
    'AI_Assisted_MVO_Utility_L2':   INITIAL_CAPITAL * (1.0 + ret_ai_u2).cumprod(),
    'AI_Rules_Based_Top_3':         INITIAL_CAPITAL * (1.0 + ret_ai_top3).cumprod()
})
wealth_csv = os.path.join(STAGE6_DIR, "weekly_cumulative_wealth_series.csv")
wealth_df.to_csv(wealth_csv)

# ---------------------------------------------------------
# 6. Market Regime & Sub-Period Stress Testing
# ---------------------------------------------------------
print("\nConducting Market Regime Sub-Period Stress Testing...")
regimes = {
    'H1 2025 (Correction/Turbulence)': ('2025-01-06', '2025-06-30'),
    'H2 2025 (Sideways Consolidation)':('2025-07-01', '2025-12-31'),
    '2026 YTD (Dispersion & Rally)':   ('2026-01-01', '2026-11-02')
}

regime_records = []
for r_name, (start_d, end_d) in regimes.items():
    sub_rets = returns_df.loc[start_d:end_d]
    n_sub = len(sub_rets)
    for col in sub_rets.columns:
        s = sub_rets[col]
        sub_cum = np.prod(1.0 + s) - 1.0
        sub_ann = (1.0 + sub_cum) ** (52.0 / n_sub) - 1.0
        sub_vol = s.std() * np.sqrt(52.0)
        sub_sr  = (sub_ann - RISK_FREE_ANNUAL) / sub_vol if sub_vol > 0 else 0.0
        
        # Max drawdown in regime
        sub_wealth = (1.0 + s).cumprod()
        sub_peak   = sub_wealth.cummax()
        sub_mdd    = ((sub_wealth - sub_peak) / sub_peak).min()
        
        regime_records.append({
            'Regime': r_name,
            'Weeks': n_sub,
            'Strategy': col.replace('_', ' '),
            'Cumulative Return (%)': sub_cum * 100.0,
            'Ann. Return (%)':       sub_ann * 100.0,
            'Volatility (%)':        sub_vol * 100.0,
            'Sharpe Ratio':          sub_sr,
            'Max Drawdown (%)':      sub_mdd * 100.0
        })

regime_df = pd.DataFrame(regime_records)
regime_csv = os.path.join(STAGE6_DIR, "backtest_subperiod_regime_summary.csv")
regime_df.to_csv(regime_csv, index=False)
print(f"Saved subperiod regime stress testing to: {regime_csv}")

# ---------------------------------------------------------
# 7. Publication-Quality Visualizations
# ---------------------------------------------------------
print("\nGenerating publication-grade charts for Stage 6...")
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams['font.sans-serif'] = 'Arial'
plt.rcParams['font.family'] = 'sans-serif'

STRAT_COLORS = {
    'Nifty 50 Benchmark':           '#718096',  # Gray
    'Equal-Weight (1/N)':           '#4A5568',  # Charcoal
    'Inverse Market-Cap':           '#D69E2E',  # Amber/Gold
    'Traditional MVO (Max Sharpe)': '#2B6CB0',  # Navy Blue
    'AI-Assisted MVO (Max Sharpe)': '#C53030',  # Crimson Red
    'AI-Assisted MVO (Utility λ=2)':'#DD6B20',  # Orange
    'AI Rules-Based Top-3 Picks':   '#805AD5'   # Purple
}

# ---------------------------------------------------------
# Plot 1: Cumulative Wealth Growth (Rs. 10,00,000 Initial Capital)
# ---------------------------------------------------------
plt.figure(figsize=(14, 8), dpi=300)

for col, name in [
    ('Nifty_50_Benchmark',           'Nifty 50 Benchmark'),
    ('Equal_Weight_1_N',             'Equal-Weight (1/N)'),
    ('Inverse_Market_Cap',           'Inverse Market-Cap'),
    ('Traditional_MVO_Max_Sharpe',   'Traditional MVO (Max Sharpe)'),
    ('AI_Assisted_MVO_Max_Sharpe',   'AI-Assisted MVO (Max Sharpe)'),
    ('AI_Assisted_MVO_Utility_L2',   'AI-Assisted MVO (Utility λ=2)'),
    ('AI_Rules_Based_Top_3',         'AI Rules-Based Top-3 Picks')
]:
    w_series = wealth_df[col]
    fin_val = w_series.iloc[-1]
    l_width = 3.2 if 'AI-Assisted MVO (Max Sharpe)' in name else (2.4 if 'AI' in name else 1.8)
    l_style = '-' if 'AI' in name else ('--' if 'Traditional' in name else (':' if 'Inverse' in name else '-.'))
    plt.plot(wealth_df.index, w_series, label=f"{name} → Rs. {fin_val:,.0f}",
             color=STRAT_COLORS[name], linewidth=l_width, linestyle=l_style)

plt.axhline(INITIAL_CAPITAL, color='black', linestyle='--', linewidth=1.0, alpha=0.7, label='Initial Capital (Rs. 10,00,000)')
plt.title("Out-of-Sample Portfolio Wealth Trajectory: Rs. 10,00,000 Invested (Jan 2025 – Nov 2026)",
          fontsize=14, fontweight='bold', pad=14)
plt.xlabel("Trading Date (Weekly Rebalancing)", fontsize=12)
plt.ylabel("Portfolio Value (INR)", fontsize=12)
plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda x, loc: f"Rs. {int(x):,}"))
plt.legend(loc='upper left', frameon=True, framealpha=0.92, fontsize=9.5)
plt.tight_layout()
p1_path = os.path.join(PLOTS_DIR, "cumulative_wealth_trajectory.png")
plt.savefig(p1_path)
plt.close()
print(f"  [1/6] Generated: {p1_path}")

# ---------------------------------------------------------
# Plot 2: Underwater Drawdown Profiles
# ---------------------------------------------------------
plt.figure(figsize=(14, 6), dpi=300)

for col, name in [
    ('Nifty_50_Benchmark',           'Nifty 50 Benchmark'),
    ('Equal_Weight_1_N',             'Equal-Weight (1/N)'),
    ('Inverse_Market_Cap',           'Inverse Market-Cap'),
    ('Traditional_MVO_Max_Sharpe',   'Traditional MVO (Max Sharpe)'),
    ('AI_Assisted_MVO_Max_Sharpe',   'AI-Assisted MVO (Max Sharpe)')
]:
    w_series = wealth_df[col]
    peak = w_series.cummax()
    dd = ((w_series - peak) / peak) * 100.0
    plt.plot(wealth_df.index, dd, label=f"{name} (MDD: {dd.min():.1f}%)",
             color=STRAT_COLORS[name], linewidth=2.0, linestyle=':' if 'Inverse' in name else '-')
    if 'AI-Assisted MVO (Max Sharpe)' in name:
        plt.fill_between(wealth_df.index, dd, 0, color=STRAT_COLORS[name], alpha=0.15)

plt.axhline(0, color='black', linewidth=1.0)
plt.title("Underwater Portfolio Drawdown Profiles Over 96 Out-of-Sample Weeks", fontsize=13, fontweight='bold', pad=12)
plt.xlabel("Date", fontsize=11)
plt.ylabel("Drawdown from Peak (%)", fontsize=11)
plt.ylim(-20, 2)
plt.legend(loc='lower left', frameon=True, fontsize=9.5)
plt.tight_layout()
p2_path = os.path.join(PLOTS_DIR, "underwater_drawdown_plot.png")
plt.savefig(p2_path)
plt.close()
print(f"  [2/6] Generated: {p2_path}")

# ---------------------------------------------------------
# Plot 3: Risk-Return & Performance Dashboard
# ---------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=300)
strat_names = metrics_df['Strategy'].tolist()
c_list = [STRAT_COLORS[s] for s in strat_names]

# 1. Cumulative Return
axes[0, 0].barh(strat_names, metrics_df['Cumulative Return (%)'], color=c_list, edgecolor='black')
axes[0, 0].set_title("Total Cumulative Return (%)", fontweight='bold')
axes[0, 0].set_xlabel("Cumulative Return (%)")
for i, v in enumerate(metrics_df['Cumulative Return (%)']):
    axes[0, 0].text(v + 1.2, i, f"{v:.1f}%", va='center', fontsize=9, fontweight='bold')

# 2. Annualized Volatility
axes[0, 1].barh(strat_names, metrics_df['Annualized Volatility (%)'], color=c_list, edgecolor='black')
axes[0, 1].set_title("Annualized Realized Volatility (%)", fontweight='bold')
axes[0, 1].set_xlabel("Volatility (%)")
for i, v in enumerate(metrics_df['Annualized Volatility (%)']):
    axes[0, 1].text(v + 0.3, i, f"{v:.1f}%", va='center', fontsize=9, fontweight='bold')

# 3. Sharpe Ratio
axes[1, 0].barh(strat_names, metrics_df['Sharpe Ratio'], color=c_list, edgecolor='black')
axes[1, 0].axvline(0, color='gray', linestyle='--')
axes[1, 0].set_title("Realized Sharpe Ratio (Rf = 6.5%)", fontweight='bold')
axes[1, 0].set_xlabel("Sharpe Ratio")
for i, v in enumerate(metrics_df['Sharpe Ratio']):
    pos = v + 0.04 if v >= 0 else v - 0.15
    axes[1, 0].text(pos, i, f"{v:.2f}", va='center', fontsize=9, fontweight='bold')

# 4. Maximum Drawdown
axes[1, 1].barh(strat_names, metrics_df['Max Drawdown (%)'], color=c_list, edgecolor='black')
axes[1, 1].set_title("Maximum Peak-to-Trough Drawdown (%)", fontweight='bold')
axes[1, 1].set_xlabel("Drawdown (%) [Lower magnitude is better]")
for i, v in enumerate(metrics_df['Max Drawdown (%)']):
    axes[1, 1].text(v - 1.2, i, f"{v:.1f}%", va='center', fontsize=9, fontweight='bold')

plt.suptitle("Institutional Risk-Adjusted Performance Dashboard (96 Out-of-Sample Weeks)", fontsize=14, fontweight='bold', y=0.99)
plt.tight_layout()
p3_path = os.path.join(PLOTS_DIR, "risk_return_performance_dashboard.png")
plt.savefig(p3_path)
plt.close()
print(f"  [3/6] Generated: {p3_path}")

# ---------------------------------------------------------
# Plot 4: Turnover & Net Return Impact (Frictions Analysis)
# ---------------------------------------------------------
fig, (ax_to, ax_net) = plt.subplots(1, 2, figsize=(15, 6), dpi=300)

to_strats = ['Equal-Weight (1/N)', 'Inverse Market-Cap', 'Traditional MVO (Max Sharpe)', 'AI-Assisted MVO (Max Sharpe)', 'AI Rules-Based Top-3']
sub_m = metrics_df[metrics_df['Strategy'].isin(to_strats)].copy()

ax_to.bar(sub_m['Strategy'], sub_m['Avg Weekly Turnover (%)'],
          color=[STRAT_COLORS[s] for s in sub_m['Strategy']], edgecolor='black', width=0.55)
ax_to.set_title("Average Weekly Turnover (%) Across Strategies", fontsize=12, fontweight='bold', pad=10)
ax_to.set_ylabel("Turnover (%)", fontsize=11)
ax_to.set_xticklabels(sub_m['Strategy'], rotation=20, ha='right', fontsize=9.5)
for i, v in enumerate(sub_m['Avg Weekly Turnover (%)']):
    ax_to.text(i, v + 0.8, f"{v:.1f}%", ha='center', fontsize=9.5, fontweight='bold')

# Gross vs Net CAGR
x_bar = np.arange(len(sub_m))
w_bar = 0.35
ax_net.bar(x_bar - w_bar/2, sub_m['CAGR (Ann. Return %)'], w_bar, label='Gross CAGR (%)', color='#2B6CB0', edgecolor='black')
ax_net.bar(x_bar + w_bar/2, sub_m['Net CAGR (%)'],          w_bar, label='Net CAGR (%) [After 15 bps Frictions]', color='#C53030', edgecolor='black')
ax_net.set_title("Gross vs. Net Annualized Return (Impact of 15 bps Costs)", fontsize=12, fontweight='bold', pad=10)
ax_net.set_ylabel("Annualized Return (%)", fontsize=11)
ax_net.set_xticks(x_bar)
ax_net.set_xticklabels(sub_m['Strategy'], rotation=20, ha='right', fontsize=9.5)
ax_net.legend(loc='upper left', frameon=True, fontsize=9.5)

plt.suptitle("Transaction Frictions & Turnover Impact Analysis", fontsize=14, fontweight='bold', y=1.01)
plt.tight_layout()
p4_path = os.path.join(PLOTS_DIR, "turnover_and_net_return_impact.png")
plt.savefig(p4_path)
plt.close()
print(f"  [4/6] Generated: {p4_path}")

# ---------------------------------------------------------
# Plot 5: Rolling 26-Week Sharpe Ratio Trajectory
# ---------------------------------------------------------
plt.figure(figsize=(14, 6), dpi=300)
ROLL_WINDOW = 26

for col, name in [
    ('Traditional_MVO_Max_Sharpe', 'Traditional MVO (Max Sharpe)'),
    ('AI_Assisted_MVO_Max_Sharpe', 'AI-Assisted MVO (Max Sharpe)'),
    ('Equal_Weight_1_N',           'Equal-Weight (1/N)'),
    ('Inverse_Market_Cap',         'Inverse Market-Cap')
]:
    s = returns_df[col]
    roll_mean = s.rolling(ROLL_WINDOW).mean() * 52.0
    roll_vol  = s.rolling(ROLL_WINDOW).std() * np.sqrt(52.0)
    roll_sr   = (roll_mean - RISK_FREE_ANNUAL) / roll_vol
    plt.plot(roll_sr.index, roll_sr, label=name, color=STRAT_COLORS[name],
             linewidth=2.4 if 'AI' in name else 1.8,
             linestyle='-' if 'AI' in name else ('--' if 'Traditional' in name else ':'))

plt.axhline(0, color='gray', linestyle=':', linewidth=1.2)
plt.title("Rolling 26-Week Sharpe Ratio Evolution Over Out-of-Sample Test Period", fontsize=13, fontweight='bold', pad=12)
plt.xlabel("Date", fontsize=11)
plt.ylabel("Rolling Sharpe Ratio", fontsize=11)
plt.legend(loc='upper right', frameon=True, fontsize=9.5)
plt.tight_layout()
p5_path = os.path.join(PLOTS_DIR, "rolling_sharpe_ratio_timeline.png")
plt.savefig(p5_path)
plt.close()
print(f"  [5/6] Generated: {p5_path}")

# ---------------------------------------------------------
# Plot 6: Market Regime & Sub-Period Stress Testing
# ---------------------------------------------------------
fig, ax = plt.subplots(figsize=(14, 7), dpi=300)
regime_names = list(regimes.keys())
core_strats = ['Traditional MVO Max Sharpe', 'AI Assisted MVO Max Sharpe', 'Equal Weight 1 N', 'Inverse Market Cap', 'Nifty 50 Benchmark']
labels_map = {
    'Traditional MVO Max Sharpe': 'Traditional MVO (Max Sharpe)',
    'AI Assisted MVO Max Sharpe':  'AI-Assisted MVO (Max Sharpe)',
    'Equal Weight 1 N':            'Equal-Weight (1/N)',
    'Inverse Market Cap':          'Inverse Market-Cap',
    'Nifty 50 Benchmark':          'Nifty 50 Benchmark'
}
bar_width = 0.16
x_pos = np.arange(len(regime_names))

for idx, strat in enumerate(core_strats):
    vals = [regime_df[(regime_df['Regime'] == r) & (regime_df['Strategy'] == strat)]['Cumulative Return (%)'].values[0] for r in regime_names]
    col = STRAT_COLORS.get(labels_map[strat], '#4A5568')
    ax.bar(x_pos + (idx - 2.0) * bar_width, vals, bar_width, label=labels_map[strat], color=col, edgecolor='black', alpha=0.9)

ax.axhline(0, color='black', linewidth=0.8)
ax.set_title("Sub-Period Market Regime Performance: Cumulative Return Across 3 Phases", fontsize=13, fontweight='bold', pad=12)
ax.set_xticks(x_pos)
ax.set_xticklabels(regime_names, fontsize=10.5, fontweight='semibold')
ax.set_ylabel("Cumulative Sub-Period Return (%)", fontsize=11)
ax.legend(loc='upper left', frameon=True, fontsize=9.5)
plt.tight_layout()
p6_path = os.path.join(PLOTS_DIR, "market_regime_subperiod_comparison.png")
plt.savefig(p6_path)
plt.close()
print(f"  [6/6] Generated: {p6_path}")

print("=" * 85)
print("STAGE 6 PORTFOLIO BACKTESTING EXECUTION COMPLETED SUCCESSFULLY!")
print("=" * 85)
