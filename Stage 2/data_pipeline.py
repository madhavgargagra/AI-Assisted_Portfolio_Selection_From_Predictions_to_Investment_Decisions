"""
Stage 2: Financial Market Data Pipeline
Computational Finance Assessment
AI-Assisted Portfolio Selection: From Predictions to Investment Decisions

This script executes the complete Stage 2 data engineering workflow:
1. Downloads historical weekly price & volume data for 10 NSE stocks and Nifty 50 via yfinance.
2. Calculates required and optional predictive features strictly using data available up to week t.
3. Calculates the next-week return target (week t+1) with strict lookahead prevention.
4. Partitions data chronologically into Training (2017-2022), Validation (2023-2024), and Testing (2025-2026).
5. Normalizes features using StandardScaler fitted ONLY on training observations.
6. Generates high-resolution EDA charts and statistical summaries.
"""

import os
import json
import warnings
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')

# Set working directories
STAGE2_DIR = r"e:\AI-Assisted_Portfolio_Selection_From_Predictions_to_Investment_Decisions\Stage 2"
EDA_DIR = os.path.join(STAGE2_DIR, "eda_plots")
os.makedirs(STAGE2_DIR, exist_ok=True)
os.makedirs(EDA_DIR, exist_ok=True)

# 1. Define Stock Universe
TICKER_MAP = {
    'FEDERALBNK.NS': ('FEDERALBNK', 'Banking & Financial Services'),
    'MPHASIS.NS':    ('MPHASIS', 'Information Technology'),
    'IPCALAB.NS':    ('IPCALAB', 'Pharmaceuticals'),
    'MARICO.NS':     ('MARICO', 'FMCG / Consumer Goods'),
    'ASHOKLEY.NS':   ('ASHOKLEY', 'Automobiles'),
    'CUMMINSIND.NS': ('CUMMINSIND', 'Industrial Machinery'),
    'VOLTAS.NS':     ('VOLTAS', 'Consumer Durables / Engineering'),
    'TATACOMM.NS':   ('TATACOMM', 'Telecommunications'),
    'PIIND.NS':      ('PIIND', 'Agrochemicals / Chemicals'),
    'INDHOTEL.NS':   ('INDHOTEL', 'Hospitality & Services')
}
BENCHMARK_TICKER = '^NSEI'

print("=" * 80)
print("STAGE 2: FINANCIAL MARKET DATA PIPELINE STARTING")
print("=" * 80)

# 2. Download Weekly Data from Yahoo Finance
all_tickers = list(TICKER_MAP.keys()) + [BENCHMARK_TICKER]
print(f"Downloading historical weekly data for {len(all_tickers)} tickers from 2016-10-01 to present...")

raw_data = yf.download(
    all_tickers,
    start="2016-10-01",
    interval="1wk",
    auto_adjust=True,
    progress=True
)

# Extract Close and Volume
close_df = raw_data['Close'].copy()
volume_df = raw_data['Volume'].copy()

# Save raw prices to CSV
raw_prices_path = os.path.join(STAGE2_DIR, "raw_weekly_prices.csv")
close_df.to_csv(raw_prices_path)
print(f"Saved raw weekly prices to: {raw_prices_path}")
print(f"Total weekly bars downloaded: {len(close_df)}")

# 3. Calculate Benchmark Features (Nifty 50)
nifty_close = close_df[BENCHMARK_TICKER].ffill()
nifty_ret_1w = nifty_close.pct_change()

# 4. Feature Engineering for Each Stock
feature_rows = []

for ticker, (symbol, sector) in TICKER_MAP.items():
    p = close_df[ticker].ffill()
    v = volume_df[ticker].ffill().replace(0, np.nan).ffill()
    
    # Feature 1: Most recent weekly return r_t = (P_t - P_{t-1}) / P_{t-1}
    r_1w = p.pct_change()
    
    # Feature 2: Return over previous 4 weeks = (P_t - P_{t-4}) / P_{t-4}
    r_4w = p.pct_change(4)
    
    # Feature 3: Recent volatility = Rolling 8-week standard deviation of weekly returns
    vol_8w = r_1w.rolling(window=8, min_periods=8).std(ddof=1)
    
    # Feature 4: Nifty 50 weekly return
    mkt_r_1w = nifty_ret_1w
    
    # Feature 5: Trading Volume (raw and log-transformed)
    log_vol = np.log(v + 1)
    
    # Target: Return in following week r_{t+1} = (P_{t+1} - P_t) / P_t
    # In pandas: shift(-1) of r_1w
    target_next_ret = r_1w.shift(-1)
    
    df_stock = pd.DataFrame({
        'date': p.index,
        'ticker': ticker,
        'symbol': symbol,
        'sector': sector,
        'close': p.values,
        'volume': v.values,
        'ret_1w': r_1w.values,
        'ret_4w': r_4w.values,
        'vol_8w': vol_8w.values,
        'nifty_ret_1w': mkt_r_1w.values,
        'log_volume': log_vol.values,
        'target_next_week_ret': target_next_ret.values
    })
    
    feature_rows.append(df_stock)

master_df = pd.concat(feature_rows, ignore_index=True)

# 5. Filter Warm-up Period (< 2017-01-01) and Drop Last Row Without Target
# Warm-up in late 2016 ensures 8-week rolling volatility is available starting Jan 2017 without NaNs
master_df['date'] = pd.to_datetime(master_df['date'])
master_df = master_df[master_df['date'] >= '2017-01-01'].copy()
master_df = master_df.dropna(subset=['ret_1w', 'ret_4w', 'vol_8w', 'nifty_ret_1w', 'target_next_week_ret']).copy()

master_csv_path = os.path.join(STAGE2_DIR, "weekly_features_targets.csv")
master_df.to_csv(master_csv_path, index=False)
print(f"Master feature & target dataset created: {len(master_df)} rows across 10 stocks.")
print(f"Saved to: {master_csv_path}")

# 6. Chronological Partitioning
# Train: 2017-01-01 to 2022-12-31
# Val:   2023-01-01 to 2024-12-31
# Test:  2025-01-01 onwards
train_df = master_df[(master_df['date'] >= '2017-01-01') & (master_df['date'] <= '2022-12-31')].copy()
val_df   = master_df[(master_df['date'] >= '2023-01-01') & (master_df['date'] <= '2024-12-31')].copy()
test_df  = master_df[(master_df['date'] >= '2025-01-01')].copy()

train_path = os.path.join(STAGE2_DIR, "train_data.csv")
val_path   = os.path.join(STAGE2_DIR, "val_data.csv")
test_path  = os.path.join(STAGE2_DIR, "test_data.csv")

train_df.to_csv(train_path, index=False)
val_df.to_csv(val_path, index=False)
test_df.to_csv(test_path, index=False)

print("\nChronological Split Summary:")
print(f"  Training set   (2017-2022): {len(train_df)} observations ({len(train_df)//10} weeks)")
print(f"  Validation set (2023-2024): {len(val_df)} observations ({len(val_df)//10} weeks)")
print(f"  Testing set    (2025-2026): {len(test_df)} observations ({len(test_df)//10} weeks)")

# 7. Feature Scaling (Fitted STRICTLY on Training Set)
FEATURE_COLS = ['ret_1w', 'ret_4w', 'vol_8w', 'nifty_ret_1w', 'log_volume']

scaler = StandardScaler()
scaler.fit(train_df[FEATURE_COLS])

# Save scaler parameters to JSON for transparent documentation and auditability
scaler_params = {
    'features': FEATURE_COLS,
    'mean': {col: float(m) for col, m in zip(FEATURE_COLS, scaler.mean_)},
    'scale_std': {col: float(s) for col, s in zip(FEATURE_COLS, scaler.scale_)},
    'train_sample_count': int(scaler.n_samples_seen_)
}
scaler_json_path = os.path.join(STAGE2_DIR, "scaler_params.json")
with open(scaler_json_path, 'w', encoding='utf-8') as f:
    json.dump(scaler_params, f, indent=4)
print(f"Saved fitted scaler parameters to: {scaler_json_path}")

# Transform splits
scaled_train_df = train_df.copy()
scaled_val_df = val_df.copy()
scaled_test_df = test_df.copy()

scaled_feature_cols = [f"{c}_scaled" for c in FEATURE_COLS]
scaled_train_df[scaled_feature_cols] = scaler.transform(train_df[FEATURE_COLS])
scaled_val_df[scaled_feature_cols] = scaler.transform(val_df[FEATURE_COLS])
scaled_test_df[scaled_feature_cols] = scaler.transform(test_df[FEATURE_COLS])

scaled_train_df.to_csv(os.path.join(STAGE2_DIR, "train_data_scaled.csv"), index=False)
scaled_val_df.to_csv(os.path.join(STAGE2_DIR, "val_data_scaled.csv"), index=False)
scaled_test_df.to_csv(os.path.join(STAGE2_DIR, "test_data_scaled.csv"), index=False)
print("Saved scaled train, validation, and test datasets.")

# 8. Generate High-Quality EDA Visualizations
print("\nGenerating publication-quality Exploratory Data Analysis (EDA) visualizations...")
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams['font.sans-serif'] = 'Arial'
plt.rcParams['font.family'] = 'sans-serif'

# Plot 1: Cumulative Performance of 10 Stocks vs Nifty 50
plt.figure(figsize=(12, 6), dpi=300)
pivot_close = close_df.loc['2017-01-01':].copy()
norm_close = (pivot_close / pivot_close.iloc[0]) * 10000

for t in TICKER_MAP.keys():
    sym = TICKER_MAP[t][0]
    plt.plot(norm_close.index, norm_close[t], label=sym, alpha=0.75, linewidth=1.5)

plt.plot(norm_close.index, norm_close[BENCHMARK_TICKER], label='NIFTY 50 (Benchmark)',
         color='black', linewidth=2.8, linestyle='--')

plt.title("Cumulative Value of Rs. 10,000 Invested (2017 - 2026)", fontsize=14, fontweight='bold', pad=12)
plt.xlabel("Date", fontsize=11)
plt.ylabel("Portfolio Value (INR)", fontsize=11)
plt.yscale('log')
plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left', frameon=True, fontsize=9)
plt.tight_layout()
p1_path = os.path.join(EDA_DIR, "cumulative_returns.png")
plt.savefig(p1_path)
plt.close()
print(f"  [1/5] Generated: {p1_path}")

# Plot 2: Correlation Heatmap of Weekly Returns
plt.figure(figsize=(10, 8), dpi=300)
stock_ret_df = pd.DataFrame()
for t in TICKER_MAP.keys():
    stock_ret_df[TICKER_MAP[t][0]] = close_df[t].pct_change()
stock_ret_df['NIFTY 50'] = close_df[BENCHMARK_TICKER].pct_change()
stock_ret_clean = stock_ret_df.loc['2017-01-01':].dropna()

corr_matrix = stock_ret_clean.corr()
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
cmap = sns.diverging_palette(230, 20, as_cmap=True)

sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="Blues",
            cbar_kws={'label': 'Correlation Coefficient'}, linewidths=0.5)
plt.title("Correlation Matrix of Weekly Stock Returns (2017 - 2026)", fontsize=13, fontweight='bold', pad=12)
plt.tight_layout()
p2_path = os.path.join(EDA_DIR, "correlation_heatmap.png")
plt.savefig(p2_path)
plt.close()
print(f"  [2/5] Generated: {p2_path}")

# Plot 3: Risk vs Return Profile (Annualized)
plt.figure(figsize=(10, 6), dpi=300)
ann_ret = stock_ret_clean.mean() * 52 * 100
ann_vol = stock_ret_clean.std() * np.sqrt(52) * 100

for sym in ann_ret.index:
    color = 'crimson' if sym == 'NIFTY 50' else 'royalblue'
    plt.scatter(ann_vol[sym], ann_ret[sym], s=120, color=color, alpha=0.85, edgecolors='black')
    plt.text(ann_vol[sym] + 0.4, ann_ret[sym] - 0.2, sym, fontsize=9, fontweight='semibold')

plt.title("Annualized Risk vs. Return Profile (2017 - 2026)", fontsize=13, fontweight='bold', pad=12)
plt.xlabel("Annualized Volatility (%)", fontsize=11)
plt.ylabel("Annualized Expected Return (%)", fontsize=11)
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
p3_path = os.path.join(EDA_DIR, "risk_return_scatter.png")
plt.savefig(p3_path)
plt.close()
print(f"  [3/5] Generated: {p3_path}")

# Plot 4: Feature Distributions across All Stocks
fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=300)
sns.histplot(master_df['ret_1w'] * 100, bins=50, kde=True, ax=axes[0, 0], color='navy')
axes[0, 0].set_title("1-Week Return Distribution (%)", fontweight='bold')
axes[0, 0].set_xlabel("Weekly Return (%)")

sns.histplot(master_df['ret_4w'] * 100, bins=50, kde=True, ax=axes[0, 1], color='teal')
axes[0, 1].set_title("4-Week Cumulative Return Distribution (%)", fontweight='bold')
axes[0, 1].set_xlabel("4-Week Cumulative Return (%)")

sns.histplot(master_df['vol_8w'] * 100, bins=50, kde=True, ax=axes[1, 0], color='darkorange')
axes[1, 0].set_title("8-Week Rolling Volatility Distribution (%)", fontweight='bold')
axes[1, 0].set_xlabel("Weekly Volatility (%)")

sns.histplot(master_df['target_next_week_ret'] * 100, bins=50, kde=True, ax=axes[1, 1], color='forestgreen')
axes[1, 1].set_title("Next-Week Target Return Distribution (%)", fontweight='bold')
axes[1, 1].set_xlabel("Next-Week Return (%)")

plt.suptitle("Statistical Distributions of Predictive Features and Target", fontsize=14, fontweight='bold', y=0.98)
plt.tight_layout()
p4_path = os.path.join(EDA_DIR, "feature_distributions.png")
plt.savefig(p4_path)
plt.close()
print(f"  [4/5] Generated: {p4_path}")

# Plot 5: Timeline of Train, Validation, and Test Partitioning
plt.figure(figsize=(12, 3), dpi=300)
dates = master_df['date'].drop_duplicates().sort_values()
split_series = pd.Series(index=dates, dtype=str)
split_series.loc['2017-01-01':'2022-12-31'] = 'Training (2017 - 2022)'
split_series.loc['2023-01-01':'2024-12-31'] = 'Validation (2023 - 2024)'
split_series.loc['2025-01-01':] = 'Testing (2025 - 2026)'

color_map = {'Training (2017 - 2022)': '#2B6CB0', 'Validation (2023 - 2024)': '#DD6B20', 'Testing (2025 - 2026)': '#38A169'}
for category, col in color_map.items():
    cat_dates = split_series[split_series == category].index
    plt.barh(['Partition'], [len(cat_dates)], left=[(cat_dates[0] - dates.iloc[0]).days],
             color=col, label=f"{category} ({len(cat_dates)} weeks)", height=0.5)

plt.title("Strict Chronological Train / Validation / Test Timeline", fontsize=12, fontweight='bold', pad=10)
plt.xlabel("Timeline Progression (Days from 2017-01-01)", fontsize=10)
plt.legend(loc='upper right', frameon=True, fontsize=9)
plt.tight_layout()
p5_path = os.path.join(EDA_DIR, "chronological_split_timeline.png")
plt.savefig(p5_path)
plt.close()
print(f"  [5/5] Generated: {p5_path}")

print("=" * 80)
print("STAGE 2 PIPELINE EXECUTION COMPLETED SUCCESSFULLY!")
print("=" * 80)
