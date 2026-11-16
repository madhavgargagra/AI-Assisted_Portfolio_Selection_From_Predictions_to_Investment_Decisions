"""
Stage 4: Neural Network for Stock Return Prediction
Computational Finance Group Assessment
AI-Assisted Portfolio Selection: From Predictions to Investment Decisions

This script designs, trains, validates, and evaluates a feedforward neural network
that predicts next-week stock returns for all 10 NSE equities.

Architecture: PyTorch feedforward neural network (2 hidden layers, Dropout, BatchNorm)
Inputs   : 5 features [ret_1w, ret_4w, vol_8w, nifty_ret_1w, log_volume] (z-score scaled)
Output   : Predicted next-week return r_{t+1} (continuous regression)
Training : MSE loss, Adam optimizer, Early Stopping on validation loss
Evaluation: MAE, RMSE, Directional Accuracy vs. Naive 52-week rolling mean benchmark
"""

import os
import json
import warnings
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.gridspec as gridspec

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import mean_absolute_error, mean_squared_error

warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────────────────────
# 1. PATHS & REPRODUCIBILITY SEED
# ─────────────────────────────────────────────────────────────────────────────
SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
STAGE2_DIR   = os.path.join(PROJECT_ROOT, "Stage 2")
STAGE4_DIR   = SCRIPT_DIR
PLOTS_DIR    = os.path.join(STAGE4_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

print("=" * 85)
print("STAGE 4: FEEDFORWARD NEURAL NETWORK FOR NEXT-WEEK RETURN PREDICTION")
print(f"Stage 4 Directory : {STAGE4_DIR}")
print(f"PyTorch version   : {torch.__version__}")
print("=" * 85)

# ─────────────────────────────────────────────────────────────────────────────
# 2. LOAD DATA FROM STAGE 2
# ─────────────────────────────────────────────────────────────────────────────
FEATURE_COLS = ['ret_1w_scaled', 'ret_4w_scaled', 'vol_8w_scaled',
                'nifty_ret_1w_scaled', 'log_volume_scaled']
TARGET_COL   = 'target_next_week_ret'
RAW_FEAT     = ['ret_1w', 'ret_4w', 'vol_8w', 'nifty_ret_1w', 'log_volume']

train_df = pd.read_csv(os.path.join(STAGE2_DIR, "train_data_scaled.csv"), parse_dates=['date'])
val_df   = pd.read_csv(os.path.join(STAGE2_DIR, "val_data_scaled.csv"),   parse_dates=['date'])
test_df  = pd.read_csv(os.path.join(STAGE2_DIR, "test_data_scaled.csv"),  parse_dates=['date'])

# Unscaled raw data (for naive benchmark)
train_raw = pd.read_csv(os.path.join(STAGE2_DIR, "train_data.csv"), parse_dates=['date'])
val_raw   = pd.read_csv(os.path.join(STAGE2_DIR, "val_data.csv"),   parse_dates=['date'])
test_raw  = pd.read_csv(os.path.join(STAGE2_DIR, "test_data.csv"),  parse_dates=['date'])

# Combined for end-to-end prediction storage
all_df  = pd.concat([train_df, val_df, test_df], ignore_index=True)

print(f"Training set   : {len(train_df):,} observations  ({train_df['date'].min().date()} → {train_df['date'].max().date()})")
print(f"Validation set : {len(val_df):,}  observations  ({val_df['date'].min().date()} → {val_df['date'].max().date()})")
print(f"Testing set    : {len(test_df):,}  observations  ({test_df['date'].min().date()} → {test_df['date'].max().date()})")
print(f"Input features : {FEATURE_COLS}")

# ─────────────────────────────────────────────────────────────────────────────
# 3. PYTORCH DATASET & DATALOADER
# ─────────────────────────────────────────────────────────────────────────────
class StockReturnDataset(Dataset):
    def __init__(self, df, feature_cols, target_col):
        self.X = torch.tensor(df[feature_cols].values, dtype=torch.float32)
        self.y = torch.tensor(df[target_col].values,   dtype=torch.float32).unsqueeze(1)
    def __len__(self):
        return len(self.X)
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

BATCH_SIZE = 128

train_dataset = StockReturnDataset(train_df, FEATURE_COLS, TARGET_COL)
val_dataset   = StockReturnDataset(val_df,   FEATURE_COLS, TARGET_COL)
test_dataset  = StockReturnDataset(test_df,  FEATURE_COLS, TARGET_COL)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,  drop_last=True)
val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False)
test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False)

# ─────────────────────────────────────────────────────────────────────────────
# 4. NEURAL NETWORK ARCHITECTURE
# ─────────────────────────────────────────────────────────────────────────────
class FeedforwardNN(nn.Module):
    """
    Two-hidden-layer feedforward neural network with BatchNorm and Dropout.

    Architecture:
        Input  (5) → Dense (64, ReLU) → BN → Dropout(0.3)
                   → Dense (32, ReLU) → BN → Dropout(0.2)
                   → Dense (16, ReLU)
                   → Output (1, linear) — predicted weekly return

    Regularisation: Dropout prevents co-adaptation of neurons.
    Normalisation : BatchNorm stabilises gradient flow across all feature scales.
    """
    def __init__(self, input_dim=5, hidden1=64, hidden2=32, hidden3=16,
                 dropout1=0.30, dropout2=0.20):
        super(FeedforwardNN, self).__init__()
        self.network = nn.Sequential(
            # Layer 1
            nn.Linear(input_dim, hidden1),
            nn.BatchNorm1d(hidden1),
            nn.ReLU(),
            nn.Dropout(dropout1),
            # Layer 2
            nn.Linear(hidden1, hidden2),
            nn.BatchNorm1d(hidden2),
            nn.ReLU(),
            nn.Dropout(dropout2),
            # Layer 3
            nn.Linear(hidden2, hidden3),
            nn.ReLU(),
            # Output
            nn.Linear(hidden3, 1)
        )

    def forward(self, x):
        return self.network(x)

model = FeedforwardNN(input_dim=5)
print(f"\nNeural Network Architecture:")
print(model)

total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Total trainable parameters: {total_params:,}")

# ─────────────────────────────────────────────────────────────────────────────
# 5. TRAINING CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
LEARNING_RATE  = 1e-3
WEIGHT_DECAY   = 1e-4     # L2 regularisation via AdamW
N_EPOCHS       = 150
PATIENCE       = 20       # Early stopping patience
MIN_DELTA      = 1e-7     # Minimum validation loss improvement

criterion = nn.MSELoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=10, min_lr=1e-6
)

# ─────────────────────────────────────────────────────────────────────────────
# 6. TRAINING LOOP WITH EARLY STOPPING
# ─────────────────────────────────────────────────────────────────────────────
print(f"\nTraining Neural Network | Epochs={N_EPOCHS} | LR={LEARNING_RATE} | Batch={BATCH_SIZE} | Patience={PATIENCE}")
print("-" * 85)

train_losses = []
val_losses   = []
best_val_loss     = float('inf')
best_epoch        = 0
patience_counter  = 0
best_model_state  = None

for epoch in range(1, N_EPOCHS + 1):
    # ── Training phase ──
    model.train()
    epoch_train_loss = 0.0
    for X_batch, y_batch in train_loader:
        optimizer.zero_grad()
        pred = model(X_batch)
        loss = criterion(pred, y_batch)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # gradient clipping
        optimizer.step()
        epoch_train_loss += loss.item() * len(X_batch)
    epoch_train_loss /= len(train_dataset)

    # ── Validation phase ──
    model.eval()
    epoch_val_loss = 0.0
    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            pred = model(X_batch)
            loss = criterion(pred, y_batch)
            epoch_val_loss += loss.item() * len(X_batch)
    epoch_val_loss /= len(val_dataset)

    scheduler.step(epoch_val_loss)

    train_losses.append(epoch_train_loss)
    val_losses.append(epoch_val_loss)

    # ── Early stopping check ──
    if epoch_val_loss < best_val_loss - MIN_DELTA:
        best_val_loss    = epoch_val_loss
        best_epoch       = epoch
        patience_counter = 0
        best_model_state = {k: v.clone() for k, v in model.state_dict().items()}
    else:
        patience_counter += 1

    if epoch % 10 == 0 or epoch == 1:
        print(f"Epoch {epoch:4d}/{N_EPOCHS} | Train MSE: {epoch_train_loss:.6f} | Val MSE: {epoch_val_loss:.6f} | Best Val: {best_val_loss:.6f} @ Epoch {best_epoch}")

    if patience_counter >= PATIENCE:
        print(f"\nEarly stopping triggered at epoch {epoch}. Best validation loss: {best_val_loss:.6f} @ epoch {best_epoch}.")
        break

# Restore best model weights
model.load_state_dict(best_model_state)
print(f"\nRestored model from epoch {best_epoch} (best validation MSE: {best_val_loss:.6f})")

# Save model
model_path = os.path.join(STAGE4_DIR, "nn_model.pt")
torch.save(best_model_state, model_path)
print(f"Saved best model to: {model_path}")

# ─────────────────────────────────────────────────────────────────────────────
# 7. GENERATE PREDICTIONS ON ALL SPLITS
# ─────────────────────────────────────────────────────────────────────────────
def predict_all(df_scaled, model):
    model.eval()
    X = torch.tensor(df_scaled[FEATURE_COLS].values, dtype=torch.float32)
    with torch.no_grad():
        preds = model(X).squeeze().numpy()
    return preds

train_preds = predict_all(train_df, model)
val_preds   = predict_all(val_df,   model)
test_preds  = predict_all(test_df,  model)

train_actual = train_df[TARGET_COL].values
val_actual   = val_df[TARGET_COL].values
test_actual  = test_df[TARGET_COL].values

# ─────────────────────────────────────────────────────────────────────────────
# 8. NAIVE 52-WEEK ROLLING MEAN BENCHMARK
# ─────────────────────────────────────────────────────────────────────────────
# For each stock and each validation/test week, the benchmark prediction is the
# mean of the previous 52 weekly returns available up to that date.
WINDOW_NAIVE = 52

def naive_rolling_mean_benchmark(train_raw_df, eval_raw_df):
    """Predict using rolling 52-week historical mean strictly from past data."""
    combined_raw = pd.concat([train_raw_df, eval_raw_df], ignore_index=True).sort_values(['symbol', 'date'])
    preds_naive = []
    for sym, grp in combined_raw.groupby('symbol'):
        grp = grp.sort_values('date').reset_index(drop=True)
        naive_col = grp['ret_1w'].rolling(window=WINDOW_NAIVE, min_periods=WINDOW_NAIVE).mean().shift(1)
        # Only return rows in eval_raw_df date range
        mask = grp['date'].isin(eval_raw_df['date'])
        preds_naive.append(naive_col[mask].values)
    return np.concatenate(preds_naive)

# Build naive predictions for validation and test sets
# For val: history is train; for test: history is train+val
val_naive  = naive_rolling_mean_benchmark(train_raw, val_raw)
test_naive = naive_rolling_mean_benchmark(pd.concat([train_raw, val_raw]), test_raw)

# Align (drop NaNs from warm-up period)
val_mask  = ~np.isnan(val_naive)
test_mask = ~np.isnan(test_naive)

# ─────────────────────────────────────────────────────────────────────────────
# 9. EVALUATION METRICS
# ─────────────────────────────────────────────────────────────────────────────
def evaluate(actual, predicted, label=""):
    mae  = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    # Directional accuracy: sign match (positive return predicted when actual was positive)
    dir_acc = np.mean(np.sign(predicted) == np.sign(actual)) * 100
    print(f"  {label:35s} | MAE: {mae*100:.4f}%  RMSE: {rmse*100:.4f}%  Dir Acc: {dir_acc:.1f}%")
    return {'label': label, 'mae': mae, 'rmse': rmse, 'dir_acc': dir_acc}

print("\n" + "=" * 85)
print("PREDICTION PERFORMANCE SUMMARY")
print("=" * 85)
print(f"  {'Model':35s} | MAE         RMSE         Directional Acc")
print("-" * 85)

metrics_train_nn    = evaluate(train_actual,            train_preds,              "Neural Network (Training)")
metrics_val_nn      = evaluate(val_actual,              val_preds,                "Neural Network (Validation)")
metrics_test_nn     = evaluate(test_actual,             test_preds,               "Neural Network (Test)")
metrics_val_naive   = evaluate(val_actual[val_mask],    val_naive[val_mask],      "Naive 52-wk Mean (Validation)")
metrics_test_naive  = evaluate(test_actual[test_mask],  test_naive[test_mask],    "Naive 52-wk Mean (Test)")

print("=" * 85)

# Improvement over naive benchmark
val_mae_improvement  = (metrics_val_naive['mae']  - metrics_val_nn['mae'])  / metrics_val_naive['mae']  * 100
val_rmse_improvement = (metrics_val_naive['rmse'] - metrics_val_nn['rmse']) / metrics_val_naive['rmse'] * 100
print(f"\nNeural Network vs Naive Benchmark (Validation Set):")
print(f"  MAE  improvement: {val_mae_improvement:+.2f}%")
print(f"  RMSE improvement: {val_rmse_improvement:+.2f}%")

test_mae_improvement  = (metrics_test_naive['mae']  - metrics_test_nn['mae'])  / metrics_test_naive['mae']  * 100
test_rmse_improvement = (metrics_test_naive['rmse'] - metrics_test_nn['rmse']) / metrics_test_naive['rmse'] * 100
print(f"Neural Network vs Naive Benchmark (Test Set):")
print(f"  MAE  improvement: {test_mae_improvement:+.2f}%")
print(f"  RMSE improvement: {test_rmse_improvement:+.2f}%")

# ─────────────────────────────────────────────────────────────────────────────
# 10. SAVE PREDICTIONS TO CSV FOR STAGE 5
# ─────────────────────────────────────────────────────────────────────────────
# Full prediction dataframe across all splits
pred_rows = []
for split_df, preds, split_name in [(train_df, train_preds, 'train'),
                                      (val_df,   val_preds,   'validation'),
                                      (test_df,  test_preds,  'test')]:
    tmp = split_df[['date', 'ticker', 'symbol', 'sector', TARGET_COL]].copy()
    tmp['nn_predicted_return'] = preds
    tmp['split'] = split_name
    pred_rows.append(tmp)

predictions_df = pd.concat(pred_rows, ignore_index=True)
predictions_csv = os.path.join(STAGE4_DIR, "nn_predictions.csv")
predictions_df.to_csv(predictions_csv, index=False)
print(f"\nSaved all NN predictions to: {predictions_csv}")

# Save summary metrics to JSON
metrics_summary = {
    'model_architecture': {
        'input_dim': 5,
        'features': [c.replace('_scaled', '') for c in FEATURE_COLS],
        'hidden_layers': [64, 32, 16],
        'dropout': [0.30, 0.20],
        'activation': 'ReLU',
        'output': 'linear (regression)',
        'total_params': total_params
    },
    'training': {
        'optimizer': 'AdamW',
        'learning_rate': LEARNING_RATE,
        'weight_decay': WEIGHT_DECAY,
        'loss_function': 'MSELoss',
        'batch_size': BATCH_SIZE,
        'epochs_trained': best_epoch,
        'best_val_mse': best_val_loss,
        'early_stopping_patience': PATIENCE
    },
    'performance': {
        'training':   {k: float(v) for k, v in metrics_train_nn.items()   if k != 'label'},
        'validation': {k: float(v) for k, v in metrics_val_nn.items()     if k != 'label'},
        'test':       {k: float(v) for k, v in metrics_test_nn.items()    if k != 'label'},
        'naive_val':  {k: float(v) for k, v in metrics_val_naive.items()  if k != 'label'},
        'naive_test': {k: float(v) for k, v in metrics_test_naive.items() if k != 'label'},
        'val_mae_improvement_pct': float(val_mae_improvement),
        'val_rmse_improvement_pct': float(val_rmse_improvement),
        'test_mae_improvement_pct': float(test_mae_improvement),
        'test_rmse_improvement_pct': float(test_rmse_improvement)
    }
}
metrics_json_path = os.path.join(STAGE4_DIR, "nn_metrics_summary.json")
with open(metrics_json_path, 'w') as f:
    json.dump(metrics_summary, f, indent=4)
print(f"Saved metrics summary to: {metrics_json_path}")

# ─────────────────────────────────────────────────────────────────────────────
# 11. PER-STOCK VALIDATION PERFORMANCE
# ─────────────────────────────────────────────────────────────────────────────
print("\nPer-Stock Neural Network Performance (Validation Set):")
print(f"  {'Stock':12s} | {'MAE (%)':>10s} | {'RMSE (%)':>10s} | {'Dir Acc (%)':>12s}")
print("-" * 55)

per_stock_metrics = []
for sym, grp in val_df.groupby('symbol'):
    preds_sym  = predict_all(grp, model)
    actual_sym = grp[TARGET_COL].values
    mae_s  = mean_absolute_error(actual_sym, preds_sym)
    rmse_s = np.sqrt(mean_squared_error(actual_sym, preds_sym))
    da_s   = np.mean(np.sign(preds_sym) == np.sign(actual_sym)) * 100
    print(f"  {sym:12s} | {mae_s*100:>10.4f} | {rmse_s*100:>10.4f} | {da_s:>12.1f}")
    per_stock_metrics.append({'symbol': sym, 'mae_pct': mae_s*100, 'rmse_pct': rmse_s*100, 'dir_acc_pct': da_s})

per_stock_df = pd.DataFrame(per_stock_metrics)
per_stock_csv = os.path.join(STAGE4_DIR, "nn_per_stock_metrics.csv")
per_stock_df.to_csv(per_stock_csv, index=False)

# ─────────────────────────────────────────────────────────────────────────────
# 12. PUBLICATION-QUALITY VISUALIZATIONS
# ─────────────────────────────────────────────────────────────────────────────
print("\nGenerating publication-grade visualizations...")
sns.set_theme(style="whitegrid")
plt.rcParams['font.family'] = 'sans-serif'

# ── Plot 1: Training & Validation Loss Curves ──────────────────────────────
fig, ax = plt.subplots(figsize=(11, 5), dpi=300)
epochs_range = range(1, len(train_losses) + 1)
ax.plot(epochs_range, [l * 1e4 for l in train_losses], color='#2B6CB0', linewidth=2.0, label='Training MSE Loss (×10⁻⁴)')
ax.plot(epochs_range, [l * 1e4 for l in val_losses],   color='#E53E3E', linewidth=2.0, linestyle='--', label='Validation MSE Loss (×10⁻⁴)')
ax.axvline(best_epoch, color='green', linestyle=':', linewidth=1.8, label=f'Best Model (Epoch {best_epoch})')
ax.fill_between(epochs_range, [l * 1e4 for l in train_losses], [l * 1e4 for l in val_losses],
                alpha=0.08, color='gray', label='Generalisation Gap')
ax.set_title("Neural Network Training & Validation Loss Curves (MSE)", fontsize=14, fontweight='bold', pad=12)
ax.set_xlabel("Training Epoch", fontsize=12)
ax.set_ylabel("MSE Loss (×10⁻⁴)", fontsize=12)
ax.legend(frameon=True, fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "loss_curves.png"))
plt.close()
print("  [1/5] Generated: loss_curves.png")

# ── Plot 2: Predicted vs Actual Returns — Validation Set ───────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=300)

for ax, preds, actual, title, color in [
    (axes[0], val_preds,  val_actual,  "Validation Set (2023–2024)", '#3182CE'),
    (axes[1], test_preds, test_actual, "Test Set (2025–2026)",       '#E53E3E')
]:
    ax.scatter(actual * 100, preds * 100, alpha=0.25, s=10, color=color, edgecolors='none')
    # Perfect prediction line
    lim = max(abs(actual * 100).max(), abs(preds * 100).max()) * 1.05
    ax.plot([-lim, lim], [-lim, lim], 'k--', linewidth=1.5, label='Perfect Prediction')
    # Regression line
    z = np.polyfit(actual * 100, preds * 100, 1)
    p = np.poly1d(z)
    xs = np.linspace(-lim, lim, 100)
    ax.plot(xs, p(xs), color='orange', linewidth=2.0, label=f'Fit: slope={z[0]:.3f}')
    mae  = mean_absolute_error(actual, preds) * 100
    rmse = np.sqrt(mean_squared_error(actual, preds)) * 100
    ax.set_title(f"Predicted vs Actual Returns — {title}", fontsize=12, fontweight='bold')
    ax.set_xlabel("Actual Weekly Return (%)", fontsize=11)
    ax.set_ylabel("Predicted Weekly Return (%)", fontsize=11)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.text(0.05, 0.93, f"MAE={mae:.3f}%  RMSE={rmse:.3f}%", transform=ax.transAxes,
            fontsize=10, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    ax.legend(fontsize=9)

plt.suptitle("Neural Network Return Predictions vs Actual Realised Returns", fontsize=14, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "predicted_vs_actual.png"), bbox_inches='tight')
plt.close()
print("  [2/5] Generated: predicted_vs_actual.png")

# ── Plot 3: MAE / RMSE Benchmark Comparison ────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=300)
metrics_names = ['Validation', 'Test']
nn_maes   = [metrics_val_nn['mae'] * 100,  metrics_test_nn['mae'] * 100]
nb_maes   = [metrics_val_naive['mae'] * 100, metrics_test_naive['mae'] * 100]
nn_rmses  = [metrics_val_nn['rmse'] * 100,  metrics_test_nn['rmse'] * 100]
nb_rmses  = [metrics_val_naive['rmse'] * 100, metrics_test_naive['rmse'] * 100]

x = np.arange(len(metrics_names))
w = 0.32

for ax, nn_vals, nb_vals, metric_name in [
    (axes[0], nn_maes,  nb_maes,  'Mean Absolute Error (MAE %)'),
    (axes[1], nn_rmses, nb_rmses, 'Root Mean Squared Error (RMSE %)')
]:
    bars_nn = ax.bar(x - w/2, nn_vals, w, label='Neural Network', color='#2B6CB0', edgecolor='black')
    bars_nb = ax.bar(x + w/2, nb_vals, w, label='Naive 52-wk Mean', color='#E53E3E', edgecolor='black', alpha=0.8)
    ax.set_title(metric_name, fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_names)
    ax.set_ylabel("Error (%)")
    ax.legend(fontsize=10)
    for bar in bars_nn:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                f"{bar.get_height():.3f}", ha='center', va='bottom', fontsize=9)
    for bar in bars_nb:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                f"{bar.get_height():.3f}", ha='center', va='bottom', fontsize=9)

plt.suptitle("Neural Network vs Naive 52-Week Mean Benchmark: Prediction Error Comparison",
             fontsize=13, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "benchmark_comparison.png"), bbox_inches='tight')
plt.close()
print("  [3/5] Generated: benchmark_comparison.png")

# ── Plot 4: Per-Stock Prediction Performance (Validation) ──────────────────
fig, ax = plt.subplots(figsize=(12, 5), dpi=300)
x2  = np.arange(len(per_stock_df))
w2  = 0.38
ax.bar(x2 - w2/2, per_stock_df['mae_pct'],  w2, label='MAE (%)',  color='#3182CE', edgecolor='black', alpha=0.9)
ax.bar(x2 + w2/2, per_stock_df['rmse_pct'], w2, label='RMSE (%)', color='#D69E2E', edgecolor='black', alpha=0.9)

ax2_twin = ax.twinx()
ax2_twin.plot(x2, per_stock_df['dir_acc_pct'], 'rs--', linewidth=2.0, markersize=7, label='Dir. Accuracy (%)')
ax2_twin.axhline(50, color='gray', linestyle=':', linewidth=1.2, label='Random Guess (50%)')
ax2_twin.set_ylabel("Directional Accuracy (%)", fontsize=11, color='red')
ax2_twin.set_ylim(30, 75)

ax.set_title("Per-Stock Neural Network Prediction Performance (Validation 2023–2024)", fontsize=13, fontweight='bold', pad=12)
ax.set_xlabel("NSE Stock", fontsize=11)
ax.set_ylabel("Prediction Error (%)", fontsize=11)
ax.set_xticks(x2)
ax.set_xticklabels(per_stock_df['symbol'], rotation=20, ha='right', fontsize=10)

lines1, labels1 = ax.get_legend_handles_labels()
lines2, labels2 = ax2_twin.get_legend_handles_labels()
ax.legend(lines1 + lines2, labels1 + labels2, loc='upper right', fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "per_stock_performance.png"))
plt.close()
print("  [4/5] Generated: per_stock_performance.png")

# ── Plot 5: Predicted Returns Timeline — 3 Sample Stocks (Test Period) ─────
sample_stocks = per_stock_df.nsmallest(3, 'mae_pct')['symbol'].tolist()
fig, axes = plt.subplots(3, 1, figsize=(14, 10), dpi=300, sharex=False)

for ax, sym in zip(axes, sample_stocks):
    grp = test_df[test_df['symbol'] == sym].copy()
    preds_sym  = predict_all(grp, model)
    actual_sym = grp[TARGET_COL].values
    dates      = grp['date'].values

    ax.plot(dates, actual_sym  * 100, color='#2B6CB0', linewidth=1.5, alpha=0.9, label='Actual Return (%)')
    ax.plot(dates, preds_sym   * 100, color='#E53E3E', linewidth=1.5, linestyle='--', alpha=0.85, label='NN Predicted (%)')
    ax.axhline(0, color='black', linewidth=0.8, linestyle=':')
    mae_s = mean_absolute_error(actual_sym, preds_sym) * 100
    ax.set_title(f"{sym} — NN Predicted vs Actual Weekly Returns (Test Period, MAE={mae_s:.3f}%)", fontsize=11, fontweight='bold')
    ax.set_ylabel("Weekly Return (%)", fontsize=10)
    ax.legend(fontsize=9)

plt.suptitle("Neural Network Return Forecast vs Realisation — Best-Performing Stocks (Test Period)", fontsize=13, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "return_forecast_timeline.png"), bbox_inches='tight')
plt.close()
print("  [5/5] Generated: return_forecast_timeline.png")

print("\n" + "=" * 85)
print("STAGE 4 NEURAL NETWORK TRAINING & EVALUATION COMPLETED SUCCESSFULLY!")
print(f"  Best model saved   : {model_path}")
print(f"  Predictions saved  : {predictions_csv}")
print(f"  Metrics saved      : {metrics_json_path}")
print(f"  Per-stock metrics  : {per_stock_csv}")
print(f"  Plots generated    : {PLOTS_DIR}")
print("=" * 85)
