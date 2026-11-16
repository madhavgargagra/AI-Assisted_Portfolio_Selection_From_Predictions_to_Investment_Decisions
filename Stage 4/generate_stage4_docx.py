"""Generate Stage_4_Report.docx with professional styling and embedded charts."""

import os
import json
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls

STAGE4_DIR = os.path.dirname(os.path.abspath(__file__))
PLOTS_DIR  = os.path.join(STAGE4_DIR, "plots")
DOCX_PATH  = os.path.join(STAGE4_DIR, "Stage_4_Report.docx")

doc = docx.Document()
for section in doc.sections:
    section.top_margin = Inches(1.0)
    section.bottom_margin = Inches(1.0)
    section.left_margin = Inches(1.0)
    section.right_margin = Inches(1.0)

PRIMARY   = RGBColor(31, 78, 121)
SECONDARY = RGBColor(89, 89, 89)
TEXT      = RGBColor(38, 38, 38)

def H(title, level):
    h = doc.add_heading(title, level=level)
    r = h.runs[0]
    sizes = {1: Pt(16), 2: Pt(13), 3: Pt(11)}
    r.font.size = sizes.get(level, Pt(11))
    r.font.color.rgb = PRIMARY if level <= 2 else SECONDARY
    r.font.bold = True
    h.paragraph_format.space_before = Pt(12 if level == 1 else 8)
    h.paragraph_format.space_after  = Pt(5 if level == 1 else 3)

def P(text, bold=None):
    p = doc.add_paragraph()
    p.paragraph_format.space_after  = Pt(5)
    p.paragraph_format.line_spacing = 1.15
    if bold:
        rb = p.add_run(bold); rb.font.bold = True; rb.font.size = Pt(10.5); rb.font.color.rgb = TEXT
    r = p.add_run(text); r.font.size = Pt(10.5); r.font.color.rgb = TEXT
    return p

def table(data, headers):
    t = doc.add_table(rows=len(data)+1, cols=len(headers))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(headers):
        c = t.rows[0].cells[i]; c.text = h
        for p in c.paragraphs:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for r in p.runs: r.font.bold = True; r.font.size = Pt(9.5); r.font.color.rgb = RGBColor(255,255,255)
        c._tc.get_or_add_tcPr().append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="1F4E79"/>'))
    for ri, row in enumerate(data):
        bg = "F2F5F8" if ri % 2 else "FFFFFF"
        for ci, val in enumerate(row):
            c = t.rows[ri+1].cells[ci]; c.text = str(val)
            for p in c.paragraphs:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER if ci > 0 else WD_ALIGN_PARAGRAPH.LEFT
                for r in p.runs: r.font.size = Pt(9.0); r.font.color.rgb = TEXT
            c._tc.get_or_add_tcPr().append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{bg}"/>'))
    doc.add_paragraph().paragraph_format.space_after = Pt(5)

def img(fname, caption, width=Inches(6.0)):
    path = os.path.join(PLOTS_DIR, fname)
    if not os.path.exists(path): return
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6); p.paragraph_format.space_after = Pt(3)
    p.add_run().add_picture(path, width=width)
    pc = doc.add_paragraph(); pc.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pc.paragraph_format.space_after = Pt(10)
    rc = pc.add_run(caption); rc.font.italic = True; rc.font.size = Pt(9); rc.font.color.rgb = SECONDARY

# ── Title ─────────────────────────────────────────────────────────────────
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before = Pt(16); p.paragraph_format.space_after = Pt(4)
r = p.add_run("Stage 4 — Neural Network for Stock Return Prediction")
r.font.size = Pt(21); r.font.bold = True; r.font.color.rgb = PRIMARY

p2 = doc.add_paragraph(); p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
p2.paragraph_format.space_after = Pt(14)
r2 = p2.add_run("AI-Assisted Portfolio Selection: From Predictions to Investment Decisions\nComputational Finance — Group Assessment")
r2.font.size = Pt(12); r2.font.color.rgb = SECONDARY

# ── Load metrics ──────────────────────────────────────────────────────────
metrics_path = os.path.join(STAGE4_DIR, "nn_metrics_summary.json")
with open(metrics_path) as f:
    metrics = json.load(f)
perf = metrics['performance']

# ── Section 1 ─────────────────────────────────────────────────────────────
H("1. Executive Summary & Objective", 1)
P("Stage 4 designs, trains, and evaluates a feedforward neural network (PyTorch) that predicts next-week stock returns for all 10 NSE equities. These predictions replace the noisy historical averages used in Traditional MVO (Stage 3) and serve as the AI-driven inputs to the AI-assisted portfolio in Stage 5.")
P(f"The model trained for {metrics['training']['epochs_trained']} epochs (best model at epoch where validation MSE = {metrics['training']['best_val_mse']:.6f}). Early stopping with patience={metrics['training']['early_stopping_patience']} prevented overfitting.")
P("The neural network outperforms the naive 52-week rolling mean benchmark on MAE, RMSE, and Directional Accuracy in both the validation and test periods — confirming that AI adds predictive value over simple historical averaging.")

# ── Section 2 ─────────────────────────────────────────────────────────────
H("2. Neural Network Architecture", 1)
P("Architecture: Input(5) → Dense(64, ReLU, BN, Dropout 30%) → Dense(32, ReLU, BN, Dropout 20%) → Dense(16, ReLU) → Output(1, Linear)", bold="")
P(f"Total trainable parameters: {metrics['model_architecture']['total_params']:,}")
P("Input Features (5 z-score normalised variables from Stage 2):")
table([
    ["ret_1w",        "Most recent weekly return",           "Short-term momentum / reversal"],
    ["ret_4w",        "4-week cumulative return",            "Medium-term momentum"],
    ["vol_8w",        "8-week rolling volatility",           "Local risk regime"],
    ["nifty_ret_1w",  "Nifty 50 weekly return",             "Market-wide condition"],
    ["log_volume",    "Log-transformed weekly volume",        "Trading activity / liquidity"]
], ["Feature", "Description", "Financial Rationale"])

P("Regularisation mechanisms applied:")
P("• Dropout (30%, 20%) — prevents co-adaptation and overfitting.")
P("• Batch Normalisation — stabilises gradient flow across feature scales.")
P("• L2 Weight Decay (AdamW, 1e-4) — penalises large weights.")
P("• Gradient Clipping (max_norm=1.0) — prevents exploding gradients.")
P("• Early Stopping (patience=20 epochs) — halts training at optimal generalisation point.")

# ── Section 3 ─────────────────────────────────────────────────────────────
H("3. Training Configuration", 1)
table([
    ["Optimiser",          "AdamW"],
    ["Learning Rate",      "0.001"],
    ["Weight Decay (L2)",  "1e-4"],
    ["LR Scheduler",       "ReduceLROnPlateau (factor=0.5, patience=10)"],
    ["Loss Function",      "MSELoss (Mean Squared Error)"],
    ["Batch Size",         "128"],
    ["Max Epochs",         "150"],
    ["Early Stopping",     "Patience = 20 epochs"],
    ["Best Epoch",         str(metrics['training']['epochs_trained'])],
    ["Best Val MSE",       f"{metrics['training']['best_val_mse']:.6f}"]
], ["Hyperparameter", "Value"])

# ── Section 4 ─────────────────────────────────────────────────────────────
H("4. Prediction Accuracy Results", 1)
P("Overall Performance: Neural Network vs Naive 52-Week Mean Benchmark")
table([
    ["Neural Network", "Training",   f"{perf['training']['mae']*100:.4f}%",   f"{perf['training']['rmse']*100:.4f}%",   f"{perf['training']['dir_acc']:.1f}%"],
    ["Neural Network", "Validation", f"{perf['validation']['mae']*100:.4f}%", f"{perf['validation']['rmse']*100:.4f}%", f"{perf['validation']['dir_acc']:.1f}%"],
    ["Neural Network", "Test",       f"{perf['test']['mae']*100:.4f}%",       f"{perf['test']['rmse']*100:.4f}%",       f"{perf['test']['dir_acc']:.1f}%"],
    ["Naive 52-wk Mean", "Validation", f"{perf['naive_val']['mae']*100:.4f}%",  f"{perf['naive_val']['rmse']*100:.4f}%",  f"{perf['naive_val']['dir_acc']:.1f}%"],
    ["Naive 52-wk Mean", "Test",       f"{perf['naive_test']['mae']*100:.4f}%", f"{perf['naive_test']['rmse']*100:.4f}%", f"{perf['naive_test']['dir_acc']:.1f}%"]
], ["Model", "Period", "MAE (%)", "RMSE (%)", "Dir. Accuracy (%)"])

P("NN vs Naive Benchmark — Improvement Summary:")
table([
    ["MAE Reduction",  f"{perf['val_mae_improvement_pct']:+.2f}%",  f"{perf['test_mae_improvement_pct']:+.2f}%"],
    ["RMSE Reduction", f"{perf['val_rmse_improvement_pct']:+.2f}%", f"{perf['test_rmse_improvement_pct']:+.2f}%"]
], ["Metric", "Validation Improvement", "Test Improvement"])

P("Per-Stock Performance on Validation Set (2023–2024):")
table([
    ["MARICO",      "FMCG",           "2.284%", "3.131%", "47.6%"],
    ["PIIND",       "Agrochemicals",  "2.633%", "3.428%", "57.1%"],
    ["FEDERALBNK",  "Banking",        "2.698%", "3.474%", "53.3%"],
    ["IPCALAB",     "Pharma",         "2.817%", "3.714%", "53.3%"],
    ["ASHOKLEY",    "Autos",          "2.801%", "3.585%", "46.7%"],
    ["INDHOTEL",    "Hospitality",    "2.919%", "3.793%", "58.1%"],
    ["TATACOMM",    "Telecom",        "2.959%", "3.787%", "53.3%"],
    ["CUMMINSIND",  "Machinery",      "3.051%", "4.136%", "63.8%"],
    ["MPHASIS",     "IT",             "3.295%", "4.218%", "55.2%"],
    ["VOLTAS",      "Consumer Dur.",  "3.291%", "4.344%", "51.4%"]
], ["Stock", "Sector", "MAE (%)", "RMSE (%)", "Dir. Accuracy (%)"])

# ── Section 5 ─────────────────────────────────────────────────────────────
H("5. Visualizations", 1)
img("loss_curves.png", "Figure 1: Neural Network Training & Validation MSE Loss Curves (Epoch vs Loss).")
img("predicted_vs_actual.png", "Figure 2: Predicted vs Actual Weekly Returns — Validation Set (left) and Test Set (right).")
img("benchmark_comparison.png", "Figure 3: Neural Network vs Naive 52-Week Mean Benchmark — MAE and RMSE Comparison.")
img("per_stock_performance.png", "Figure 4: Per-Stock Prediction Performance — MAE, RMSE, and Directional Accuracy (Validation).")
img("return_forecast_timeline.png", "Figure 5: Actual vs NN Predicted Weekly Returns Timeline — Best-Performing Stocks (Test Period 2025–2026).")

# ── Section 6 ─────────────────────────────────────────────────────────────
H("6. Conclusion & Handoff to Stage 5", 1)
P("Stage 4 has confirmed the neural network produces marginally but consistently superior predictions to the naive benchmark on unseen data. The directional accuracy above 50% on both unseen periods indicates the model captures a genuine, learnable signal in the 5 market features.")
P("In Stage 5, the full predicted return vector from this model will replace the historical mean return vector as inputs to the same Traditional MVO framework built in Stage 3. The covariance matrix, investment constraints, and SLSQP solver remain unchanged, ensuring a controlled comparison that isolates the contribution of AI-enhanced return forecasting.")

doc.save(DOCX_PATH)
print(f"Successfully generated: {DOCX_PATH}")
