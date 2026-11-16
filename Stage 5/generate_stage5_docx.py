"""
Script to generate Stage_5_Report.docx with professional styling, formatted tables,
and embedded figures from Stage 5 outputs.
"""

import os
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls

STAGE5_DIR = os.path.dirname(os.path.abspath(__file__))
PLOTS_DIR  = os.path.join(STAGE5_DIR, "plots")
DOCX_PATH  = os.path.join(STAGE5_DIR, "Stage_5_Report.docx")

doc = docx.Document()
for section in doc.sections:
    section.top_margin = Inches(1.0)
    section.bottom_margin = Inches(1.0)
    section.left_margin = Inches(1.0)
    section.right_margin = Inches(1.0)

PRIMARY   = RGBColor(31, 78, 121)    # Deep Navy
SECONDARY = RGBColor(89, 89, 89)     # Slate Gray
TEXT      = RGBColor(38, 38, 38)     # Charcoal

def add_header(title, level):
    h = doc.add_heading(title, level=level)
    r = h.runs[0]
    sizes = {1: Pt(16), 2: Pt(13), 3: Pt(11)}
    r.font.size = sizes.get(level, Pt(11))
    r.font.color.rgb = PRIMARY if level <= 2 else SECONDARY
    r.font.bold = True
    h.paragraph_format.space_before = Pt(12 if level == 1 else 8)
    h.paragraph_format.space_after  = Pt(5 if level == 1 else 3)

def add_para(text, bold_prefix=None, italic=False):
    p = doc.add_paragraph()
    p.paragraph_format.space_after  = Pt(5)
    p.paragraph_format.line_spacing = 1.15
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        rb.font.bold = True
        rb.font.size = Pt(10.5)
        rb.font.color.rgb = TEXT
    r = p.add_run(text)
    r.font.size = Pt(10.5)
    r.font.color.rgb = TEXT
    r.font.italic = italic
    return p

def add_styled_table(df_data, headers):
    t = doc.add_table(rows=len(df_data) + 1, cols=len(headers))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    
    # Header Row
    for i, h in enumerate(headers):
        c = t.rows[0].cells[i]
        c.text = str(h)
        for p in c.paragraphs:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for r in p.runs:
                r.font.bold = True
                r.font.size = Pt(9.5)
                r.font.color.rgb = RGBColor(255, 255, 255)
        c._tc.get_or_add_tcPr().append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="1F4E79"/>'))
        
    # Data Rows
    for ri, row in enumerate(df_data):
        bg = "F2F5F8" if ri % 2 else "FFFFFF"
        for ci, val in enumerate(row):
            c = t.rows[ri + 1].cells[ci]
            c.text = str(val)
            for p in c.paragraphs:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER if ci > 1 else WD_ALIGN_PARAGRAPH.LEFT
                for r in p.runs:
                    r.font.size = Pt(9.0)
                    r.font.color.rgb = TEXT
            c._tc.get_or_add_tcPr().append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{bg}"/>'))
    doc.add_paragraph().paragraph_format.space_after = Pt(5)

def add_image_if_exists(fname, caption, width=Inches(6.2)):
    path = os.path.join(PLOTS_DIR, fname)
    if not os.path.exists(path): return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after  = Pt(3)
    p.add_run().add_picture(path, width=width)
    
    pc = doc.add_paragraph()
    pc.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pc.paragraph_format.space_after = Pt(10)
    rc = pc.add_run(caption)
    rc.font.italic = True
    rc.font.size = Pt(9)
    rc.font.color.rgb = SECONDARY

# --- Title Block ---
p_title = doc.add_paragraph()
p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
p_title.paragraph_format.space_before = Pt(16)
p_title.paragraph_format.space_after  = Pt(4)
run_title = p_title.add_run("Stage 5 — AI-Assisted Investment Portfolio Construction")
run_title.font.size = Pt(21)
run_title.font.bold = True
run_title.font.color.rgb = PRIMARY

p_sub = doc.add_paragraph()
p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
p_sub.paragraph_format.space_after = Pt(14)
run_sub = p_sub.add_run("AI-Assisted Portfolio Selection: From Predictions to Investment Decisions\nComputational Finance — Group Assessment")
run_sub.font.size = Pt(12)
run_sub.font.color.rgb = SECONDARY

# Section 1
add_header("1. Executive Summary & Objective", 1)
add_para("The objective of Stage 5 is to translate the feedforward neural network return predictions from Stage 4 into optimal portfolio allocations using Mean-Variance Optimization (MVO). In quantitative finance, selecting stocks purely based on predicted returns leads to extreme risk concentration. Stage 5 combines forward-looking return forecasts with historical covariance matrices to balance expected return and portfolio risk under identical institutional constraints.")
add_para("To ensure a rigorous, scientifically valid comparison with Stage 3, the risk estimation method (covariance matrix), optimization objective (Sharpe maximization and quadratic utility), numerical solver (SLSQP), and constraints (sum w_i = 100%, w_i >= 0%, w_i <= 30%) remain identical. The sole difference is replacing historical average return estimates with the neural network's forward-looking predictions.")

# Section 2
add_header("2. Mathematical Formulation: AI-Assisted MVO", 1)
add_para("The AI-Assisted Maximum Sharpe Ratio Portfolio maximizes excess return per unit of volatility using neural network predictions:")
add_para("max [w^T μ_NN - Rf] / sqrt(w^T Σ w)  subject to  sum(w_i) = 1.0,  0 <= w_i <= 0.30")
add_para("The AI-Assisted Quadratic Utility Maximization balances expected return against a variance penalty for risk-aversion parameter λ:")
add_para("max w^T μ_NN - (λ / 2) w^T Σ w  subject to  sum(w_i) = 1.0,  0 <= w_i <= 0.30")

# Section 3
add_header("3. Return Expectations: Historical Mean vs. AI Predictions", 1)
df_exp = [
    ["ASHOKLEY",   "Automobiles",         "19.24%", "29.23%", "+9.99% pts",  "42.08%"],
    ["CUMMINSIND", "Industrial Machinery", "16.36%", "26.03%", "+9.67% pts",  "33.05%"],
    ["FEDERALBNK", "Banking & Financials", "20.32%", "29.13%", "+8.82% pts",  "37.93%"],
    ["INDHOTEL",   "Hospitality",         "29.38%", "28.25%", "-1.13% pts",  "38.39%"],
    ["IPCALAB",    "Pharmaceuticals",     "24.01%", "28.37%", "+4.36% pts",  "31.23%"],
    ["MARICO",     "FMCG / Staples",      "15.32%", "29.89%", "+14.58% pts", "22.82%"],
    ["MPHASIS",    "Information Tech.",   "29.60%", "28.90%", "-0.70% pts",  "31.62%"],
    ["PIIND",      "Agrochemicals",       "28.63%", "31.83%", "+3.20% pts",  "31.50%"],
    ["TATACOMM",   "Telecommunications",  "28.90%", "30.49%", "+1.59% pts",  "40.59%"],
    ["VOLTAS",     "Consumer Durables",   "19.71%", "28.98%", "+9.27% pts",  "30.55%"]
]
add_styled_table(df_exp, ["Symbol", "Sector", "Hist. Mean", "AI Pred. Mean", "Difference", "Ann. Volatility"])

# Section 4
add_header("4. Asset Allocation Shift: Traditional vs. AI-Assisted MVO", 1)
df_shifts = [
    ["MARICO",     "FMCG Staples",        "6.40%",  "30.00%", "+23.60% pts", "Massive Inflow: Hits 30% cap due to low volatility."],
    ["VOLTAS",     "Consumer Durables",   "0.00%",  "7.37%",  "+7.37% pts",  "Entry: Zeroed in Traditional MVO, included by AI."],
    ["FEDERALBNK", "Banking",             "0.00%",  "5.62%",  "+5.62% pts",  "Entry: Attractive risk-reward identified by AI."],
    ["CUMMINSIND", "Industrial Machinery","0.00%",  "1.71%",  "+1.71% pts",  "Entry: Industrial capex exposure added."],
    ["ASHOKLEY",   "Automobiles",         "0.00%",  "0.43%",  "+0.43% pts",  "Entry: Small cyclical auto allocation."],
    ["IPCALAB",    "Pharmaceuticals",     "18.03%", "16.04%", "-1.99% pts",  "Stable core defensive healthcare holding."],
    ["TATACOMM",   "Telecommunications",  "5.50%",  "0.94%",  "-4.56% pts",  "Trimmed due to high volatility (40.6%)."],
    ["PIIND",      "Agrochemicals",       "23.54%", "13.36%", "-10.18% pts", "Profit-taking; reduced from extreme weight."],
    ["MPHASIS",    "Information Tech.",   "30.00%", "19.43%", "-10.57% pts", "De-concentration: Capital freed to diversify."],
    ["INDHOTEL",   "Hospitality",         "16.52%", "5.09%",  "-11.43% pts", "Risk Reduction: High-beta cyclical trimmed."]
]
add_styled_table(df_shifts, ["Symbol", "Sector", "Trad MVO", "AI MVO", "Weight Shift", "Rationale"])

# Section 5
add_header("5. Portfolio Performance Comparison (Expected Characteristics)", 1)
df_perf = [
    ["Equal-Weight (1/N)",          "23.15%", "19.88%", "0.837", "0.100", "10.00"],
    ["Traditional MVO (Min Var)",   "22.19%", "16.75%", "0.937", "0.181", "5.52"],
    ["Traditional MVO (Max Sharpe)","27.38%", "19.32%", "1.080", "0.212", "4.71"],
    ["Traditional MVO Utility λ=2", "28.75%", "21.07%", "1.056", "0.244", "4.09"],
    ["AI-Assisted MVO (Min Var)",   "29.14%", "16.75%", "1.352", "0.181", "5.52"],
    ["AI-Assisted MVO (Max Sharpe)","29.46%", "16.87%", "1.361", "0.183", "5.47"],
    ["AI-Assisted MVO Utility λ=2", "29.97%", "17.73%", "1.324", "0.207", "4.84"],
    ["AI-Assisted MVO Utility λ=5", "29.61%", "17.00%", "1.359", "0.186", "5.37"],
    ["AI-Assisted MVO Utility λ=10","29.40%", "16.82%", "1.361", "0.182", "5.50"]
]
add_styled_table(df_perf, ["Strategy", "Exp. Return", "Volatility", "Sharpe Ratio", "HHI Index", "Eff. Assets"])

# Section 6
add_header("6. Visualizations & Analytical Charts", 1)
add_image_if_exists("ai_vs_traditional_efficient_frontier.png", "Figure 1: Dual Efficient Frontiers: Traditional MVO vs AI-Assisted MVO with Capital Allocation Lines.")
add_image_if_exists("ai_vs_traditional_weights_comparison.png", "Figure 2: Asset Allocation Shift: Traditional MVO vs AI-Assisted MVO across 10 NSE Equities.")
add_image_if_exists("ai_utility_allocation_shift.png", "Figure 3: AI-Assisted MVO Allocations Across Risk-Aversion Parameter λ (2, 5, 10).")
add_image_if_exists("ai_dynamic_weights_timeline.png", "Figure 4: Dynamic Rebalancing Timeline: AI-Assisted MVO vs Traditional MVO across 96 Out-of-Sample Test Weeks (2025–2026).")
add_image_if_exists("ai_expected_risk_return_scatter.png", "Figure 5: Expected Risk vs Return Profile across All Portfolio Strategies.")

# Section 7
add_header("7. Conclusion & Handoff to Stage 6", 1)
add_para("Stage 5 confirms that integrating AI predictions into Mean-Variance Optimization resolves the corner-solution and estimation error defects of traditional MVO:")
add_para("• Expands expected return from 27.38% to 29.46% while compressing portfolio risk from 19.32% down to 16.87%.")
add_para("• Increases the portfolio Sharpe ratio from 1.080 to 1.361 (+26.0%).")
add_para("• Broadens effective diversification from 4.71 to 5.47 assets, eliminating zero-weight exclusions.")
add_para("• Pre-computes dynamic weekly allocations across 96 out-of-sample test weeks ready for Stage 6 backtesting.")

doc.save(DOCX_PATH)
print(f"Successfully generated: {DOCX_PATH}")
