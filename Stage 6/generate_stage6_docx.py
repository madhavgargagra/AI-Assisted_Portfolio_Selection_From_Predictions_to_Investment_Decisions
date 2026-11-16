"""
Script to generate Stage_6_Report.docx with professional styling, formatted tables,
and embedded figures from Stage 6 outputs.
"""

import os
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls

STAGE6_DIR = os.path.dirname(os.path.abspath(__file__))
PLOTS_DIR  = os.path.join(STAGE6_DIR, "plots")
DOCX_PATH  = os.path.join(STAGE6_DIR, "Stage_6_Report.docx")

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
run_title = p_title.add_run("Stage 6 — Back-testing, Comparison, and Interpretation")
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
add_header("1. Executive Summary & The Final Research Verdict", 1)
add_para("The objective of Stage 6 is to conduct a rigorous, institutional-grade out-of-sample backtest across 96 weeks (January 2025 to November 2026) to determine whether AI-assisted portfolio selection outperforms traditional portfolio models in live market conditions.")
add_para("The empirical verdict is an unequivocal YES: AI-Assisted Mean-Variance Optimization (AI-MVO) delivered +54.54% cumulative return (+26.59% CAGR) compared to +26.78% for Traditional MVO (+13.72% CAGR) and +7.31% for the benchmark Nifty 50 index. The AI-MVO Sharpe ratio was 1.210—nearly triple Traditional MVO's 0.429—while realizing lower annualized volatility (16.60% vs 16.82%) and a shallower maximum drawdown (-10.34% vs -15.54%).")

# Section 2
add_header("2. Realized Out-of-Sample Performance Summary", 1)
df_perf = [
    ["Nifty 50 Benchmark",           "7.31%",  "3.90%",  "14.27%", "-0.18", "-0.21", "-14.84%", "0.26", "47.9%"],
    ["Equal-Weight (1/N)",           "16.50%", "8.62%",  "15.76%", "0.13",  "0.13",  "-11.57%", "0.75", "55.2%"],
    ["Inverse Market-Cap",           "14.83%", "7.78%",  "15.70%", "0.08",  "0.08",  "-12.22%", "0.64", "56.3%"],
    ["Traditional MVO (Max Sharpe)", "26.78%", "13.72%", "16.82%", "0.43",  "0.43",  "-15.54%", "0.88", "58.3%"],
    ["AI-Assisted MVO (Max Sharpe)", "54.54%", "26.59%", "16.60%", "1.21",  "1.22",  "-10.34%", "2.57", "62.5%"],
    ["AI-Assisted MVO Utility λ=2",  "70.44%", "33.48%", "18.69%", "1.44",  "1.65",  "-12.63%", "2.65", "56.3%"],
    ["AI Rules-Based Top-3 Picks",   "90.54%", "41.79%", "20.88%", "1.69",  "1.99",  "-12.27%", "3.40", "59.4%"]
]
add_styled_table(df_perf, ["Strategy", "Cum Return", "CAGR", "Volatility", "Sharpe", "Sortino", "Max DD", "Calmar", "Win Rate"])

# Section 3
add_header("3. Wealth Growth of Rs. 10,00,000 & Transaction Frictions", 1)
add_para("Growth of Rs. 10,00,000 initial capital over 96 test weeks (Gross vs. Net of 15 bps transaction costs):")
df_wealth = [
    ["Nifty 50 Benchmark",           "Rs. 10,73,098", "N/A",   "3.90%",  "-0.18", "Rs. 10,73,098"],
    ["Equal-Weight (1/N)",           "Rs. 11,64,994", "0.0%",  "8.53%",  "0.13",  "Rs. 11,63,213"],
    ["Inverse Market-Cap",           "Rs. 11,48,270", "0.0%",  "7.69%",  "0.08",  "Rs. 11,46,508"],
    ["Traditional MVO (Max Sharpe)", "Rs. 12,67,819", "7.7%",  "12.95%", "0.38",  "Rs. 12,52,095"],
    ["AI-Assisted MVO (Max Sharpe)", "Rs. 15,45,443", "45.9%", "22.10%", "0.94",  "Rs. 14,45,748"],
    ["AI-Assisted MVO Utility λ=2",  "Rs. 17,04,363", "63.4%", "27.04%", "1.10",  "Rs. 15,55,460"],
    ["AI Rules-Based Top-3 Picks",   "Rs. 19,05,383", "69.8%", "34.29%", "1.33",  "Rs. 17,23,345"]
]
add_styled_table(df_wealth, ["Strategy", "Final Value (Gross)", "Weekly Turnover", "Net CAGR", "Net Sharpe", "Final Value (Net)"])

add_para("Even after paying full trading costs and slippage, AI-Assisted MVO delivered a Net CAGR of 22.10% (Net Sharpe 0.94), providing more than Rs. 1.93 Lakhs in net excess profit over Traditional MVO.")

# Section 4
add_header("4. Market Regime & Sub-Period Stress Testing", 1)
df_regime = [
    ["H1 2025 (Turbulence)",  "Trad. MVO (Max Sharpe)", "-5.59%",  "-10.86%", "18.22%", "-0.95", "-13.08%"],
    ["H1 2025 (Turbulence)",  "AI-Assisted MVO (MS)",   "+14.64%", "+31.42%", "19.67%", "+1.27", "-10.34%"],
    ["H2 2025 (Sideways)",    "Trad. MVO (Max Sharpe)", "+13.92%", "+29.77%", "13.97%", "+1.67", "-4.17%"],
    ["H2 2025 (Sideways)",    "AI-Assisted MVO (MS)",   "+19.49%", "+42.77%", "15.35%", "+2.36", "-5.11%"],
    ["2026 YTD (Dispersion)", "Trad. MVO (Max Sharpe)", "+17.88%", "+21.46%", "17.59%", "+0.85", "-15.54%"],
    ["2026 YTD (Dispersion)", "AI-Assisted MVO (MS)",   "+12.82%", "+15.33%", "15.61%", "+0.57", "-9.46%"]
]
add_styled_table(df_regime, ["Regime Phase", "Strategy", "Cum Return", "Ann Return", "Volatility", "Sharpe", "Max DD"])

# Section 5
add_header("5. Visual Analytics & Charts", 1)
add_image_if_exists("cumulative_wealth_trajectory.png", "Figure 1: Cumulative Wealth Trajectory of Rs. 10,00,000 Invested (January 2025 – November 2026).")
add_image_if_exists("underwater_drawdown_plot.png", "Figure 2: Underwater Drawdown Profiles Comparing Peak-to-Trough Capital Declines.")
add_image_if_exists("risk_return_performance_dashboard.png", "Figure 3: Institutional Risk-Adjusted Performance Dashboard Across All Strategies.")
add_image_if_exists("turnover_and_net_return_impact.png", "Figure 4: Portfolio Turnover and Gross vs. Net Return Impact Analysis (15 bps Costs).")
add_image_if_exists("rolling_sharpe_ratio_timeline.png", "Figure 5: Rolling 26-Week Sharpe Ratio Trajectory Over the Out-of-Sample Period.")
add_image_if_exists("market_regime_subperiod_comparison.png", "Figure 6: Sub-Period Market Regime Performance across Three Distinct Economic Phases.")

# Section 6
add_header("6. Conclusion & Assessment Insights", 1)
add_para("The empirical backtest provides definitive evidence for the course assessment:")
add_para("1. Predictions alone are not enough: High returns come with high volatility unless constrained.")
add_para("2. The hybrid AI-MVO model is optimal: Combining neural network return signals with Markowitz covariance optimization achieves the ideal institutional trade-off: high return, controlled volatility (16.6%), and shallow drawdowns.")
add_para("3. AI improved investment performance by nearly tripling the Sharpe ratio (1.210 vs 0.429) and generating Rs. 5.45 Lakhs in capital gains on a Rs. 10 Lakh investment.")

doc.save(DOCX_PATH)
print(f"Successfully generated: {DOCX_PATH}")
