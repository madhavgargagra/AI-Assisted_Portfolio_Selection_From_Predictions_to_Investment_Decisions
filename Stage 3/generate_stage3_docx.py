"""
Script to generate Stage_3_Report.docx with professional styling, formatted tables,
and embedded figures from Stage 3 outputs.
"""

import os
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
import pandas as pd

STAGE3_DIR = os.path.dirname(os.path.abspath(__file__))
PLOTS_DIR = os.path.join(STAGE3_DIR, "plots")
DOCX_PATH = os.path.join(STAGE3_DIR, "Stage_3_Report.docx")

doc = docx.Document()

# Page setup: 1-inch margins
for section in doc.sections:
    section.top_margin = Inches(1.0)
    section.bottom_margin = Inches(1.0)
    section.left_margin = Inches(1.0)
    section.right_margin = Inches(1.0)

# Colors
PRIMARY_COLOR = RGBColor(31, 78, 121)    # Deep Navy
SECONDARY_COLOR = RGBColor(89, 89, 89)   # Slate Gray
TEXT_COLOR = RGBColor(38, 38, 38)        # Charcoal

def add_header(title, level):
    h = doc.add_heading(title, level=level)
    run = h.runs[0]
    if level == 1:
        run.font.size = Pt(16)
        run.font.color.rgb = PRIMARY_COLOR
        run.font.bold = True
        h.paragraph_format.space_before = Pt(14)
        h.paragraph_format.space_after = Pt(6)
    elif level == 2:
        run.font.size = Pt(13)
        run.font.color.rgb = PRIMARY_COLOR
        run.font.bold = True
        h.paragraph_format.space_before = Pt(10)
        h.paragraph_format.space_after = Pt(4)
    elif level == 3:
        run.font.size = Pt(11)
        run.font.color.rgb = SECONDARY_COLOR
        run.font.bold = True
        h.paragraph_format.space_before = Pt(8)
        h.paragraph_format.space_after = Pt(2)
    return h

def add_para(text, bold_prefix=None, italic=False):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.line_spacing = 1.15
    if bold_prefix:
        r_bold = p.add_run(bold_prefix)
        r_bold.font.bold = True
        r_bold.font.size = Pt(10.5)
        r_bold.font.color.rgb = TEXT_COLOR
    r_text = p.add_run(text)
    r_text.font.size = Pt(10.5)
    r_text.font.color.rgb = TEXT_COLOR
    r_text.font.italic = italic
    return p

def add_styled_table(df_data, headers):
    table = doc.add_table(rows=len(df_data) + 1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    
    # Header Row
    hdr_cells = table.rows[0].cells
    for i, h in enumerate(headers):
        hdr_cells[i].text = str(h)
        for p in hdr_cells[i].paragraphs:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for run in p.runs:
                run.font.bold = True
                run.font.size = Pt(9.5)
                run.font.color.rgb = RGBColor(255, 255, 255)
        shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="1F4E79"/>')
        hdr_cells[i]._tc.get_or_add_tcPr().append(shd)
        
    # Data Rows
    for row_idx, row_vals in enumerate(df_data):
        row_cells = table.rows[row_idx + 1].cells
        bg_color = "F2F5F8" if row_idx % 2 == 1 else "FFFFFF"
        for col_idx, val in enumerate(row_vals):
            row_cells[col_idx].text = str(val)
            for p in row_cells[col_idx].paragraphs:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER if col_idx > 1 else WD_ALIGN_PARAGRAPH.LEFT
                for run in p.runs:
                    run.font.size = Pt(9.0)
                    run.font.color.rgb = TEXT_COLOR
            shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{bg_color}"/>')
            row_cells[col_idx]._tc.get_or_add_tcPr().append(shd)
            
    doc.add_paragraph().paragraph_format.space_after = Pt(6)

def add_image_if_exists(img_filename, caption, width=Inches(6.2)):
    img_path = os.path.join(PLOTS_DIR, img_filename)
    if os.path.exists(img_path):
        p_img = doc.add_paragraph()
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.paragraph_format.space_before = Pt(8)
        p_img.paragraph_format.space_after = Pt(4)
        run = p_img.add_run()
        run.add_picture(img_path, width=width)
        
        p_cap = doc.add_paragraph()
        p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_cap.paragraph_format.space_after = Pt(10)
        r_cap = p_cap.add_run(caption)
        r_cap.font.italic = True
        r_cap.font.size = Pt(9.0)
        r_cap.font.color.rgb = SECONDARY_COLOR

# --- Title Block ---
p_title = doc.add_paragraph()
p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
p_title.paragraph_format.space_before = Pt(18)
p_title.paragraph_format.space_after = Pt(4)
run_title = p_title.add_run("Stage 3 — Traditional Portfolio Selection Models")
run_title.font.size = Pt(22)
run_title.font.bold = True
run_title.font.color.rgb = PRIMARY_COLOR

p_sub = doc.add_paragraph()
p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
p_sub.paragraph_format.space_after = Pt(14)
run_sub = p_sub.add_run("AI-Assisted Portfolio Selection: From Predictions to Investment Decisions\nComputational Finance — Group Assessment")
run_sub.font.size = Pt(12)
run_sub.font.color.rgb = SECONDARY_COLOR

# Section 1
add_header("1. Executive Summary & Objective", 1)
add_para("The primary objective of Stage 3 is to establish classical, quantitative portfolio selection benchmarks using historical market statistics without relying on artificial intelligence or machine learning predictions. In quantitative asset management, any novel machine-learning model (such as the feedforward neural network engineered in Stage 4) must be rigorously benchmarked against established classical methods. If an AI model fails to outperform a simple 1/N equal-weight portfolio or a standard Traditional Mean-Variance Optimization (MVO) portfolio after accounting for risk, its practical economic value is negated.")
add_para("To establish these baselines, Stage 3 develops an institutional-grade quadratic programming framework that operates across the 10 diverse Indian equities engineered in Stage 2. The expected return vector (μ) and covariance matrix (Σ) are estimated strictly using weekly observations from the 2017–2022 Training Period. Traditional MVO strategies are implemented alongside naive benchmarks, strictly obeying three institutional constraints: total weights sum to 100%, no short selling (w_i >= 0), and a maximum individual stock ceiling of 30% (w_i <= 0.30).")

# Section 2
add_header("2. Theoretical Foundations of Traditional Portfolio Allocation", 1)
add_para("Markowitz Modern Portfolio Theory (1952): ", bold_prefix="2.1 ")
add_para("Harry Markowitz formulated that an investor evaluates individual securities not in isolation, but by their contribution to aggregate portfolio risk and return. While expected return is a linear combination of constituent means (μ_p = w^T μ), portfolio variance is strictly non-linear: σ_p^2 = w^T Σ w. Low pairwise correlations (ρ_ij < 1) enable significant risk reduction through covariance cancellation.")
add_para("Naive Diversification & The 1/N Benchmark: ", bold_prefix="2.2 ")
add_para("DeMiguel, Garlappi, and Uppal (2009) established that sophisticated optimizers frequently underperform naive equal weighting (1/N) out-of-sample because 1/N is immune to parameter estimation error. It requires estimating zero moments, establishing a formidable baseline.")
add_para("The 'Error Maximizer' Problem: ", bold_prefix="2.3 ")
add_para("Traditional Mean-Variance Optimization treats historical sample means as true future parameters. As shown by Michaud (1989), optimizers act as error maximizers: they concentrate allocations in assets with the largest positive estimation errors, causing extreme allocations and high turnover. This motivates the forward-looking neural network predictions in Stages 4 and 5.")

# Section 3
add_header("3. Traditional Portfolio Models & Investment Constraints", 1)
add_para("We implement the following traditional portfolio strategies across the 10 NSE assets:")
add_para("1. Equal-Weight Portfolio (1/N): w_i = 1/10 = 10% across all assets. Zero estimation error, perfect diversification (HHI = 0.10, N_eff = 10).")
add_para("2. Inverse Market-Capitalization Portfolio: Weights inversely proportional to market cap, capturing size premia while avoiding mega-cap index concentration.")
add_para("3. Traditional MVO (Minimum Variance Profile): Minimizes w^T Σ w subject to bounds. Focuses purely on risk minimization, avoiding noisy return estimates.")
add_para("4. Traditional MVO (Maximum Sharpe / Tangency Profile): Maximizes (w^T μ - Rf) / sqrt(w^T Σ w), using Rf = 6.5% p.a. (Indian 91-day T-Bill rate).")
add_para("5. Traditional MVO (Quadratic Utility Maximization): Maximizes w^T μ - (λ/2) w^T Σ w for risk-aversion parameters λ = 2.0, 5.0, and 10.0.")

add_para("Institutional Constraints Enforced:")
add_para("• Budget Constraint: Sum of weights equals 100% (sum w_i = 1.0).")
add_para("• Long-Only Constraint: No short selling permitted (w_i >= 0).")
add_para("• Single Asset Ceiling: Maximum allocation to any single stock is 30% (w_i <= 0.30).")

# Section 4
add_header("4. In-Sample Empirical Optimization Results (2017–2022)", 1)
add_para("Using 312 completed weekly bars from January 2017 to December 2022, the table below reports historical annual returns, annualized volatility, and individual asset Sharpe ratios:")

df_stats = [
    ["FEDERALBNK", "Banking & Financials", "0.39%", "20.32%", "37.93%", "0.36"],
    ["MPHASIS", "Information Technology", "0.57%", "29.60%", "31.62%", "0.73"],
    ["IPCALAB", "Pharmaceuticals", "0.46%", "24.01%", "31.23%", "0.56"],
    ["MARICO", "FMCG / Staples", "0.29%", "15.32%", "22.82%", "0.39"],
    ["ASHOKLEY", "Automobiles", "0.37%", "19.24%", "42.08%", "0.30"],
    ["CUMMINSIND", "Industrial Machinery", "0.31%", "16.36%", "33.05%", "0.30"],
    ["VOLTAS", "Consumer Durables", "0.38%", "19.71%", "30.55%", "0.43"],
    ["TATACOMM", "Telecommunications", "0.56%", "28.90%", "40.59%", "0.55"],
    ["PIIND", "Agrochemicals", "0.55%", "28.63%", "31.50%", "0.70"],
    ["INDHOTEL", "Hospitality & Tourism", "0.56%", "29.38%", "38.39%", "0.60"]
]
add_styled_table(df_stats, ["Symbol", "Macro Sector", "Weekly Mean", "Ann. Return", "Ann. Volatility", "Sharpe Ratio"])

add_para("Strategy Performance Comparison (2017–2022):")
df_strat = [
    ["Equal-Weight (1/N)", "23.15%", "19.88%", "0.837", "0.100", "10.00"],
    ["Inverse Market-Cap", "23.59%", "19.52%", "0.875", "0.113", "8.89"],
    ["Traditional MVO (Min Variance)", "22.19%", "16.75%", "0.937", "0.181", "5.52"],
    ["Traditional MVO (Max Sharpe Tangency)", "27.38%", "19.32%", "1.080", "0.212", "4.71"],
    ["Traditional MVO Utility (λ = 2.0)", "28.75%", "21.07%", "1.056", "0.244", "4.09"],
    ["Traditional MVO Utility (λ = 5.0)", "27.87%", "19.80%", "1.079", "0.223", "4.48"],
    ["Traditional MVO Utility (λ = 10.0)", "25.19%", "17.69%", "1.056", "0.192", "5.21"]
]
add_styled_table(df_strat, ["Portfolio Strategy", "Ann. Return", "Ann. Volatility", "Sharpe Ratio", "HHI Index", "Eff. Assets"])

add_para("Asset Allocation Weights Across Traditional MVO Portfolios:")
df_weights = [
    ["FEDERALBNK", "10.0%", "12.15%", "4.40%", "0.00%", "0.00%", "0.00%", "1.36%"],
    ["MPHASIS", "10.0%", "11.22%", "19.37%", "30.00%", "30.00%", "30.00%", "25.58%"],
    ["IPCALAB", "10.0%", "18.23%", "17.48%", "18.03%", "7.88%", "18.42%", "17.60%"],
    ["MARICO", "10.0%", "6.86%", "30.00%", "6.40%", "0.00%", "2.62%", "21.60%"],
    ["ASHOKLEY", "10.0%", "8.58%", "0.04%", "0.00%", "0.00%", "0.00%", "0.00%"],
    ["CUMMINSIND", "10.0%", "5.72%", "6.83%", "0.00%", "0.00%", "0.00%", "0.00%"],
    ["VOLTAS", "10.0%", "10.61%", "7.45%", "0.00%", "0.00%", "0.00%", "0.00%"],
    ["TATACOMM", "10.0%", "11.01%", "0.00%", "5.50%", "10.32%", "6.20%", "3.13%"],
    ["PIIND", "10.0%", "10.06%", "8.68%", "23.54%", "30.00%", "25.34%", "17.13%"],
    ["INDHOTEL", "10.0%", "5.56%", "5.75%", "16.52%", "21.79%", "17.42%", "13.59%"]
]
add_styled_table(df_weights, ["Symbol", "1/N", "Inv MCap", "MVO MinVar", "MVO MaxShrp", "MVO Util λ=2", "MVO Util λ=5", "MVO Util λ=10"])

# Section 5
add_header("5. Visualizations & Graphical Analysis", 1)
add_image_if_exists("efficient_frontier.png", "Figure 1: Constrained Markowitz MVO Efficient Frontier with 10,000 Monte Carlo Feasible Portfolios and Key Benchmarks.")
add_image_if_exists("portfolio_weights_comparison.png", "Figure 2: Optimal Asset Allocation Breakdown Across Traditional MVO Portfolio Strategies.")
add_image_if_exists("rolling_weights_evolution.png", "Figure 3: Dynamic 52-Week Rolling Weights Evolution: Traditional MVO Min Variance vs. Traditional MVO Maximum Sharpe.")
add_image_if_exists("risk_return_comparison.png", "Figure 4: Comparative Risk, Return, Sharpe Ratio, and Effective Number of Assets Across Traditional Models.")
add_image_if_exists("covariance_correlation_structure.png", "Figure 5: Pairwise Return Correlation Matrix and Annualized Return Covariance Structure.")

# Section 6
add_header("6. Dynamic 52-Week Rolling MVO Estimation & Rebalancing", 1)
add_para("To assess the practical implementation of traditional MVO over time, we simulated a dynamic 52-week rolling rebalancing schedule across 476 weeks (2017–2026). At each week t, expected returns and covariance are computed using strictly the trailing 52 weeks.")
add_para("Empirical Findings on Traditional MVO Weight Dynamics:")
add_para("1. MVO Min-Variance Profile Stability: Traditional MVO Min-Variance allocations evolve smoothly over time because the covariance matrix is relatively stable over 52-week windows.")
add_para("2. MVO Max-Sharpe Profile Instability (Turnover Explosion): The Traditional MVO Max Sharpe portfolio displays violent fluctuations. A stock that outperforms for a few months jumps from 0% to 30%, only to drop back to 0% after a single quarter of underperformance. This extreme turnover generates high trading frictions and highlights why neural network regularization in Stage 4 & 5 is essential.")

# Section 7
add_header("7. Conclusion & Handoff to Stage 4 & Stage 5", 1)
add_para("Stage 3 successfully establishes the quantitative benchmarks for our computational finance project:")
add_para("• Equal-Weight (1/N) Baseline: 23.15% Annualized Return, 19.88% Volatility, 0.837 Sharpe Ratio.")
add_para("• Traditional MVO Risk Benchmark (Min Variance): 16.75% Volatility (lowest risk portfolio achievable).")
add_para("• Traditional MVO Target (Max Sharpe Tangency): 27.38% Annualized Return, 19.32% Volatility, 1.080 Sharpe Ratio.")
add_para("In Stage 5, we will maintain this exact MVO optimization framework, covariance estimation method, and investment constraints, replacing only the expected return vector with forward predictions from the Stage 4 neural network to determine whether AI improves portfolio selection.")

doc.save(DOCX_PATH)
print(f"Successfully generated: {DOCX_PATH}")
