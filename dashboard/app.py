import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestClassifier

# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="steam-game-analytics",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# GitHub Dark Console CSS (High-Contrast Text + Works Even Without config.toml)
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Mona+Sans:ital,wght@0,200..900;1,200..900&family=Noto+Sans+Thai:wght@300;400;500;600&display=swap');

    :root {
        --gh-canvas: #0d1117;
        --gh-canvas-pure: #000000;
        --gh-canvas-inset: #010409;
        --gh-surface-1: #151a22;
        --gh-surface-2: #24292f;
        --gh-surface-3: #2e374a;
        --gh-ink: #ffffff;
        --gh-ink-default: #e6edf3;
        --gh-ink-secondary: #b1bac4;
        --gh-ink-muted: #8b949e;
        --gh-hairline: #30363d;
        --gh-link-blue: #8dd6ff;
        --gh-link-accent: #4493f8;
        --gh-accent-green: #5fed83;
        --gh-success-emphasis: #08872b;
        --gh-danger-red: #ff7b72;
        --gh-font-sans: 'Mona Sans', 'Noto Sans Thai', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        --gh-font-mono: ui-monospace, SFMono-Regular, 'SF Mono', Menlo, Consolas, monospace;
    }

    html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
        background-color: var(--gh-canvas) !important;
        color: var(--gh-ink-default) !important;
        font-family: var(--gh-font-sans) !important;
    }

    header[data-testid="stHeader"] {
        background-color: var(--gh-canvas-pure) !important;
        border-bottom: 1px solid var(--gh-surface-2);
    }

    .block-container {
        padding-top: 1.6rem !important;
        padding-bottom: 0 !important;
        max-width: 1380px;
    }

    /* Force crisp readable typography on ALL Streamlit labels, paragraphs & captions */
    label, label p,
    [data-testid="stWidgetLabel"],
    [data-testid="stWidgetLabel"] p,
    [data-testid="stWidgetLabel"] span,
    [data-testid="stCheckbox"] label p,
    [data-testid="stRadio"] label p,
    [data-testid="stMarkdownContainer"] p,
    .stMarkdown p {
        color: var(--gh-ink-default) !important;
        font-family: var(--gh-font-sans) !important;
    }
    [data-testid="stWidgetLabel"] p {
        font-size: 0.88rem !important;
        font-weight: 500 !important;
        color: #c9d1d9 !important;
    }
    [data-testid="stCaptionContainer"] p, .stCaption {
        color: var(--gh-ink-secondary) !important;
        font-size: 0.86rem !important;
    }

    /* Sidebar — canvas-inset (#010409) */
    section[data-testid="stSidebar"] {
        background-color: var(--gh-canvas-inset) !important;
        border-right: 1px solid var(--gh-surface-2) !important;
    }
    section[data-testid="stSidebar"] h3 {
        font-weight: 500 !important;
        font-size: 0.96rem !important;
        color: var(--gh-ink) !important;
    }

    /* Inputs, Number Inputs, Selectbox, Multiselect — Dark Surface */
    .stNumberInput input,
    .stTextInput input {
        background-color: var(--gh-canvas) !important;
        border: 1px solid var(--gh-hairline) !important;
        border-radius: 8px !important;
        color: var(--gh-ink) !important;
        font-size: 0.92rem !important;
    }
    .stNumberInput [data-baseweb="input"],
    .stTextInput [data-baseweb="input"] {
        background-color: var(--gh-canvas) !important;
        border-color: var(--gh-hairline) !important;
        border-radius: 8px !important;
    }
    .stNumberInput button {
        background-color: var(--gh-surface-2) !important;
        border-color: var(--gh-hairline) !important;
        color: var(--gh-ink) !important;
    }
    div[data-baseweb="select"] > div {
        background-color: var(--gh-canvas) !important;
        border: 1px solid var(--gh-hairline) !important;
        border-radius: 8px !important;
        color: var(--gh-ink) !important;
    }
    div[data-baseweb="select"] span,
    div[data-baseweb="select"] input,
    div[data-baseweb="select"] svg {
        color: var(--gh-ink-default) !important;
        fill: var(--gh-ink-secondary) !important;
    }
    /* Multiselect tags — GitHub blue instead of Streamlit red */
    span[data-baseweb="tag"] {
        background-color: #1c2d42 !important;
        border: 1px solid rgba(141, 214, 255, 0.35) !important;
        border-radius: 6px !important;
        color: var(--gh-link-blue) !important;
    }
    span[data-baseweb="tag"] span {
        color: var(--gh-link-blue) !important;
    }
    /* Dropdown menu list */
    ul[data-baseweb="menu"] {
        background-color: var(--gh-surface-1) !important;
        border: 1px solid var(--gh-hairline) !important;
    }
    ul[data-baseweb="menu"] li {
        color: var(--gh-ink-default) !important;
    }
    ul[data-baseweb="menu"] li:hover {
        background-color: var(--gh-surface-2) !important;
    }

    /* Slider & checkbox accents */
    div[data-baseweb="slider"] div[role="slider"] {
        background-color: var(--gh-link-blue) !important;
        border: 2px solid var(--gh-canvas-pure) !important;
    }
    div[data-baseweb="slider"] > div > div > div {
        background-color: var(--gh-link-accent) !important;
    }
    [data-testid="stSliderTickBarMin"],
    [data-testid="stSliderTickBarMax"],
    [data-testid="stThumbValue"] {
        color: var(--gh-ink-secondary) !important;
        font-family: var(--gh-font-mono) !important;
        font-size: 0.8rem !important;
    }

    /* Compact 1-line top bar (replaces large hero block) */
    .gh-slim-bar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.75rem;
        padding: 0.55rem 0 0.85rem 0;
        margin-bottom: 1rem;
        border-bottom: 1px solid var(--gh-surface-2);
    }
    .gh-repo-path {
        font-family: var(--gh-font-mono);
        font-size: 0.84rem;
        color: var(--gh-ink-secondary);
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
    }
    .gh-repo-path a {
        color: var(--gh-link-blue) !important;
        text-decoration: none;
    }
    .gh-repo-path a:hover {
        text-decoration: underline;
    }
    .gh-accent-dot {
        display: inline-block;
        width: 8px;
        height: 8px;
        border-radius: 9999px;
        background-color: var(--gh-accent-green);
    }
    .gh-slim-meta {
        display: inline-flex;
        align-items: center;
        gap: 0.85rem;
        font-family: var(--gh-font-mono);
        font-size: 0.78rem;
        color: var(--gh-ink-muted);
    }
    .gh-slim-meta a {
        color: var(--gh-link-blue) !important;
        text-decoration: none;
    }
    .gh-slim-meta a:hover {
        text-decoration: underline;
    }

    /* Pill Segmented Navigation (60px radius, high-contrast labels) */
    .stTabs [data-baseweb="tab-list"] {
        display: inline-flex;
        gap: 4px;
        background-color: var(--gh-surface-1) !important;
        border: 1px solid var(--gh-hairline) !important;
        padding: 4px !important;
        border-radius: 60px !important;
        margin-bottom: 1.15rem !important;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 60px !important;
        padding: 0.45rem 1.2rem !important;
        height: 38px !important;
        background-color: transparent !important;
        border: 1px solid transparent !important;
    }
    .stTabs [data-baseweb="tab"] p {
        color: #b1bac4 !important;
        font-size: 0.9rem !important;
        font-weight: 500 !important;
    }
    .stTabs [data-baseweb="tab"]:hover p {
        color: #ffffff !important;
    }
    .stTabs [aria-selected="true"] {
        background-color: var(--gh-surface-2) !important;
        border: 1px solid var(--gh-hairline) !important;
    }
    .stTabs [aria-selected="true"] p {
        color: #ffffff !important;
    }
    .stTabs [data-baseweb="tab-highlight"],
    .stTabs [data-baseweb="tab-border"] {
        display: none !important;
    }

    /* Section Headings — Mona Sans weight 460-480 */
    div[data-testid="stHeadingWithActionElements"] h2,
    div[data-testid="stHeadingWithActionElements"] h3 {
        font-family: var(--gh-font-sans) !important;
        font-weight: 480 !important;
        color: var(--gh-ink) !important;
        letter-spacing: -0.01em !important;
        font-size: 1.2rem !important;
    }

    /* Story Strip */
    .gh-story-panel {
        background-color: var(--gh-surface-1);
        border: 1px solid var(--gh-hairline);
        border-radius: 16px;
        padding: 0.95rem 1.3rem;
        margin-bottom: 1.15rem;
        font-size: 0.9rem;
        line-height: 1.65;
        color: var(--gh-ink-default);
    }
    .gh-code-tag {
        font-family: var(--gh-font-mono);
        font-size: 0.76rem;
        color: var(--gh-link-blue);
        background-color: var(--gh-canvas);
        border: 1px solid var(--gh-hairline);
        border-radius: 6px;
        padding: 0.1rem 0.45rem;
        margin-right: 0.25rem;
    }

    /* KPI Metric Cards — high contrast labels & values */
    div[data-testid="stMetric"] {
        background-color: var(--gh-surface-1) !important;
        border: 1px solid var(--gh-hairline) !important;
        border-radius: 16px !important;
        padding: 1.1rem 1.25rem !important;
        box-shadow: none !important;
    }
    div[data-testid="stMetricLabel"],
    div[data-testid="stMetricLabel"] p,
    div[data-testid="stMetricLabel"] label {
        color: #b1bac4 !important;
        font-size: 0.85rem !important;
        font-weight: 500 !important;
    }
    div[data-testid="stMetricValue"],
    div[data-testid="stMetricValue"] div {
        color: #ffffff !important;
        font-weight: 500 !important;
        font-variant-numeric: tabular-nums;
        letter-spacing: -0.02em;
    }
    div[data-testid="stMetricDelta"] div {
        font-family: var(--gh-font-mono) !important;
        font-size: 0.8rem !important;
    }

    /* Chart Panels */
    .gh-panel-label {
        font-family: var(--gh-font-mono);
        font-size: 0.75rem;
        color: #8b949e;
        letter-spacing: 0.04em;
        margin-bottom: 0.15rem;
    }
    div[data-testid="stPlotlyChart"] {
        background-color: var(--gh-surface-1);
        border: 1px solid var(--gh-hairline);
        border-radius: 16px;
        padding: 0.45rem 0.45rem 0.2rem 0.45rem;
        overflow: hidden;
    }

    /* Form Panel */
    div[data-testid="stForm"] {
        background-color: var(--gh-surface-1) !important;
        border: 1px solid var(--gh-hairline) !important;
        border-radius: 16px !important;
        padding: 1.25rem 1.35rem !important;
    }

    /* Primary CTA & Form Submit Buttons — GitHub Success Green (#08872b), 8px radius */
    button[kind="primary"],
    button[kind="primaryFormSubmit"],
    [data-testid="stFormSubmitButton"] button,
    [data-testid="stBaseButton-primaryFormSubmit"],
    [data-testid="baseButton-primaryFormSubmit"],
    .stDownloadButton button {
        background-color: var(--gh-success-emphasis) !important;
        color: #ffffff !important;
        border: 1px solid rgba(255, 255, 255, 0.18) !important;
        border-radius: 8px !important;
        font-family: var(--gh-font-sans) !important;
        font-weight: 500 !important;
        font-size: 0.94rem !important;
        padding: 0.55rem 1.15rem !important;
        box-shadow: none !important;
    }
    button[kind="primary"]:hover,
    button[kind="primaryFormSubmit"]:hover,
    [data-testid="stFormSubmitButton"] button:hover,
    .stDownloadButton button:hover {
        background-color: #0a9e33 !important;
    }
    [data-testid="stFormSubmitButton"] button p,
    .stDownloadButton button p {
        color: #ffffff !important;
        font-weight: 500 !important;
    }

    /* Copilot Single Atmospheric Glow — scoped ONLY to AI Predictor verdict */
    .gh-copilot-glow {
        background:
            radial-gradient(120% 90% at 50% 0%, rgba(147, 80, 255, 0.24) 0%, rgba(80, 73, 194, 0.14) 40%, rgba(14, 10, 162, 0.05) 72%, rgba(21, 26, 34, 1) 100%),
            var(--gh-surface-1);
        border: 1px solid rgba(120, 115, 203, 0.5);
        border-radius: 16px;
        padding: 1.15rem 1.3rem;
        margin-bottom: 0.9rem;
    }
    .gh-copilot-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 0.7rem;
        padding-bottom: 0.6rem;
        border-bottom: 1px solid rgba(120, 115, 203, 0.28);
    }
    .gh-copilot-title {
        font-family: var(--gh-font-sans);
        font-size: 0.84rem;
        font-weight: 500;
        color: #e6b7fe;
    }
    .gh-copilot-price {
        font-family: var(--gh-font-mono);
        font-size: 0.84rem;
        color: var(--gh-link-blue);
    }
    .gh-verdict-pass {
        border: 1px solid rgba(95, 237, 131, 0.45);
        background-color: rgba(8, 135, 43, 0.2);
        color: #ffffff;
        border-radius: 8px;
        padding: 0.75rem 1rem;
        font-size: 0.92rem;
    }
    .gh-verdict-warn {
        border: 1px solid rgba(255, 123, 114, 0.5);
        background-color: rgba(255, 123, 114, 0.15);
        color: #ffffff;
        border-radius: 8px;
        padding: 0.75rem 1rem;
        font-size: 0.92rem;
    }
    .gh-tips-box {
        background-color: var(--gh-surface-1);
        border: 1px solid var(--gh-hairline);
        border-radius: 16px;
        padding: 1rem 1.25rem;
        margin-top: 0.85rem;
        font-size: 0.88rem;
        color: var(--gh-ink-default);
        line-height: 1.6;
    }
    .gh-tips-box ul {
        margin: 0.45rem 0 0 1.1rem;
        padding: 0;
    }
    .gh-tips-box li {
        margin-bottom: 0.3rem;
        color: #c9d1d9;
    }
    .gh-tips-box strong {
        color: #ffffff;
        font-weight: 500;
    }

    /* Dark HTML Table for Model Benchmark (never turns white) */
    .gh-table-wrap {
        background-color: var(--gh-surface-1);
        border: 1px solid var(--gh-hairline);
        border-radius: 16px;
        overflow-x: auto;
        padding: 0.35rem 0.65rem;
    }
    table.gh-table {
        width: 100%;
        border-collapse: collapse;
        font-size: 0.84rem;
        color: var(--gh-ink-default);
        font-variant-numeric: tabular-nums;
    }
    table.gh-table th {
        text-align: left;
        padding: 0.7rem 0.65rem;
        border-bottom: 1px solid var(--gh-hairline);
        color: #b1bac4;
        font-weight: 500;
        white-space: nowrap;
    }
    table.gh-table td {
        padding: 0.68rem 0.65rem;
        border-bottom: 1px solid #21262d;
        color: #e6edf3;
        white-space: nowrap;
    }
    table.gh-table tr:last-child td {
        border-bottom: none;
    }
    table.gh-table tr.best-row td {
        background-color: rgba(8, 135, 43, 0.14);
        color: #ffffff;
        font-weight: 500;
    }
    table.gh-table td.num, table.gh-table th.num {
        text-align: right;
        font-family: var(--gh-font-mono);
    }
    table.gh-table td.highlight {
        color: var(--gh-accent-green);
        font-weight: 600;
    }

    /* Sidebar metadata panel */
    .gh-sidebar-meta {
        background-color: var(--gh-surface-1);
        border: 1px solid var(--gh-hairline);
        border-radius: 12px;
        padding: 0.9rem 1rem;
        font-size: 0.8rem;
        color: #b1bac4;
        line-height: 1.65;
        margin-top: 0.75rem;
    }
    .gh-sidebar-meta strong {
        color: #ffffff;
        font-weight: 500;
    }
    .gh-sidebar-meta code {
        font-family: var(--gh-font-mono);
        color: var(--gh-link-blue);
        background: var(--gh-canvas);
        padding: 0.08rem 0.35rem;
        border-radius: 4px;
        font-size: 0.76rem;
    }

    /* Footer Band (#000000 canvas-pure, 0px radius) */
    .gh-footer-band {
        background-color: var(--gh-canvas-pure);
        border-top: 1px solid var(--gh-surface-2);
        padding: 1.5rem 2rem;
        margin: 2.2rem -0.25rem 0 -0.25rem;
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 1rem;
        font-size: 0.8rem;
        color: #8b949e;
    }
    .gh-footer-band a {
        color: var(--gh-link-blue) !important;
        text-decoration: none;
        font-family: var(--gh-font-mono);
    }
    .gh-footer-band a:hover {
        text-decoration: underline;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Bilingual Dictionary (TH / EN)
# ---------------------------------------------------------------------------
I18N = {
    "th": {
        "sidebar_title": "ตัวกรองและการตั้งค่า",
        "lang_label": "ภาษา / Language",
        "fx_label": "อัตราแลกเปลี่ยน (บาท / 1 USD)",
        "fx_help": "แปลงราคาจาก USD ในชุดข้อมูล Steam เป็นเงินบาทไทย",
        "year_label": "ช่วงปีที่วางจำหน่าย",
        "price_label": "ช่วงราคาเกม (บาท)",
        "genre_label": "แนวเกม",
        "genre_ph": "ทุกแนวเกม",
        "os_label": "ระบบปฏิบัติการที่รองรับ",
        "os_opts": ["ทั้งหมด", "รองรับ Mac", "รองรับ Linux", "รองรับครบ 3 ระบบ (Win/Mac/Linux)"],
        "ptype_label": "รูปแบบราคา",
        "ptype_opts": ["ทั้งหมด", "เกมเสียเงิน", "เกมฟรี"],
        "status_title": "สถานะชุดข้อมูล",
        "showing": "แสดงผล",
        "games_unit": "เกม",
        "fx_short": "อัตราแลกเปลี่ยน",
        "model_short": "แบบจำลอง",
        "author_title": "ผู้จัดทำ",
        "author_line1": "นายวงศ์รพี ศิริวารินทร์",
        "author_line2": "วิศวกรรมคอมพิวเตอร์",
        "author_line3": "คณะวิศวกรรมศาสตร์ มทร.พระนคร",
        "tabs": ["ภาพรวมตลาด", "กลยุทธ์แนวเกมและฟีเจอร์", "ทำนายด้วย AI", "สำรวจข้อมูล"],
        "empty_warn": "ไม่พบข้อมูลเกมที่ตรงกับเงื่อนไขตัวกรอง กรุณาปรับตัวกรองด้านซ้าย",
        "kpi_games": "จำนวนเกมที่วิเคราะห์",
        "kpi_vp": "อัตรา Very Positive (>=80%)",
        "kpi_vp_delta": "เทียบตลาดรวม",
        "kpi_price": "ราคามัธยฐาน (บาท)",
        "kpi_playtime": "เวลาเล่นมัธยฐาน",
        "hrs": "ชม.",
        "story_data": "ข้อมูล",
        "story_info": "สารสนเทศ",
        "story_insight": "ข้อค้นพบ",
        "story_decision": "การตัดสินใจ",
        "lbl_trend": "แนวโน้มรายปี · ปริมาณเกมและความพึงพอใจ",
        "h_trend": "แนวโน้มการเปิดตัวเกมรายปี และอัตราความพึงพอใจ",
        "paid_name": "เกมเสียเงิน",
        "free_name": "เกมฟรี",
        "vp_name": "อัตรา Very Positive (%)",
        "x_year": "ปีที่วางจำหน่าย",
        "y_games": "จำนวนเกม",
        "peak_txt": "สูงสุดปี",
        "lbl_comp": "สัดส่วนตลาด · แยกตามช่วงราคา (บาท)",
        "h_comp": "สัดส่วนตลาดตามช่วงราคา (บาท)",
        "total_games_lbl": "เกมทั้งหมด",
        "lbl_tier": "เปรียบเทียบช่วงราคา · อัตรา Very Positive",
        "h_tier": "เปรียบเทียบอัตรา Very Positive แยกตามช่วงราคา (บาท)",
        "x_tier": "ช่วงราคาเกม (บาท)",
        "y_vp": "อัตรา Very Positive (%)",
        "avg_txt": "ค่าเฉลี่ย",
        "lbl_matrix": "ความสัมพันธ์ · โอกาสทางการตลาดของแต่ละแนวเกม",
        "h_matrix": "เมทริกซ์โอกาสแนวเกม: ปริมาณคู่แข่ง เทียบอัตราความพึงพอใจ",
        "x_comp": "จำนวนเกมในตลาด (คู่แข่ง)",
        "top_genre": "สูงสุด",
        "baht": "บาท",
        "lbl_lift": "ผลกระทบของฟีเจอร์ · ค่า Lift ต่ออัตรา Very Positive",
        "h_lift": "ผลกระทบของฟีเจอร์ Steam ต่ออัตรา Very Positive",
        "x_lift": "การเปลี่ยนแปลงอัตรา Very Positive (จุดร้อยละ)",
        "lbl_box": "การกระจายข้อมูล · อัตรารีวิวและค่าผิดปกติ (Outliers)",
        "h_box": "การกระจายอัตรารีวิวและค่าผิดปกติ แยกตามช่วงราคา",
        "y_pos": "อัตรารีวิวเชิงบวก (%)",
        "thresh_80": "เกณฑ์ 80%",
        "lbl_ai": "ระบบทำนายผล · ใช้ 39 ปัจจัยก่อนเปิดตัว (ปลอด Data Leakage)",
        "h_ai": "ระบบจำลองและทำนายโอกาสความสำเร็จของเกมใหม่",
        "ai_cap": "กรอกราคาขายเป็นเงินบาทไทยและเลือกฟีเจอร์ที่วางแผนจะพัฒนา ระบบจะประเมินโอกาสได้รีวิวระดับ Very Positive (>= 80%)",
        "f_price": "ราคาขายที่วางแผน (บาท)",
        "f_year": "ปีที่วางจำหน่าย",
        "f_month": "เดือนที่วางจำหน่าย",
        "f_genres": "แนวเกม",
        "f_langs": "จำนวนภาษาที่รองรับ",
        "f_audio": "จำนวนภาษาเสียงพากย์",
        "f_ach": "จำนวน Achievements",
        "f_dlc": "จำนวน DLC",
        "f_age": "อายุขั้นต่ำที่แนะนำ",
        "f_desc": "ความยาวคำอธิบายหน้าร้าน (คำ)",
        "f_plat_hdr": "ระบบปฏิบัติการและฟีเจอร์ Steam",
        "f_thai": "รองรับภาษาไทย",
        "btn_predict": "คำนวณโอกาสความสำเร็จ",
        "ai_out_hdr": "ผลการทำนายจากแบบจำลอง",
        "verdict_pass": "ผลการทำนาย: มีแนวโน้มได้ระดับ Very Positive",
        "verdict_warn": "ผลการทำนาย: มีความเสี่ยงได้คะแนนต่ำกว่า 80%",
        "prob_lbl": "ความน่าจะเป็น",
        "gauge_title": "ความน่าจะเป็น Very Positive (>=80%)",
        "tips_hdr": "ข้อเสนอแนะเพื่อเพิ่มโอกาสความสำเร็จ",
        "tips_all_good": "สเปกและช่วงราคาของเกมอยู่ในเกณฑ์ที่สมดุลและครอบคลุมฟีเจอร์สำคัญครบถ้วนแล้ว",
        "lbl_eval": "ผลการประเมินแบบจำลอง · ชุดทดสอบ 5,477 เกม (Stratified 80/20)",
        "h_eval": "ประสิทธิภาพของแบบจำลอง",
        "m_acc": "ความแม่นยำรวม",
        "m_prec": "ความแม่นยำบวก",
        "m_rec": "ความครอบคลุม",
        "m_f1": "คะแนน F1",
        "m_roc": "ROC-AUC",
        "m_pr": "PR-AUC",
        "lbl_bench": "ตารางเปรียบเทียบ 4 แบบจำลอง",
        "lbl_fi": "10 ปัจจัยที่มีอิทธิพลสูงสุด",
        "x_imp": "ค่าความสำคัญของปัจจัย",
        "lbl_exp": "ตารางค้นหาข้อมูล · ค้นหา กรอง และส่งออก CSV",
        "h_exp": "สำรวจและค้นหาข้อมูลเกมในชุดข้อมูล (ราคาบาทไทย)",
        "search_lbl": "ค้นหาชื่อเกม",
        "search_ph": "พิมพ์ชื่อเกม เช่น Hollow Knight, Stardew, Hades, Elden Ring",
        "sort_lbl": "เรียงลำดับตาม",
        "btn_dl": "ดาวน์โหลดข้อมูลที่กรองแล้ว (.csv)",
        "footer_l1": "มินิโครงงานที่ 1: การนำเสนอและวิเคราะห์ข้อมูล · รายวิชา 2569-2 คคพ.68-1 Selected Topics in Computer Software",
        "footer_l2": "จัดทำโดย นายวงศ์รพี ศิริวารินทร์ (056860405034-0) · สาขาวิชาวิศวกรรมคอมพิวเตอร์ คณะวิศวกรรมศาสตร์ มทร.พระนคร",
    },
    "en": {
        "sidebar_title": "Filters & Settings",
        "lang_label": "ภาษา / Language",
        "fx_label": "Exchange Rate (THB / 1 USD)",
        "fx_help": "Convert Steam USD prices into Thai Baht (THB)",
        "year_label": "Release Year Range",
        "price_label": "Price Range (THB)",
        "genre_label": "Genres",
        "genre_ph": "All genres",
        "os_label": "Supported Operating Systems",
        "os_opts": ["All", "macOS Supported", "Linux Supported", "Cross-Platform (Win/Mac/Linux)"],
        "ptype_label": "Pricing Model",
        "ptype_opts": ["All", "Paid Games", "Free-to-Play"],
        "status_title": "Dataset Status",
        "showing": "Showing",
        "games_unit": "games",
        "fx_short": "FX Rate",
        "model_short": "Model",
        "author_title": "Author",
        "author_line1": "Wongrapee Siliwarin",
        "author_line2": "Computer Engineering",
        "author_line3": "Faculty of Engineering, RMUTP",
        "tabs": ["Market Overview", "Genre & Feature Strategy", "AI Predictor", "Data Explorer"],
        "empty_warn": "No games match the current filters. Please adjust the sidebar controls.",
        "kpi_games": "Filtered Games",
        "kpi_vp": "Very Positive Rate (>=80%)",
        "kpi_vp_delta": "vs overall market",
        "kpi_price": "Median Price (THB)",
        "kpi_playtime": "Median Playtime",
        "hrs": "hrs",
        "story_data": "DATA",
        "story_info": "INFORMATION",
        "story_insight": "INSIGHT",
        "story_decision": "DECISION",
        "lbl_trend": "TREND · RELEASE VOLUME & SATISFACTION",
        "h_trend": "Annual Release Volume & Very Positive Trend",
        "paid_name": "Paid Games",
        "free_name": "Free-to-Play",
        "vp_name": "Very Positive Rate (%)",
        "x_year": "Release Year",
        "y_games": "Number of Games",
        "peak_txt": "Peak",
        "lbl_comp": "COMPOSITION · MARKET SHARE (THB)",
        "h_comp": "Market Share by Price Tier (THB)",
        "total_games_lbl": "Total Games",
        "lbl_tier": "COMPARISON · VERY POSITIVE RATE BY PRICE TIER",
        "h_tier": "Very Positive Rate Across Price Tiers (THB)",
        "x_tier": "Price Tier (THB)",
        "y_vp": "Very Positive Rate (%)",
        "avg_txt": "Avg",
        "lbl_matrix": "RELATIONSHIP · GENRE OPPORTUNITY MATRIX",
        "h_matrix": "Genre Opportunity Matrix: Competition vs Satisfaction",
        "x_comp": "Number of Games (Competition)",
        "top_genre": "Top",
        "baht": "THB",
        "lbl_lift": "FEATURE IMPACT · PERCENTAGE POINT LIFT",
        "h_lift": "Impact of Steam Features on Very Positive Rate",
        "x_lift": "Lift in Very Positive Rate (pp)",
        "lbl_box": "DISTRIBUTION · POSITIVE RATE & OUTLIERS",
        "h_box": "Positive Review Rate Distribution & Outliers by Price Tier",
        "y_pos": "Positive Review Rate (%)",
        "thresh_80": "80% Threshold",
        "lbl_ai": "CLASSIFICATION INFERENCE · 39 PRE-LAUNCH FEATURES (NO LEAKAGE)",
        "h_ai": "New Game Success Predictor",
        "ai_cap": "Configure planned THB pricing and pre-launch game features to estimate the probability of achieving Very Positive (>= 80%).",
        "f_price": "Planned Price (THB)",
        "f_year": "Release Year",
        "f_month": "Release Month",
        "f_genres": "Genres",
        "f_langs": "Supported Languages",
        "f_audio": "Full Audio Languages",
        "f_ach": "Achievements Count",
        "f_dlc": "Planned DLC Count",
        "f_age": "Required Age",
        "f_desc": "Store Description Length (words)",
        "f_plat_hdr": "PLATFORMS & STEAM FEATURES",
        "f_thai": "Thai Language Support",
        "btn_predict": "Run AI Prediction",
        "ai_out_hdr": "AI PREDICTION OUTPUT",
        "verdict_pass": "Prediction: Likely Very Positive (>= 80%)",
        "verdict_warn": "Prediction: Risk of scoring below 80%",
        "prob_lbl": "Probability",
        "gauge_title": "Very Positive Probability (>=80%)",
        "tips_hdr": "DECISION SUPPORT RECOMMENDATIONS",
        "tips_all_good": "Your planned pricing and Steam QoL feature set are well-balanced for high player satisfaction.",
        "lbl_eval": "EVALUATION METRICS · STRATIFIED 80/20 TEST SET (5,477 GAMES)",
        "h_eval": "Model Performance Evaluation",
        "m_acc": "Accuracy",
        "m_prec": "Precision",
        "m_rec": "Recall",
        "m_f1": "F1-Score",
        "m_roc": "ROC-AUC",
        "m_pr": "PR-AUC",
        "lbl_bench": "BENCHMARK · 4 CLASSIFICATION MODELS",
        "lbl_fi": "EXPLAINABILITY · TOP 10 FEATURES",
        "x_imp": "Importance Score",
        "lbl_exp": "WORKFLOW TABLE · INTERACTIVE QUERY & EXPORT",
        "h_exp": "Steam Games Dataset Explorer (THB)",
        "search_lbl": "Search Game Title",
        "search_ph": "Type title e.g. Hollow Knight, Stardew, Hades, Elden Ring",
        "sort_lbl": "Sort By",
        "btn_dl": "Download Filtered Data (.csv)",
        "footer_l1": "Mini Project 1: Data Visualization and Analytics · 2569-2 Selected Topics in Computer Software",
        "footer_l2": "By Wongrapee Siliwarin (056860405034-0) · Computer Engineering, Faculty of Engineering, RMUTP",
    },
}

FEATURE_LABELS_TH = {
    "genre_massively_multiplayer": "แนวเกม MMO",
    "has_steam_cloud": "รองรับ Steam Cloud",
    "is_multiplayer": "โหมด Multiplayer",
    "num_platforms": "จำนวนแพลตฟอร์ม OS",
    "release_year": "ปีที่วางจำหน่าย",
    "genre_simulation": "แนวเกม Simulation",
    "has_full_audio": "มีเสียงพากย์ (Full Audio)",
    "genre_strategy": "แนวเกม Strategy",
    "genre_casual": "แนวเกม Casual",
    "has_controller": "รองรับจอย (Controller)",
    "mac": "รองรับ macOS",
    "genre_early_access": "สถานะ Early Access",
    "has_dlc": "มีเนื้อหาเสริม (DLC)",
    "genre_action": "แนวเกม Action",
    "genre_rpg": "แนวเกม RPG",
    "has_workshop": "รองรับ Steam Workshop",
    "has_achievements": "มี Achievements",
    "price": "ราคาขาย",
}

TOP_GENRES = [
    "Indie",
    "Action",
    "Adventure",
    "Casual",
    "RPG",
    "Simulation",
    "Strategy",
    "Free to Play",
    "Early Access",
    "Sports",
    "Racing",
    "Massively Multiplayer",
]

RAW_TIER_ORDER = ["Free", "$0.01-$4.99", "$5-$14.99", "$15-$29.99", "$30+"]

DEFAULT_FEATURE_COLS = [
    "price",
    "is_free",
    "release_year",
    "release_month",
    "required_age",
    "dlc_count",
    "has_dlc",
    "achievements",
    "has_achievements",
    "windows",
    "mac",
    "linux",
    "num_platforms",
    "num_languages",
    "num_audio_languages",
    "has_full_audio",
    "has_thai_support",
    "has_website",
    "desc_word_count",
    "is_singleplayer",
    "is_multiplayer",
    "is_coop",
    "has_controller",
    "has_workshop",
    "has_steam_cloud",
    "has_trading_cards",
    "num_genres",
] + ["genre_" + g.lower().replace(" ", "_") for g in TOP_GENRES]

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_CANDIDATES = [
    BASE_DIR / "data" / "steam_games_cleaned.csv",
    Path("data/steam_games_cleaned.csv"),
    Path("steam_games_cleaned.csv"),
]
MODEL_CANDIDATES = [
    BASE_DIR / "models" / "best_steam_model.joblib",
    Path("models/best_steam_model.joblib"),
    Path("best_steam_model.joblib"),
]
META_CANDIDATES = [
    BASE_DIR / "models" / "model_metadata.json",
    Path("models/model_metadata.json"),
    Path("model_metadata.json"),
]

GH_PLOT_LAYOUT = dict(
    font=dict(family="Mona Sans, Noto Sans Thai, sans-serif", color="#e6edf3", size=12),
    paper_bgcolor="#151a22",
    plot_bgcolor="#151a22",
    hoverlabel=dict(
        bgcolor="#010409",
        bordercolor="#484f58",
        font=dict(family="ui-monospace, Noto Sans Thai, monospace", color="#ffffff", size=12),
    ),
)

GH_AXIS_STYLE = dict(
    gridcolor="#24292f",
    zerolinecolor="#484f58",
    tickfont=dict(color="#b1bac4", size=11),
    title_font=dict(color="#c9d1d9", size=12),
)


def find_existing_path(candidates):
    for p in candidates:
        if p.exists():
            return p
    return None


@st.cache_data(show_spinner=False)
def load_cleaned_data(file_source):
    return pd.read_csv(file_source)


@st.cache_resource(show_spinner=False)
def load_model_and_meta(model_path, meta_path):
    model = joblib.load(model_path) if model_path is not None else None
    meta = None
    if meta_path is not None:
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
    return model, meta


@st.cache_resource(show_spinner=True)
def train_fallback_model(df: pd.DataFrame):
    avail_cols = [c for c in DEFAULT_FEATURE_COLS if c in df.columns]
    X = df[avail_cols].fillna(0)
    y = df["is_very_positive"].astype(int)
    clf = RandomForestClassifier(
        n_estimators=150,
        max_depth=12,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(X, y)
    return clf, avail_cols


def build_thb_tier_map(fx: float, lang: str):
    b1 = int(round(4.99 * fx))
    b2_lo = int(round(5.0 * fx))
    b2_hi = int(round(14.99 * fx))
    b3_lo = int(round(15.0 * fx))
    b3_hi = int(round(29.99 * fx))
    b4 = int(round(30.0 * fx))
    if lang == "th":
        mapping = {
            "Free": "ฟรี (฿0)",
            "$0.01-$4.99": f"฿1–฿{b1:,}",
            "$5-$14.99": f"฿{b2_lo:,}–฿{b2_hi:,}",
            "$15-$29.99": f"฿{b3_lo:,}–฿{b3_hi:,}",
            "$30+": f"มากกว่า ฿{b4:,}",
        }
    else:
        mapping = {
            "Free": "Free (฿0)",
            "$0.01-$4.99": f"฿1–฿{b1:,}",
            "$5-$14.99": f"฿{b2_lo:,}–฿{b2_hi:,}",
            "$15-$29.99": f"฿{b3_lo:,}–฿{b3_hi:,}",
            "$30+": f"> ฿{b4:,}",
        }
    order = [mapping[k] for k in RAW_TIER_ORDER]
    return mapping, order


# ---------------------------------------------------------------------------
# Language Toggle (Top of Sidebar) & Data Loading
# ---------------------------------------------------------------------------
lang_choice = st.sidebar.radio(
    "ภาษา / Language",
    options=["ไทย", "English"],
    index=0,
    horizontal=True,
)
LANG = "th" if lang_choice == "ไทย" else "en"
T = I18N[LANG]

st.sidebar.markdown(f"### {T['sidebar_title']}")

data_path = find_existing_path(DATA_CANDIDATES)
model_path = find_existing_path(MODEL_CANDIDATES)
meta_path = find_existing_path(META_CANDIDATES)

if data_path is None:
    st.warning("Missing data/steam_games_cleaned.csv — please upload it below.")
    uploaded_csv = st.file_uploader("Upload steam_games_cleaned.csv", type=["csv"])
    if uploaded_csv is None:
        st.stop()
    df = load_cleaned_data(uploaded_csv)
else:
    df = load_cleaned_data(data_path)

model, metadata = load_model_and_meta(model_path, meta_path)
if model is not None and metadata is not None:
    feature_cols = metadata.get("feature_cols", DEFAULT_FEATURE_COLS)
    model_name = metadata.get("best_model_name", "XGBoost")
elif model is not None:
    feature_cols = [c for c in DEFAULT_FEATURE_COLS if c in df.columns]
    model_name = type(model).__name__
else:
    model, feature_cols = train_fallback_model(df)
    model_name = "Random Forest"

# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
fx_rate = st.sidebar.number_input(
    T["fx_label"],
    min_value=25.0,
    max_value=45.0,
    value=34.0,
    step=0.5,
    help=T["fx_help"],
)

df = df.copy()
df["price_thb"] = (df["price"] * fx_rate).round(0)
tier_map_thb, TIER_ORDER_THB = build_thb_tier_map(fx_rate, LANG)
df["price_tier_thb"] = df["price_tier"].map(tier_map_thb).fillna("-")

st.sidebar.markdown("---")

min_yr, max_yr = int(df["release_year"].min()), int(df["release_year"].max())
year_range = st.sidebar.slider(
    T["year_label"],
    min_value=min_yr,
    max_value=max_yr,
    value=(min_yr, max_yr),
)

max_price_thb = int(np.ceil(df["price_thb"].max() / 100.0) * 100)
price_range_thb = st.sidebar.slider(
    T["price_label"],
    min_value=0,
    max_value=max_price_thb,
    value=(0, max_price_thb),
    step=50,
    format="฿%d",
)

selected_genres = st.sidebar.multiselect(
    T["genre_label"],
    options=TOP_GENRES,
    default=[],
    placeholder=T["genre_ph"],
)

os_idx = st.sidebar.radio(
    T["os_label"],
    options=list(range(4)),
    format_func=lambda i: T["os_opts"][i],
    index=0,
)

ptype_idx = st.sidebar.radio(
    T["ptype_label"],
    options=list(range(3)),
    format_func=lambda i: T["ptype_opts"][i],
    index=0,
)

# Apply Filters
filtered = df[
    (df["release_year"] >= year_range[0])
    & (df["release_year"] <= year_range[1])
    & (df["price_thb"] >= price_range_thb[0])
    & (df["price_thb"] <= price_range_thb[1])
].copy()

if selected_genres:
    genre_mask = np.zeros(len(filtered), dtype=bool)
    for g in selected_genres:
        col = "genre_" + g.lower().replace(" ", "_")
        if col in filtered.columns:
            genre_mask |= filtered[col] == 1
    filtered = filtered[genre_mask]

if os_idx == 1 and "mac" in filtered.columns:
    filtered = filtered[filtered["mac"] == 1]
elif os_idx == 2 and "linux" in filtered.columns:
    filtered = filtered[filtered["linux"] == 1]
elif os_idx == 3 and "num_platforms" in filtered.columns:
    filtered = filtered[filtered["num_platforms"] == 3]

if ptype_idx == 1:
    filtered = filtered[filtered["is_free"] == 0]
elif ptype_idx == 2:
    filtered = filtered[filtered["is_free"] == 1]

st.sidebar.markdown(
    f"""
    <div class="gh-sidebar-meta">
        <div><span class="gh-accent-dot"></span>&nbsp; <strong>{T['status_title']}</strong></div>
        {T['showing']} <code>{len(filtered):,}</code> / <code>{len(df):,}</code> {T['games_unit']}<br>
        {T['fx_short']}: <code>1 USD = ฿{fx_rate:.2f}</code><br>
        {T['model_short']}: <code>{model_name}</code>
        <hr style="border-color:#24292f; margin:0.6rem 0;">
        <strong>{T['author_title']}</strong><br>
        {T['author_line1']}<br>
        <code>056860405034-0</code> · {T['author_line2']}<br>
        {T['author_line3']}
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Compact 1-Line Top Bar (No large hero banner box)
# ---------------------------------------------------------------------------
roc_str = (
    f"ROC-AUC {metadata['metrics']['roc_auc']:.3f}"
    if metadata and "metrics" in metadata and "roc_auc" in metadata["metrics"]
    else ""
)
st.markdown(
    f"""
    <div class="gh-slim-bar">
        <div class="gh-repo-path">
            <span class="gh-accent-dot"></span>
            <span>wongrapee-s-hash</span> /
            <a href="https://github.com/wongrapee-s-hash/steam-game-analytics" target="_blank">steam-game-analytics</a>
            <span>· {model_name} {roc_str}</span>
        </div>
        <div class="gh-slim-meta">
            <span>{len(filtered):,} {T['games_unit']} · ฿{fx_rate:.0f}/USD</span>
            <a href="https://huggingface.co/datasets/FronkonGames/steam-games-dataset" target="_blank">Dataset</a>
            <a href="https://github.com/wongrapee-s-hash/steam-game-analytics" target="_blank">GitHub</a>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if len(filtered) == 0:
    st.warning(T["empty_warn"])
    st.stop()

# ---------------------------------------------------------------------------
# Segmented Pill Navigation
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs(T["tabs"])

# ========================== TAB 1: MARKET OVERVIEW ==========================
with tab1:
    vp_pct = filtered["is_very_positive"].mean() * 100
    overall_vp_pct = df["is_very_positive"].mean() * 100
    median_price_thb = filtered["price_thb"].median()
    median_price_usd = filtered["price"].median()
    median_play_hrs = filtered["median_playtime_forever"].median() / 60.0

    top_tier_series = (
        filtered.groupby("price_tier_thb")["is_very_positive"].mean().mul(100).sort_values(ascending=False)
    )
    best_tier_label = top_tier_series.index[0] if len(top_tier_series) > 0 else "-"
    best_tier_val = top_tier_series.iloc[0] if len(top_tier_series) > 0 else 0.0

    if LANG == "th":
        story_html = (
            f'<span class="gh-code-tag">{T["story_data"]}</span> วิเคราะห์ข้อมูล <strong>{len(filtered):,} เกม</strong> &nbsp;&rarr;&nbsp; '
            f'<span class="gh-code-tag">{T["story_info"]}</span> อัตรา Very Positive เฉลี่ย <strong>{vp_pct:.1f}%</strong> · ราคามัธยฐาน <strong>฿{median_price_thb:,.0f}</strong> &nbsp;&rarr;&nbsp; '
            f'<span class="gh-code-tag">{T["story_insight"]}</span> ช่วงราคา <strong>{best_tier_label}</strong> ทำคะแนนดีที่สุดที่ <strong>{best_tier_val:.1f}%</strong> &nbsp;&rarr;&nbsp; '
            f'<span class="gh-code-tag">{T["story_decision"]}</span> จำลองราคาและฟีเจอร์เกมก่อนเปิดตัวได้ในแท็บ <strong>{T["tabs"][2]}</strong>'
        )
    else:
        story_html = (
            f'<span class="gh-code-tag">{T["story_data"]}</span> <strong>{len(filtered):,} games</strong> analyzed &nbsp;&rarr;&nbsp; '
            f'<span class="gh-code-tag">{T["story_info"]}</span> Avg Very Positive <strong>{vp_pct:.1f}%</strong> · Median <strong>฿{median_price_thb:,.0f}</strong> &nbsp;&rarr;&nbsp; '
            f'<span class="gh-code-tag">{T["story_insight"]}</span> Price tier <strong>{best_tier_label}</strong> leads at <strong>{best_tier_val:.1f}%</strong> &nbsp;&rarr;&nbsp; '
            f'<span class="gh-code-tag">{T["story_decision"]}</span> Test new game specs in <strong>{T["tabs"][2]}</strong>'
        )

    st.markdown(f'<div class="gh-story-panel">{story_html}</div>', unsafe_allow_html=True)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(T["kpi_games"], f"{len(filtered):,}")
    k2.metric(
        T["kpi_vp"],
        f"{vp_pct:.1f}%",
        delta=f"{vp_pct - overall_vp_pct:+.1f} pp {T['kpi_vp_delta']}",
    )
    k3.metric(
        T["kpi_price"],
        f"฿{median_price_thb:,.0f}",
        delta=f"≈ ${median_price_usd:.2f} USD",
        delta_color="off",
    )
    k4.metric(T["kpi_playtime"], f"{median_play_hrs:.1f} {T['hrs']}")

    st.markdown("<div style='height:0.9rem'></div>", unsafe_allow_html=True)
    c1, c2 = st.columns([1.35, 1])

    with c1:
        st.markdown(f'<div class="gh-panel-label">{T["lbl_trend"]}</div>', unsafe_allow_html=True)
        st.subheader(T["h_trend"])
        yearly = (
            filtered.groupby("release_year")
            .agg(
                total_games=("app_id", "count"),
                free_games=("is_free", "sum"),
                vp_rate=("is_very_positive", lambda x: x.mean() * 100),
            )
            .reset_index()
        )
        yearly["paid_games"] = yearly["total_games"] - yearly["free_games"]
        peak_yr = yearly.loc[yearly["total_games"].idxmax()]

        fig_trend = go.Figure()
        fig_trend.add_bar(
            x=yearly["release_year"],
            y=yearly["paid_games"],
            name=T["paid_name"],
            marker_color="#4493f8",
            hovertemplate=f"<b>%{{x}}</b><br>{T['paid_name']}: %{{y:,}}<extra></extra>",
        )
        fig_trend.add_bar(
            x=yearly["release_year"],
            y=yearly["free_games"],
            name=T["free_name"],
            marker_color="#2e374a",
            marker_line=dict(color="#484f58", width=1),
            hovertemplate=f"<b>%{{x}}</b><br>{T['free_name']}: %{{y:,}}<extra></extra>",
        )
        fig_trend.add_trace(
            go.Scatter(
                x=yearly["release_year"],
                y=yearly["vp_rate"],
                name=T["vp_name"],
                yaxis="y2",
                mode="lines+markers",
                line=dict(color="#5fed83", width=2.5),
                marker=dict(size=7, color="#5fed83", line=dict(width=1.5, color="#0d1117")),
                hovertemplate="<b>%{x}</b><br>Very Positive: %{y:.1f}%<extra></extra>",
            )
        )
        fig_trend.add_annotation(
            x=peak_yr["release_year"],
            y=peak_yr["total_games"],
            text=f"{T['peak_txt']} {int(peak_yr['release_year'])} ({int(peak_yr['total_games']):,})",
            showarrow=True,
            arrowhead=2,
            arrowcolor="#8dd6ff",
            ax=-45,
            ay=-32,
            bgcolor="#010409",
            bordercolor="#8dd6ff",
            borderwidth=1,
            font=dict(color="#8dd6ff", size=11, family="Mona Sans, Noto Sans Thai, sans-serif"),
        )
        fig_trend.update_layout(
            **GH_PLOT_LAYOUT,
            barmode="stack",
            xaxis=dict(**GH_AXIS_STYLE, dtick=1, title=T["x_year"], showgrid=False),
            yaxis=dict(**GH_AXIS_STYLE, title=T["y_games"]),
            yaxis2=dict(
                title=T["vp_name"],
                overlaying="y",
                side="right",
                range=[0, 100],
                dtick=20,
                showgrid=False,
                tickfont=dict(color="#5fed83", size=11),
                title_font=dict(color="#5fed83", size=11),
            ),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(color="#c9d1d9", size=11)),
            height=420,
            margin=dict(l=20, r=20, t=42, b=25),
        )
        st.plotly_chart(fig_trend, use_container_width=True)

    with c2:
        st.markdown(f'<div class="gh-panel-label">{T["lbl_comp"]}</div>', unsafe_allow_html=True)
        st.subheader(T["h_comp"])
        comp_df = (
            filtered["price_tier_thb"].value_counts().reindex(TIER_ORDER_THB).dropna().reset_index()
        )
        comp_df.columns = ["Tier", "Count"]
        fig_donut = px.pie(
            comp_df,
            names="Tier",
            values="Count",
            hole=0.60,
            color_discrete_sequence=["#3b465e", "#4493f8", "#8dd6ff", "#5fed83", "#7873cb"],
        )
        fig_donut.update_traces(
            textposition="outside",
            textinfo="percent",
            marker=dict(line=dict(color="#151a22", width=2)),
            textfont=dict(color="#e6edf3", size=11, family="ui-monospace, monospace"),
            hovertemplate=f"<b>%{{label}}</b><br>{T['y_games']}: %{{value:,}}<br>%{{percent}}<extra></extra>",
        )
        fig_donut.add_annotation(
            text=f"<b>{len(filtered):,}</b><br><span style='font-size:11px;color:#b1bac4'>{T['total_games_lbl']}</span>",
            x=0.5,
            y=0.5,
            font=dict(size=18, color="#ffffff", family="Mona Sans, Noto Sans Thai, sans-serif"),
            showarrow=False,
        )
        fig_donut.update_layout(
            **GH_PLOT_LAYOUT,
            legend=dict(orientation="h", yanchor="top", y=-0.04, xanchor="center", x=0.5, font=dict(color="#c9d1d9", size=11)),
            height=420,
            margin=dict(l=15, r=15, t=22, b=60),
        )
        st.plotly_chart(fig_donut, use_container_width=True)

    st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
    st.markdown(f'<div class="gh-panel-label">{T["lbl_tier"]}</div>', unsafe_allow_html=True)
    st.subheader(T["h_tier"])
    tier_df = (
        filtered.groupby("price_tier_thb")
        .agg(
            game_count=("app_id", "count"),
            vp_rate=("is_very_positive", lambda x: x.mean() * 100),
        )
        .reindex(TIER_ORDER_THB)
        .dropna()
        .reset_index()
    )
    max_vp_tier = tier_df["vp_rate"].max() if len(tier_df) > 0 else 0
    bar_colors = ["#5fed83" if v == max_vp_tier else "#4493f8" for v in tier_df["vp_rate"]]

    fig_tier = go.Figure(
        go.Bar(
            x=tier_df["price_tier_thb"],
            y=tier_df["vp_rate"],
            marker_color=bar_colors,
            text=tier_df["vp_rate"].map(lambda v: f"{v:.1f}%"),
            textposition="outside",
            textfont=dict(color="#ffffff", family="ui-monospace, monospace", size=11),
            customdata=tier_df["game_count"],
            hovertemplate=f"<b>%{{x}}</b><br>Very Positive: %{{y:.1f}}%<br>{T['y_games']}: %{{customdata:,}}<extra></extra>",
        )
    )
    fig_tier.add_hline(
        y=vp_pct,
        line_dash="dash",
        line_color="#ff7b72",
        annotation_text=f"{T['avg_txt']} {vp_pct:.1f}%",
        annotation_position="top right",
        annotation_font=dict(color="#ff7b72", family="Mona Sans, Noto Sans Thai, sans-serif", size=11),
    )
    fig_tier.update_layout(
        **GH_PLOT_LAYOUT,
        xaxis=dict(**GH_AXIS_STYLE, title=T["x_tier"], showgrid=False),
        yaxis=dict(**GH_AXIS_STYLE, title=T["y_vp"], range=[0, 102]),
        height=360,
        margin=dict(l=20, r=20, t=30, b=25),
    )
    st.plotly_chart(fig_tier, use_container_width=True)

# ===================== TAB 2: GENRE & FEATURE STRATEGY ======================
with tab2:
    st.markdown(f'<div class="gh-panel-label">{T["lbl_matrix"]}</div>', unsafe_allow_html=True)
    st.subheader(T["h_matrix"])
    genre_rows = []
    for g in TOP_GENRES:
        col = "genre_" + g.lower().replace(" ", "_")
        if col in filtered.columns:
            sub = filtered[filtered[col] == 1]
            if len(sub) > 0:
                genre_rows.append(
                    {
                        "Genre": g,
                        "Game Count": len(sub),
                        "Very Positive Rate (%)": sub["is_very_positive"].mean() * 100,
                        "Median Price": sub["price_thb"].median(),
                        "Median Owners": sub["mid_owners"].median(),
                    }
                )
    if genre_rows:
        df_g = pd.DataFrame(genre_rows).sort_values("Very Positive Rate (%)", ascending=False)
        best_g = df_g.iloc[0]
        fig_g = px.scatter(
            df_g,
            x="Game Count",
            y="Very Positive Rate (%)",
            size="Median Owners",
            color="Median Price",
            text="Genre",
            size_max=46,
            color_continuous_scale=[[0.0, "#3b465e"], [0.5, "#4493f8"], [1.0, "#8dd6ff"]],
            labels={"Game Count": T["x_comp"], "Very Positive Rate (%)": T["y_vp"]},
        )
        fig_g.update_traces(
            textposition="top center",
            textfont=dict(color="#ffffff", size=11),
            marker=dict(line=dict(width=1.2, color="#0d1117")),
            hovertemplate=(
                f"<b>%{{text}}</b><br>{T['x_comp']}: %{{x:,}}<br>"
                f"Very Positive: %{{y:.1f}}%<br>{T['kpi_price']}: ฿%{{marker.color:,.0f}}<extra></extra>"
            ),
        )
        fig_g.add_hline(
            y=vp_pct,
            line_dash="dash",
            line_color="#ff7b72",
            annotation_text=f"{T['avg_txt']} {vp_pct:.1f}%",
            annotation_font=dict(color="#ff7b72", family="Mona Sans, Noto Sans Thai, sans-serif", size=11),
        )
        fig_g.add_annotation(
            x=best_g["Game Count"],
            y=best_g["Very Positive Rate (%)"],
            text=f"{T['top_genre']}: {best_g['Genre']} ({best_g['Very Positive Rate (%)']:.1f}%)",
            showarrow=True,
            arrowhead=2,
            arrowcolor="#5fed83",
            ax=55,
            ay=-32,
            bgcolor="#010409",
            bordercolor="#5fed83",
            borderwidth=1,
            font=dict(color="#5fed83", size=11, family="Mona Sans, Noto Sans Thai, sans-serif"),
        )
        fig_g.update_layout(
            **GH_PLOT_LAYOUT,
            xaxis=dict(**GH_AXIS_STYLE),
            yaxis=dict(**GH_AXIS_STYLE),
            coloraxis_colorbar=dict(
                title=dict(text=T["baht"], font=dict(color="#c9d1d9")),
                tickfont=dict(color="#b1bac4"),
            ),
            height=470,
            margin=dict(l=20, r=20, t=25, b=20),
        )
        st.plotly_chart(fig_g, use_container_width=True)

    st.markdown("<div style='height:0.8rem'></div>", unsafe_allow_html=True)
    f1, f2 = st.columns(2)

    with f1:
        st.markdown(f'<div class="gh-panel-label">{T["lbl_lift"]}</div>', unsafe_allow_html=True)
        st.subheader(T["h_lift"])
        feature_map = (
            {
                "Steam Cloud": "has_steam_cloud",
                "Achievements": "has_achievements",
                "มีเนื้อหาเสริม (DLC)": "has_dlc",
                "รองรับ macOS": "mac",
                "รองรับ Linux": "linux",
                "Steam Workshop": "has_workshop",
                "รองรับจอย (Controller)": "has_controller",
                "รองรับภาษาไทย": "has_thai_support",
                "มีเสียงพากย์ (Full Audio)": "has_full_audio",
                "โหมด Co-op": "is_coop",
                "โหมด Multiplayer": "is_multiplayer",
            }
            if LANG == "th"
            else {
                "Steam Cloud": "has_steam_cloud",
                "Achievements": "has_achievements",
                "Has DLC": "has_dlc",
                "macOS Support": "mac",
                "Linux Support": "linux",
                "Steam Workshop": "has_workshop",
                "Controller Support": "has_controller",
                "Thai Support": "has_thai_support",
                "Full Audio Voice": "has_full_audio",
                "Co-op Mode": "is_coop",
                "Multiplayer Mode": "is_multiplayer",
            }
        )
        lift_rows = []
        for label, col in feature_map.items():
            if col in filtered.columns:
                yes_sub = filtered[filtered[col] == 1]
                no_sub = filtered[filtered[col] == 0]
                if len(yes_sub) >= 10 and len(no_sub) >= 10:
                    lift = (yes_sub["is_very_positive"].mean() - no_sub["is_very_positive"].mean()) * 100
                    lift_rows.append({"Feature": label, "Lift (pp)": lift})
        if lift_rows:
            df_lift = pd.DataFrame(lift_rows).sort_values("Lift (pp)", ascending=True)
            lift_colors = ["#5fed83" if x >= 0 else "#ff7b72" for x in df_lift["Lift (pp)"]]
            fig_lift = go.Figure(
                go.Bar(
                    x=df_lift["Lift (pp)"],
                    y=df_lift["Feature"],
                    orientation="h",
                    marker_color=lift_colors,
                    text=df_lift["Lift (pp)"].map(lambda x: f"{x:+.1f} pp"),
                    textposition="outside",
                    textfont=dict(color="#ffffff", family="ui-monospace, monospace", size=10.5),
                    hovertemplate="<b>%{y}</b><br>Lift: %{x:+.2f} pp<extra></extra>",
                )
            )
            fig_lift.add_vline(x=0, line_color="#484f58", line_width=1.2)
            fig_lift.update_layout(
                **GH_PLOT_LAYOUT,
                xaxis=dict(**GH_AXIS_STYLE, title=T["x_lift"]),
                yaxis={**GH_AXIS_STYLE, "showgrid": False, "tickfont": dict(color="#e6edf3", size=11)},
                height=420,
                margin=dict(l=10, r=50, t=15, b=25),
            )
            st.plotly_chart(fig_lift, use_container_width=True)

    with f2:
        st.markdown(f'<div class="gh-panel-label">{T["lbl_box"]}</div>', unsafe_allow_html=True)
        st.subheader(T["h_box"])
        box_df = filtered.copy()
        box_df["positive_pct"] = box_df["positive_rate"] * 100
        fig_box = px.box(
            box_df,
            x="price_tier_thb",
            y="positive_pct",
            category_orders={"price_tier_thb": TIER_ORDER_THB},
            color="price_tier_thb",
            color_discrete_sequence=["#3b465e", "#4493f8", "#8dd6ff", "#5fed83", "#7873cb"],
            labels={"price_tier_thb": T["x_tier"], "positive_pct": T["y_pos"]},
        )
        fig_box.add_hline(
            y=80,
            line_dash="dash",
            line_color="#5fed83",
            annotation_text=T["thresh_80"],
            annotation_font=dict(color="#5fed83", family="Mona Sans, Noto Sans Thai, sans-serif", size=11),
        )
        fig_box.update_layout(
            **GH_PLOT_LAYOUT,
            xaxis=dict(**GH_AXIS_STYLE, showgrid=False),
            yaxis=dict(**GH_AXIS_STYLE),
            showlegend=False,
            height=420,
            margin=dict(l=10, r=20, t=15, b=25),
        )
        st.plotly_chart(fig_box, use_container_width=True)

# ======================== TAB 3: AI SUCCESS PREDICTOR =======================
with tab3:
    st.markdown(f'<div class="gh-panel-label">{T["lbl_ai"]}</div>', unsafe_allow_html=True)
    st.subheader(f"{T['h_ai']} ({model_name})")
    st.caption(T["ai_cap"])

    left_col, right_col = st.columns([1.25, 1])

    with left_col:
        with st.form("game_predictor_form"):
            p_col1, p_col2, p_col3 = st.columns(3)
            in_price_thb = p_col1.number_input(
                T["f_price"],
                min_value=0,
                max_value=5000,
                value=399,
                step=50,
            )
            in_year = p_col2.number_input(T["f_year"], min_value=2015, max_value=2027, value=2025, step=1)
            in_month = p_col3.selectbox(T["f_month"], options=list(range(1, 13)), index=9)

            in_genres = st.multiselect(
                T["f_genres"],
                options=TOP_GENRES,
                default=["Indie", "RPG"],
            )

            l_col1, l_col2, l_col3 = st.columns(3)
            in_langs = l_col1.slider(T["f_langs"], 1, 30, 8)
            in_audio = l_col2.slider(T["f_audio"], 0, 15, 1)
            in_achievements = l_col3.number_input(T["f_ach"], min_value=0, max_value=500, value=30, step=5)

            d_col1, d_col2, d_col3 = st.columns(3)
            in_dlc = d_col1.number_input(T["f_dlc"], min_value=0, max_value=50, value=1, step=1)
            in_age = d_col2.selectbox(T["f_age"], options=[0, 12, 16, 18], index=0)
            in_desc_words = d_col3.slider(T["f_desc"], 30, 800, 280)

            st.markdown(f"<div class='gh-panel-label' style='margin-top:0.5rem'>{T['f_plat_hdr']}</div>", unsafe_allow_html=True)
            fc1, fc2, fc3 = st.columns(3)
            in_win = fc1.checkbox("Windows", value=True)
            in_mac = fc2.checkbox("macOS", value=True)
            in_linux = fc3.checkbox("Linux", value=False)

            fc4, fc5, fc6 = st.columns(3)
            in_single = fc4.checkbox("Single-player", value=True)
            in_multi = fc5.checkbox("Multiplayer / PvP", value=False)
            in_coop = fc6.checkbox("Co-op", value=False)

            fc7, fc8, fc9 = st.columns(3)
            in_controller = fc7.checkbox("Controller Support", value=True)
            in_workshop = fc8.checkbox("Steam Workshop", value=True)
            in_cloud = fc9.checkbox("Steam Cloud", value=True)

            fc10, fc11, fc12 = st.columns(3)
            in_cards = fc10.checkbox("Trading Cards", value=True)
            in_website = fc11.checkbox("Official Website", value=True)
            in_thai = fc12.checkbox(T["f_thai"], value=True)

            st.form_submit_button(T["btn_predict"], use_container_width=True, type="primary")

    in_price_usd = float(in_price_thb) / float(fx_rate)
    input_row = {col: 0 for col in feature_cols}
    input_row.update(
        {
            "price": in_price_usd,
            "is_free": int(in_price_thb == 0),
            "release_year": int(in_year),
            "release_month": int(in_month),
            "required_age": int(in_age),
            "dlc_count": int(in_dlc),
            "has_dlc": int(in_dlc > 0),
            "achievements": int(in_achievements),
            "has_achievements": int(in_achievements > 0),
            "windows": int(in_win),
            "mac": int(in_mac),
            "linux": int(in_linux),
            "num_platforms": int(in_win) + int(in_mac) + int(in_linux),
            "num_languages": int(in_langs),
            "num_audio_languages": int(in_audio),
            "has_full_audio": int(in_audio > 0),
            "has_thai_support": int(in_thai),
            "has_website": int(in_website),
            "desc_word_count": int(in_desc_words),
            "is_singleplayer": int(in_single),
            "is_multiplayer": int(in_multi),
            "is_coop": int(in_coop),
            "has_controller": int(in_controller),
            "has_workshop": int(in_workshop),
            "has_steam_cloud": int(in_cloud),
            "has_trading_cards": int(in_cards),
            "num_genres": len(in_genres),
        }
    )
    for g in in_genres:
        g_col = "genre_" + g.lower().replace(" ", "_")
        if g_col in input_row:
            input_row[g_col] = 1

    X_input = pd.DataFrame([input_row])[feature_cols]
    prob_vp = float(model.predict_proba(X_input)[0, 1]) * 100
    pred_class = int(model.predict(X_input)[0])

    with right_col:
        verdict_html = (
            f'<div class="gh-verdict-pass"><span class="gh-accent-dot"></span>&nbsp; <strong>{T["verdict_pass"]}</strong> ({T["prob_lbl"]} {prob_vp:.1f}%)</div>'
            if pred_class == 1
            else f'<div class="gh-verdict-warn"><strong>{T["verdict_warn"]}</strong> ({T["prob_lbl"]} {prob_vp:.1f}%)</div>'
        )
        st.markdown(
            f"""
            <div class="gh-copilot-glow">
                <div class="gh-copilot-header">
                    <span class="gh-copilot-title">{T['ai_out_hdr']} · {model_name}</span>
                    <span class="gh-copilot-price">฿{in_price_thb:,} (${in_price_usd:.2f})</span>
                </div>
                {verdict_html}
            </div>
            """,
            unsafe_allow_html=True,
        )

        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=prob_vp,
                number={"suffix": "%", "font": {"size": 40, "family": "ui-monospace, monospace", "color": "#ffffff"}},
                title={"text": T["gauge_title"], "font": {"size": 13, "color": "#c9d1d9"}},
                gauge={
                    "axis": {"range": [0, 100], "tickcolor": "#484f58", "tickfont": {"color": "#b1bac4"}},
                    "bar": {"color": "#8dd6ff"},
                    "bgcolor": "#0d1117",
                    "bordercolor": "#30363d",
                    "steps": [
                        {"range": [0, 45], "color": "rgba(255, 123, 114, 0.22)"},
                        {"range": [45, 70], "color": "rgba(68, 147, 248, 0.20)"},
                        {"range": [70, 100], "color": "rgba(95, 237, 131, 0.22)"},
                    ],
                    "threshold": {
                        "line": {"color": "#5fed83", "width": 2.5},
                        "thickness": 0.75,
                        "value": 50,
                    },
                },
            )
        )
        fig_gauge.update_layout(
            **GH_PLOT_LAYOUT,
            height=305,
            margin=dict(l=24, r=24, t=58, b=24),
        )
        st.plotly_chart(fig_gauge, use_container_width=True)

        tips = []
        lo_sweet, hi_sweet = int(round(5 * fx_rate)), int(round(14.99 * fx_rate))
        if LANG == "th":
            if not in_cloud:
                tips.append("เพิ่ม <strong>Steam Cloud</strong> (+15.8 pp Lift สูงสุดในข้อมูลจริง)")
            if in_achievements == 0:
                tips.append("เพิ่ม <strong>Steam Achievements</strong> (+11.9 pp Lift)")
            if not in_controller:
                tips.append("เพิ่ม <strong>Controller Support</strong> (+8.5 pp Lift) เพื่อรองรับจอยและ Steam Deck")
            if not in_workshop:
                tips.append("พิจารณาเปิด <strong>Steam Workshop</strong> (+9.0 pp Lift) หากเกมรองรับ Mod")
            if in_price_thb == 0 or in_price_thb > int(round(30 * fx_rate)):
                tips.append(f"พิจารณาช่วงราคา Sweet Spot <strong>฿{lo_sweet:,}–฿{hi_sweet:,}</strong> (Very Positive เฉลี่ย 63.3%)")
            if in_langs < 8:
                tips.append("เพิ่มการรองรับภาษา (Localization) โดยเฉพาะกลุ่ม 16+ ภาษา (Very Positive 63.1%)")
        else:
            if not in_cloud:
                tips.append("Enable <strong>Steam Cloud</strong> (+15.8 pp highest lift in real data)")
            if in_achievements == 0:
                tips.append("Add <strong>Steam Achievements</strong> (+11.9 pp lift)")
            if not in_controller:
                tips.append("Add <strong>Controller Support</strong> (+8.5 pp lift) for gamepad & Steam Deck")
            if not in_workshop:
                tips.append("Consider <strong>Steam Workshop</strong> (+9.0 pp lift) for community mods")
            if in_price_thb == 0 or in_price_thb > int(round(30 * fx_rate)):
                tips.append(f"Consider the pricing sweet spot <strong>฿{lo_sweet:,}–฿{hi_sweet:,}</strong> (63.3% Very Positive)")
            if in_langs < 8:
                tips.append("Expand localization (16+ languages achieve 63.1% Very Positive)")

        if tips:
            items_html = "".join([f"<li>{t}</li>" for t in tips[:4]])
            st.markdown(
                f'<div class="gh-tips-box"><div class="gh-panel-label">{T["tips_hdr"]}</div><ul>{items_html}</ul></div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="gh-tips-box"><div class="gh-panel-label">{T["tips_hdr"]}</div>{T["tips_all_good"]}</div>',
                unsafe_allow_html=True,
            )

    if metadata is not None:
        st.markdown("<div style='height:1.1rem'></div>", unsafe_allow_html=True)
        st.markdown(f'<div class="gh-panel-label">{T["lbl_eval"]}</div>', unsafe_allow_html=True)
        st.subheader(T["h_eval"])
        m = metadata.get("metrics", {})
        mc1, mc2, mc3, mc4, mc5, mc6 = st.columns(6)
        mc1.metric(T["m_acc"], f"{m.get('accuracy', 0)*100:.1f}%")
        mc2.metric(T["m_prec"], f"{m.get('precision', 0)*100:.1f}%")
        mc3.metric(T["m_rec"], f"{m.get('recall', 0)*100:.1f}%")
        mc4.metric(T["m_f1"], f"{m.get('f1_score', 0)*100:.1f}%")
        mc5.metric(T["m_roc"], f"{m.get('roc_auc', 0):.3f}")
        mc6.metric(T["m_pr"], f"{m.get('pr_auc', 0):.3f}")

        st.markdown("<div style='height:0.75rem'></div>", unsafe_allow_html=True)
        ev1, ev2 = st.columns([1.2, 1])
        with ev1:
            if "all_models_comparison" in metadata:
                st.markdown(f'<div class="gh-panel-label">{T["lbl_bench"]}</div>', unsafe_allow_html=True)
                rows_html = []
                for idx_m, r in enumerate(metadata["all_models_comparison"]):
                    tr_cls = ' class="best-row"' if idx_m == 0 else ""
                    auc_cls = "num highlight" if idx_m == 0 else "num"
                    rows_html.append(
                        f"<tr{tr_cls}>"
                        f"<td>{r.get('Model', '')}</td>"
                        f"<td class='num'>{r.get('Accuracy', 0)*100:.2f}%</td>"
                        f"<td class='num'>{r.get('Precision', 0)*100:.2f}%</td>"
                        f"<td class='num'>{r.get('Recall', 0)*100:.2f}%</td>"
                        f"<td class='num'>{r.get('F1-Score', 0)*100:.2f}%</td>"
                        f"<td class='{auc_cls}'>{r.get('Test ROC-AUC', 0):.4f}</td>"
                        f"<td class='{auc_cls}'>{r.get('PR-AUC', 0):.4f}</td>"
                        f"</tr>"
                    )
                hdr_model = "แบบจำลอง" if LANG == "th" else "Model"
                table_html = f"""
                <div class="gh-table-wrap">
                    <table class="gh-table">
                        <thead>
                            <tr>
                                <th>{hdr_model}</th>
                                <th class="num">{T['m_acc']}</th>
                                <th class="num">{T['m_prec']}</th>
                                <th class="num">{T['m_rec']}</th>
                                <th class="num">{T['m_f1']}</th>
                                <th class="num">ROC-AUC</th>
                                <th class="num">PR-AUC</th>
                            </tr>
                        </thead>
                        <tbody>{''.join(rows_html)}</tbody>
                    </table>
                </div>
                """
                st.markdown(table_html, unsafe_allow_html=True)

        with ev2:
            if "top_features" in metadata:
                st.markdown(f'<div class="gh-panel-label">{T["lbl_fi"]} ({model_name})</div>', unsafe_allow_html=True)
                df_fi = pd.DataFrame(metadata["top_features"]).head(10).sort_values("Importance", ascending=True).copy()
                if LANG == "th":
                    df_fi["Label"] = df_fi["Feature"].map(lambda k: FEATURE_LABELS_TH.get(k, k))
                else:
                    df_fi["Label"] = df_fi["Feature"]
                fig_fi = go.Figure(
                    go.Bar(
                        x=df_fi["Importance"],
                        y=df_fi["Label"],
                        orientation="h",
                        marker_color="#8dd6ff",
                        hovertemplate="<b>%{y}</b><br>Importance: %{x:.4f}<extra></extra>",
                    )
                )
                fig_fi.update_layout(
                    **GH_PLOT_LAYOUT,
                    xaxis=dict(**GH_AXIS_STYLE, title=T["x_imp"]),
                    yaxis={
                        **GH_AXIS_STYLE,
                        "showgrid": False,
                        "tickfont": dict(color="#e6edf3", family="Mona Sans, Noto Sans Thai, sans-serif", size=11),
                    },
                    height=330,
                    margin=dict(l=15, r=18, t=12, b=36),
                )
                st.plotly_chart(fig_fi, use_container_width=True)

# ========================== TAB 4: DATASET EXPLORER =========================
with tab4:
    st.markdown(f'<div class="gh-panel-label">{T["lbl_exp"]}</div>', unsafe_allow_html=True)
    st.subheader(T["h_exp"])
    search_col, sort_col = st.columns([2, 1])
    query = search_col.text_input(T["search_lbl"], placeholder=T["search_ph"])
    sort_options = (
        {
            "จำนวนรีวิวรวม (มาก -> น้อย)": "total_reviews",
            "อัตรารีวิวเชิงบวก % (มาก -> น้อย)": "positive_rate",
            "ราคาบาท (มาก -> น้อย)": "price_thb",
            "ยอดผู้ครอบครองประเมิน": "mid_owners",
            "ปีที่วางจำหน่าย (ใหม่ -> เก่า)": "release_year",
        }
        if LANG == "th"
        else {
            "Total Reviews (High -> Low)": "total_reviews",
            "Positive Rate % (High -> Low)": "positive_rate",
            "Price THB (High -> Low)": "price_thb",
            "Estimated Owners": "mid_owners",
            "Release Year (Newest)": "release_year",
        }
    )
    sort_label = sort_col.selectbox(T["sort_lbl"], options=list(sort_options.keys()), index=0)
    sort_by = sort_options[sort_label]

    view_df = filtered.copy()
    if query.strip():
        view_df = view_df[view_df["name"].str.contains(query.strip(), case=False, na=False)]

    display_cols = [
        c
        for c in [
            "app_id",
            "name",
            "release_year",
            "price_thb",
            "primary_genre",
            "total_reviews",
            "positive_rate",
            "is_very_positive",
            "num_languages",
            "mid_owners",
        ]
        if c in view_df.columns
    ]
    view_df = view_df.sort_values(sort_by, ascending=False)[display_cols].copy()
    if "positive_rate" in view_df.columns:
        view_df["positive_rate"] = (view_df["positive_rate"] * 100).round(2)

    rename_cols = (
        {
            "app_id": "AppID",
            "name": "ชื่อเกม",
            "release_year": "ปีที่ออก",
            "price_thb": "ราคา (บาท)",
            "primary_genre": "แนวเกมหลัก",
            "total_reviews": "จำนวนรีวิว",
            "positive_rate": "รีวิวบวก (%)",
            "is_very_positive": "Very Positive",
            "num_languages": "จำนวนภาษา",
            "mid_owners": "ผู้เล่นประเมิน",
        }
        if LANG == "th"
        else {
            "app_id": "AppID",
            "name": "Game Title",
            "release_year": "Year",
            "price_thb": "Price (THB)",
            "primary_genre": "Primary Genre",
            "total_reviews": "Reviews",
            "positive_rate": "Positive (%)",
            "is_very_positive": "Very Positive",
            "num_languages": "Languages",
            "mid_owners": "Est. Owners",
        }
    )
    view_disp = view_df.rename(columns=rename_cols)
    p_col_name = "ราคา (บาท)" if LANG == "th" else "Price (THB)"
    r_col_name = "รีวิวบวก (%)" if LANG == "th" else "Positive (%)"
    rev_col_name = "จำนวนรีวิว" if LANG == "th" else "Reviews"
    own_col_name = "ผู้เล่นประเมิน" if LANG == "th" else "Est. Owners"

    st.dataframe(
        view_disp.head(500),
        use_container_width=True,
        hide_index=True,
        column_config={
            p_col_name: st.column_config.NumberColumn(format="฿%d"),
            r_col_name: st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f%%"),
            rev_col_name: st.column_config.NumberColumn(format="%d"),
            own_col_name: st.column_config.NumberColumn(format="%d"),
        },
    )

    csv_bytes = view_disp.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        label=T["btn_dl"],
        data=csv_bytes,
        file_name="steam_games_filtered_thb.csv",
        mime="text/csv",
    )

# ---------------------------------------------------------------------------
# Bottom Pure-Black Footer Band
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="gh-footer-band">
        <div>
            {T['footer_l1']}<br>
            {T['footer_l2']}
        </div>
        <div style="display:flex; gap:1.25rem;">
            <a href="https://huggingface.co/datasets/FronkonGames/steam-games-dataset" target="_blank">FronkonGames Dataset</a>
            <a href="https://github.com/wongrapee-s-hash/steam-game-analytics" target="_blank">GitHub Repository</a>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)
