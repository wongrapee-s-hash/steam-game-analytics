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
    page_title="steam-game-analytics · Steam Market Analytics & AI Predictor",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# GitHub Design System Tokens (github.design.md)
# - Dual Canvas: #000000 (bands) / #0d1117 (canvas) / #010409 (inset sidebar)
# - Surface Ladder: #151a22 -> #24292f -> #2e374a (zero box-shadows)
# - Single Link Voltage: #8dd6ff (arctic blue) + #4493f8 (product accent)
# - Two Greens, Two Jobs: #5fed83 (accent dot/glow) vs #08872b (CTA button)
# - Typography: Mona Sans variable (weights 425-480) + Noto Sans Thai + ui-monospace
# - Three-Tier Radius: 60px pill switcher / 16px cards / 8px buttons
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
        --gh-ink-default: #f0f6fc;
        --gh-ink-muted: #9198a1;
        --gh-ink-subtle: #a4aea6;
        --gh-hairline: #484f58;
        --gh-link-blue: #8dd6ff;
        --gh-link-accent: #4493f8;
        --gh-accent-green: #5fed83;
        --gh-success-emphasis: #08872b;
        --gh-danger-red: #ff7b72;
        --gh-font-sans: 'Mona Sans', 'Noto Sans Thai', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        --gh-font-mono: ui-monospace, SFMono-Regular, 'SF Mono', Menlo, Consolas, monospace;
    }

    html, body, .stApp, [data-testid="stAppViewContainer"] {
        background-color: var(--gh-canvas) !important;
        color: var(--gh-ink-default) !important;
        font-family: var(--gh-font-sans) !important;
    }

    /* Streamlit top header bar blended to pure black band */
    header[data-testid="stHeader"] {
        background-color: var(--gh-canvas-pure) !important;
        border-bottom: 1px solid var(--gh-surface-2);
    }

    .block-container {
        padding-top: 2.2rem !important;
        padding-bottom: 0 !important;
        max-width: 1380px;
    }

    /* Sidebar — canvas-inset (#010409) */
    section[data-testid="stSidebar"] {
        background-color: var(--gh-canvas-inset) !important;
        border-right: 1px solid var(--gh-surface-2) !important;
    }
    section[data-testid="stSidebar"] * {
        color: var(--gh-ink-default);
        font-family: var(--gh-font-sans) !important;
    }
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3 {
        font-weight: 480 !important;
        font-size: 0.95rem !important;
        letter-spacing: 0.01em;
        color: var(--gh-ink) !important;
    }

    /* Inputs & controls dark surface overrides */
    .stNumberInput input,
    .stTextInput input,
    .stSelectbox div[data-baseweb="select"] > div,
    .stMultiSelect div[data-baseweb="select"] > div {
        background-color: var(--gh-surface-1) !important;
        border: 1px solid var(--gh-hairline) !important;
        border-radius: 8px !important;
        color: var(--gh-ink-default) !important;
    }
    .stNumberInput button {
        background-color: var(--gh-surface-2) !important;
        border-color: var(--gh-hairline) !important;
        color: var(--gh-ink-default) !important;
    }

    /* Slider & radio accent — link-accent (#4493f8) instead of Streamlit default red */
    div[data-baseweb="slider"] div[role="slider"] {
        background-color: var(--gh-link-blue) !important;
        border: 2px solid var(--gh-canvas-pure) !important;
    }
    div[data-baseweb="slider"] > div > div > div {
        background-color: var(--gh-link-accent) !important;
    }
    div[role="radiogroup"] label div[data-testid="stMarkdownContainer"] p {
        font-size: 0.88rem !important;
        color: var(--gh-ink-default) !important;
    }

    /* Top Dual-Canvas Band (#000000 canvas-pure, 0px radius) */
    .gh-top-band {
        background-color: var(--gh-canvas-pure);
        border: 1px solid var(--gh-surface-2);
        border-radius: 0px;
        padding: 1.75rem 2rem 1.65rem 2rem;
        margin: 0 -0.25rem 1.5rem -0.25rem;
    }
    .gh-breadcrumb {
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.75rem;
        margin-bottom: 1rem;
        padding-bottom: 0.85rem;
        border-bottom: 1px solid var(--gh-surface-2);
    }
    .gh-repo-path {
        font-family: var(--gh-font-mono);
        font-size: 0.82rem;
        color: var(--gh-ink-muted);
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
    .gh-nav-links {
        display: inline-flex;
        align-items: center;
        gap: 1.1rem;
        font-size: 0.82rem;
        font-family: var(--gh-font-mono);
    }
    .gh-nav-links a {
        color: var(--gh-link-blue) !important;
        text-decoration: none;
    }
    .gh-nav-links a:hover {
        text-decoration: underline;
    }
    .gh-hero-title {
        margin: 0;
        font-family: var(--gh-font-sans);
        font-size: 2.05rem;
        font-weight: 425 !important;
        line-height: 1.18;
        letter-spacing: -0.03em;
        color: var(--gh-ink);
    }
    .gh-hero-sub {
        margin: 0.55rem 0 1.05rem 0;
        font-size: 0.96rem;
        font-weight: 400;
        line-height: 1.5;
        color: var(--gh-ink-subtle);
        max-width: 820px;
    }
    .gh-meta-strip {
        display: flex;
        flex-wrap: wrap;
        gap: 0.6rem;
        align-items: center;
    }
    .gh-meta-pill {
        font-family: var(--gh-font-mono);
        font-size: 0.78rem;
        color: var(--gh-link-blue);
        background-color: var(--gh-canvas);
        border: 1px solid var(--gh-surface-2);
        border-radius: 60px;
        padding: 0.25rem 0.75rem;
    }
    .gh-meta-pill.stroke-blue {
        border-color: rgba(141, 214, 255, 0.45);
    }

    /* Pill Segmented Switcher — 60px radius dominant (github.design.md) */
    .stTabs [data-baseweb="tab-list"] {
        display: inline-flex;
        gap: 4px;
        background-color: var(--gh-surface-1) !important;
        border: 1px solid var(--gh-surface-2) !important;
        padding: 4px !important;
        border-radius: 60px !important;
        margin-bottom: 1.25rem !important;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 60px !important;
        padding: 0.48rem 1.15rem !important;
        height: 40px !important;
        font-family: var(--gh-font-sans) !important;
        font-size: 0.92rem !important;
        font-weight: 500 !important;
        color: var(--gh-ink-muted) !important;
        background-color: transparent !important;
        border: none !important;
    }
    .stTabs [data-baseweb="tab"]:hover {
        color: var(--gh-ink-default) !important;
    }
    .stTabs [aria-selected="true"] {
        background-color: var(--gh-surface-2) !important;
        color: var(--gh-ink) !important;
        border: 1px solid var(--gh-hairline) !important;
    }
    .stTabs [data-baseweb="tab-highlight"],
    .stTabs [data-baseweb="tab-border"] {
        display: none !important;
    }

    /* Section Headings — Mona Sans weight 460-480 (never bold 700) */
    h2, .stSubheader, div[data-testid="stHeadingWithActionElements"] h2,
    div[data-testid="stHeadingWithActionElements"] h3 {
        font-family: var(--gh-font-sans) !important;
        font-weight: 460 !important;
        color: var(--gh-ink) !important;
        letter-spacing: -0.01em !important;
    }
    div[data-testid="stHeadingWithActionElements"] h3 {
        font-size: 1.18rem !important;
        font-weight: 480 !important;
    }

    /* Narrative Flow Panel (surface-1, 16px radius, 1px hairline, zero shadow) */
    .gh-story-panel {
        background-color: var(--gh-surface-1);
        border: 1px solid var(--gh-surface-2);
        border-radius: 16px;
        padding: 1rem 1.35rem;
        margin-bottom: 1.2rem;
        font-size: 0.9rem;
        line-height: 1.65;
        color: var(--gh-ink-default);
    }
    .gh-code-tag {
        font-family: var(--gh-font-mono);
        font-size: 0.76rem;
        color: var(--gh-link-blue);
        background-color: var(--gh-canvas);
        border: 1px solid var(--gh-surface-2);
        border-radius: 6px;
        padding: 0.1rem 0.45rem;
        margin-right: 0.25rem;
    }

    /* KPI Metric Cards — surface-1 (#151a22), 16px radius, 1px border, ZERO box-shadow */
    div[data-testid="stMetric"] {
        background-color: var(--gh-surface-1) !important;
        border: 1px solid var(--gh-surface-2) !important;
        border-radius: 16px !important;
        padding: 1.15rem 1.3rem !important;
        box-shadow: none !important;
    }
    div[data-testid="stMetricLabel"] p {
        color: var(--gh-ink-muted) !important;
        font-size: 0.84rem !important;
        font-weight: 400 !important;
    }
    div[data-testid="stMetricValue"] div {
        color: var(--gh-ink) !important;
        font-weight: 480 !important;
        font-variant-numeric: tabular-nums;
        letter-spacing: -0.02em;
    }
    div[data-testid="stMetricDelta"] {
        font-family: var(--gh-font-mono) !important;
        font-size: 0.8rem !important;
    }

    /* Chart Container Styling — code-tab-panel (#151a22, 16px radius, 1px #24292f) */
    .gh-panel-label {
        font-family: var(--gh-font-mono);
        font-size: 0.76rem;
        color: var(--gh-ink-muted);
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.2rem;
    }
    div[data-testid="stPlotlyChart"] {
        background-color: var(--gh-surface-1);
        border: 1px solid var(--gh-surface-2);
        border-radius: 16px;
        padding: 0.5rem 0.5rem 0.25rem 0.5rem;
        overflow: hidden;
    }

    /* Form Panel */
    div[data-testid="stForm"] {
        background-color: var(--gh-surface-1) !important;
        border: 1px solid var(--gh-surface-2) !important;
        border-radius: 16px !important;
        padding: 1.25rem 1.35rem !important;
    }

    /* Primary CTA Button — success-emphasis (#08872b), 8px radius (Two Greens, Two Jobs) */
    button[kind="primary"],
    .stDownloadButton button {
        background-color: var(--gh-success-emphasis) !important;
        color: var(--gh-ink) !important;
        border: 1px solid rgba(255, 255, 255, 0.15) !important;
        border-radius: 8px !important;
        font-family: var(--gh-font-sans) !important;
        font-weight: 500 !important;
        font-size: 0.94rem !important;
        padding: 0.55rem 1.15rem !important;
        box-shadow: none !important;
    }
    button[kind="primary"]:hover,
    .stDownloadButton button:hover {
        background-color: #0a9e33 !important;
        border-color: rgba(255, 255, 255, 0.28) !important;
    }

    /* Copilot Single Atmospheric Glow — STRICTLY scoped to AI Predictor Result Panel */
    .gh-copilot-glow {
        background:
            radial-gradient(120% 90% at 50% 0%, rgba(147, 80, 255, 0.24) 0%, rgba(80, 73, 194, 0.14) 40%, rgba(14, 10, 162, 0.05) 72%, rgba(21, 26, 34, 1) 100%),
            var(--gh-surface-1);
        border: 1px solid rgba(120, 115, 203, 0.45);
        border-radius: 16px;
        padding: 1.25rem 1.35rem;
        margin-bottom: 1rem;
    }
    .gh-copilot-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 0.75rem;
        padding-bottom: 0.65rem;
        border-bottom: 1px solid rgba(120, 115, 203, 0.25);
    }
    .gh-copilot-title {
        font-family: var(--gh-font-mono);
        font-size: 0.8rem;
        color: #e6b7fe;
        letter-spacing: 0.04em;
    }
    .gh-copilot-price {
        font-family: var(--gh-font-mono);
        font-size: 0.82rem;
        color: var(--gh-link-blue);
    }
    .gh-verdict-pass {
        border: 1px solid rgba(95, 237, 131, 0.4);
        background-color: rgba(8, 135, 43, 0.16);
        color: #f0f6fc;
        border-radius: 8px;
        padding: 0.75rem 1rem;
        font-size: 0.9rem;
        margin-top: 0.5rem;
    }
    .gh-verdict-warn {
        border: 1px solid rgba(255, 123, 114, 0.45);
        background-color: rgba(255, 123, 114, 0.12);
        color: #f0f6fc;
        border-radius: 8px;
        padding: 0.75rem 1rem;
        font-size: 0.9rem;
        margin-top: 0.5rem;
    }
    .gh-tips-box {
        background-color: var(--gh-surface-1);
        border: 1px solid var(--gh-surface-2);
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
        color: var(--gh-ink-subtle);
    }
    .gh-tips-box strong {
        color: var(--gh-ink-default);
        font-weight: 500;
    }

    /* Sidebar metadata panel */
    .gh-sidebar-meta {
        background-color: var(--gh-surface-1);
        border: 1px solid var(--gh-surface-2);
        border-radius: 12px;
        padding: 0.9rem 1rem;
        font-size: 0.78rem;
        color: var(--gh-ink-muted);
        line-height: 1.6;
        margin-top: 0.75rem;
    }
    .gh-sidebar-meta code {
        font-family: var(--gh-font-mono);
        color: var(--gh-link-blue);
        background: var(--gh-canvas);
        padding: 0.08rem 0.35rem;
        border-radius: 4px;
        font-size: 0.75rem;
    }

    /* Footer Band (#000000 canvas-pure, 0px radius) */
    .gh-footer-band {
        background-color: var(--gh-canvas-pure);
        border-top: 1px solid var(--gh-surface-2);
        padding: 1.75rem 2rem;
        margin: 2.5rem -0.25rem 0 -0.25rem;
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 1rem;
        font-size: 0.8rem;
        color: var(--gh-ink-muted);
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
# Constants & Paths
# ---------------------------------------------------------------------------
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

# Shared Dark Native Plotly Layout Tokens
GH_PLOT_LAYOUT = dict(
    font=dict(family="Mona Sans, Noto Sans Thai, sans-serif", color="#f0f6fc", size=12),
    paper_bgcolor="#151a22",
    plot_bgcolor="#151a22",
    hoverlabel=dict(
        bgcolor="#010409",
        bordercolor="#484f58",
        font=dict(family="ui-monospace, Noto Sans Thai, monospace", color="#f0f6fc", size=12),
    ),
)

GH_AXIS_STYLE = dict(
    gridcolor="#24292f",
    zerolinecolor="#484f58",
    tickfont=dict(color="#9198a1", size=11),
    title_font=dict(color="#a4aea6", size=12),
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


def build_thb_tier_map(fx: float):
    b1 = int(round(4.99 * fx))
    b2_lo = int(round(5.0 * fx))
    b2_hi = int(round(14.99 * fx))
    b3_lo = int(round(15.0 * fx))
    b3_hi = int(round(29.99 * fx))
    b4 = int(round(30.0 * fx))
    mapping = {
        "Free": "ฟรี (฿0)",
        "$0.01-$4.99": f"฿1–฿{b1:,}",
        "$5-$14.99": f"฿{b2_lo:,}–฿{b2_hi:,}",
        "$15-$29.99": f"฿{b3_lo:,}–฿{b3_hi:,}",
        "$30+": f"มากกว่า ฿{b4:,}",
    }
    order = [mapping[k] for k in RAW_TIER_ORDER]
    return mapping, order


# ---------------------------------------------------------------------------
# Load Data & Model
# ---------------------------------------------------------------------------
data_path = find_existing_path(DATA_CANDIDATES)
model_path = find_existing_path(MODEL_CANDIDATES)
meta_path = find_existing_path(META_CANDIDATES)

st.sidebar.markdown("### ตัวกรองและการตั้งค่า")

if data_path is None:
    st.warning("ไม่พบไฟล์ data/steam_games_cleaned.csv กรุณาอัปโหลดไฟล์เพื่อเริ่มใช้งาน")
    uploaded_csv = st.file_uploader("อัปโหลด steam_games_cleaned.csv", type=["csv"])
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
    model_name = "Random Forest (Fallback)"

# ---------------------------------------------------------------------------
# Sidebar Controls (THB Currency + Filters)
# ---------------------------------------------------------------------------
fx_rate = st.sidebar.number_input(
    "อัตราแลกเปลี่ยน (บาท / 1 USD)",
    min_value=25.0,
    max_value=45.0,
    value=34.0,
    step=0.5,
    help="แปลงราคาเกมจาก USD ในชุดข้อมูล Steam เป็นบาทไทย (THB)",
)

df = df.copy()
df["price_thb"] = (df["price"] * fx_rate).round(0)
tier_map_thb, TIER_ORDER_THB = build_thb_tier_map(fx_rate)
df["price_tier_thb"] = df["price_tier"].map(tier_map_thb).fillna("อื่นๆ")

st.sidebar.markdown("---")

min_yr, max_yr = int(df["release_year"].min()), int(df["release_year"].max())
year_range = st.sidebar.slider(
    "ช่วงปีที่วางจำหน่าย",
    min_value=min_yr,
    max_value=max_yr,
    value=(min_yr, max_yr),
)

max_price_thb = int(np.ceil(df["price_thb"].max() / 100.0) * 100)
price_range_thb = st.sidebar.slider(
    "ช่วงราคาเกม (THB)",
    min_value=0,
    max_value=max_price_thb,
    value=(0, max_price_thb),
    step=50,
    format="฿%d",
)

selected_genres = st.sidebar.multiselect(
    "แนวเกม (Genres)",
    options=TOP_GENRES,
    default=[],
    placeholder="ทุกแนวเกม",
)

platform_filter = st.sidebar.radio(
    "ระบบปฏิบัติการที่รองรับ",
    options=["ทั้งหมด", "รองรับ Mac", "รองรับ Linux", "รองรับครบ 3 ระบบ (Win/Mac/Linux)"],
    index=0,
)

price_type_filter = st.sidebar.radio(
    "รูปแบบราคา",
    options=["ทั้งหมด", "เกมเสียเงิน (Paid)", "เกมฟรี (Free-to-Play)"],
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

if platform_filter == "รองรับ Mac" and "mac" in filtered.columns:
    filtered = filtered[filtered["mac"] == 1]
elif platform_filter == "รองรับ Linux" and "linux" in filtered.columns:
    filtered = filtered[filtered["linux"] == 1]
elif platform_filter == "รองรับครบ 3 ระบบ (Win/Mac/Linux)" and "num_platforms" in filtered.columns:
    filtered = filtered[filtered["num_platforms"] == 3]

if price_type_filter == "เกมเสียเงิน (Paid)":
    filtered = filtered[filtered["is_free"] == 0]
elif price_type_filter == "เกมฟรี (Free-to-Play)":
    filtered = filtered[filtered["is_free"] == 1]

st.sidebar.markdown(
    f"""
    <div class="gh-sidebar-meta">
        <div><span class="gh-accent-dot"></span>&nbsp; <strong>Dataset Status</strong></div>
        แสดงผล <code>{len(filtered):,}</code> / <code>{len(df):,}</code> เกม<br>
        FX Rate: <code>1 USD = ฿{fx_rate:.2f}</code><br>
        Model: <code>{model_name}</code>
        <hr style="border-color:#24292f; margin:0.6rem 0;">
        <strong>ผู้จัดทำ</strong><br>
        นายวงศ์รพี ศิริวารินทร์<br>
        <code>056860405034-0</code> · วิศวกรรมคอมพิวเตอร์<br>
        คณะวิศวกรรมศาสตร์ มทร.พระนคร (RMUTP)
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Top Pure-Black Header Band (#000000 canvas-pure, 0px radius)
# ---------------------------------------------------------------------------
roc_str = (
    f"ROC-AUC {metadata['metrics']['roc_auc']:.3f}"
    if metadata and "metrics" in metadata and "roc_auc" in metadata["metrics"]
    else "Classification"
)
pr_str = (
    f"PR-AUC {metadata['metrics']['pr_auc']:.3f}"
    if metadata and "metrics" in metadata and "pr_auc" in metadata["metrics"]
    else ""
)
model_pill = f"{model_name} · {roc_str}" + (f" · {pr_str}" if pr_str else "")

st.markdown(
    f"""
    <div class="gh-top-band">
        <div class="gh-breadcrumb">
            <div class="gh-repo-path">
                <span class="gh-accent-dot"></span>
                <span>wongrapee-s-hash</span> /
                <a href="https://github.com/wongrapee-s-hash/steam-game-analytics" target="_blank">steam-game-analytics</a>
                <span>· Mini Project 1</span>
            </div>
            <div class="gh-nav-links">
                <a href="https://huggingface.co/datasets/FronkonGames/steam-games-dataset" target="_blank">Dataset</a>
                <a href="https://github.com/wongrapee-s-hash/steam-game-analytics" target="_blank">Source</a>
            </div>
        </div>
        <h1 class="gh-hero-title">Steam Games Market Analytics &amp; Player Satisfaction Predictor</h1>
        <p class="gh-hero-sub">
            ระบบวิเคราะห์ตลาดเกมบนแพลตฟอร์ม Steam และแบบจำลองจำแนกแนวโน้มรีวิวระดับ Very Positive (&ge; 80%)
            แสดงผลในสกุลเงินบาทไทย (THB) จากข้อมูลจริงปี 2015–2025
        </p>
        <div class="gh-meta-strip">
            <span class="gh-meta-pill stroke-blue">{len(df):,} games · 39 pre-launch features</span>
            <span class="gh-meta-pill">THB (฿{fx_rate:.2f}/USD)</span>
            <span class="gh-meta-pill">{model_pill}</span>
            <span class="gh-meta-pill">RMUTP · 2569-2 คคพ.68-1</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if len(filtered) == 0:
    st.warning("ไม่พบข้อมูลเกมที่ตรงกับเงื่อนไขตัวกรอง กรุณาปรับตัวกรองด้านซ้าย")
    st.stop()

# ---------------------------------------------------------------------------
# Segmented Pill Navigation (60px pill radius, zero emojis)
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "ภาพรวมตลาด",
        "กลยุทธ์แนวเกมและฟีเจอร์",
        "AI Predictor",
        "สำรวจข้อมูล",
    ]
)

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

    st.markdown(
        f"""
        <div class="gh-story-panel">
            <span class="gh-code-tag">DATA</span> วิเคราะห์ข้อมูล <strong>{len(filtered):,} เกม</strong> &nbsp;&rarr;&nbsp;
            <span class="gh-code-tag">INFORMATION</span> อัตรา Very Positive เฉลี่ย <strong>{vp_pct:.1f}%</strong> · ราคามัธยฐาน <strong>฿{median_price_thb:,.0f}</strong> &nbsp;&rarr;&nbsp;
            <span class="gh-code-tag">INSIGHT</span> ช่วงราคา <strong>{best_tier_label}</strong> ทำคะแนนดีที่สุดที่ <strong>{best_tier_val:.1f}%</strong> &nbsp;&rarr;&nbsp;
            <span class="gh-code-tag">DECISION</span> จำลองราคาและฟีเจอร์เกมก่อนเปิดตัวในแท็บ <code style="color:#8dd6ff;background:#0d1117;padding:1px 6px;border-radius:4px;">AI Predictor</code>
        </div>
        """,
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("จำนวนเกมในกลุ่มที่เลือก", f"{len(filtered):,}")
    k2.metric(
        "อัตรา Very Positive (>=80%)",
        f"{vp_pct:.1f}%",
        delta=f"{vp_pct - overall_vp_pct:+.1f} pp vs ตลาดรวม",
    )
    k3.metric(
        "ราคามัธยฐาน (THB)",
        f"฿{median_price_thb:,.0f}",
        delta=f"≈ ${median_price_usd:.2f} USD",
        delta_color="off",
    )
    k4.metric("เวลาเล่นมัธยฐาน", f"{median_play_hrs:.1f} ชม.")

    st.markdown("<div style='height:0.9rem'></div>", unsafe_allow_html=True)
    c1, c2 = st.columns([1.35, 1])

    with c1:
        st.markdown('<div class="gh-panel-label">TREND · RELEASE VOLUME & SATISFACTION</div>', unsafe_allow_html=True)
        st.subheader("แนวโน้มการเปิดตัวเกมรายปี และอัตราความพึงพอใจ")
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
            name="เกมเสียเงิน (Paid)",
            marker_color="#4493f8",
            hovertemplate="<b>ปี %{x}</b><br>เกมเสียเงิน: %{y:,} เกม<extra></extra>",
        )
        fig_trend.add_bar(
            x=yearly["release_year"],
            y=yearly["free_games"],
            name="เกมฟรี (Free-to-Play)",
            marker_color="#2e374a",
            marker_line=dict(color="#484f58", width=1),
            hovertemplate="<b>ปี %{x}</b><br>เกมฟรี: %{y:,} เกม<extra></extra>",
        )
        fig_trend.add_trace(
            go.Scatter(
                x=yearly["release_year"],
                y=yearly["vp_rate"],
                name="อัตรา Very Positive (%)",
                yaxis="y2",
                mode="lines+markers",
                line=dict(color="#5fed83", width=2.5),
                marker=dict(size=7, color="#5fed83", line=dict(width=1.5, color="#0d1117")),
                hovertemplate="<b>ปี %{x}</b><br>Very Positive: %{y:.1f}%<extra></extra>",
            )
        )
        fig_trend.add_annotation(
            x=peak_yr["release_year"],
            y=peak_yr["total_games"],
            text=f"Peak {int(peak_yr['release_year'])} ({int(peak_yr['total_games']):,})",
            showarrow=True,
            arrowhead=2,
            arrowcolor="#8dd6ff",
            ax=-45,
            ay=-32,
            bgcolor="#010409",
            bordercolor="#8dd6ff",
            borderwidth=1,
            font=dict(color="#8dd6ff", size=11, family="ui-monospace, monospace"),
        )
        fig_trend.update_layout(
            **GH_PLOT_LAYOUT,
            barmode="stack",
            xaxis=dict(**GH_AXIS_STYLE, dtick=1, title="ปีที่วางจำหน่าย", showgrid=False),
            yaxis=dict(**GH_AXIS_STYLE, title="จำนวนเกม"),
            yaxis2=dict(
                title="Very Positive (%)",
                overlaying="y",
                side="right",
                range=[0, 100],
                dtick=20,
                showgrid=False,
                tickfont=dict(color="#5fed83", size=11),
                title_font=dict(color="#5fed83", size=11),
            ),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(color="#9198a1", size=11)),
            height=420,
            margin=dict(l=20, r=20, t=42, b=25),
        )
        st.plotly_chart(fig_trend, use_container_width=True)

    with c2:
        st.markdown('<div class="gh-panel-label">COMPOSITION · MARKET SHARE (THB)</div>', unsafe_allow_html=True)
        st.subheader("สัดส่วนตลาดตามช่วงราคา (บาท)")
        comp_df = (
            filtered["price_tier_thb"].value_counts().reindex(TIER_ORDER_THB).dropna().reset_index()
        )
        comp_df.columns = ["ช่วงราคา", "จำนวนเกม"]
        fig_donut = px.pie(
            comp_df,
            names="ช่วงราคา",
            values="จำนวนเกม",
            hole=0.60,
            color_discrete_sequence=["#2e374a", "#4493f8", "#8dd6ff", "#5fed83", "#7873cb"],
        )
        fig_donut.update_traces(
            textposition="outside",
            textinfo="percent",
            marker=dict(line=dict(color="#151a22", width=2)),
            textfont=dict(color="#f0f6fc", size=11, family="ui-monospace, monospace"),
            hovertemplate="<b>%{label}</b><br>จำนวนเกม: %{value:,} เกม<br>สัดส่วน: %{percent}<extra></extra>",
        )
        fig_donut.add_annotation(
            text=f"<b>{len(filtered):,}</b><br><span style='font-size:11px;color:#9198a1'>เกมทั้งหมด</span>",
            x=0.5,
            y=0.5,
            font=dict(size=18, color="#ffffff", family="Mona Sans, Noto Sans Thai, sans-serif"),
            showarrow=False,
        )
        fig_donut.update_layout(
            **GH_PLOT_LAYOUT,
            legend=dict(orientation="h", yanchor="top", y=-0.04, xanchor="center", x=0.5, font=dict(color="#9198a1", size=11)),
            height=420,
            margin=dict(l=15, r=15, t=20, b=60),
        )
        st.plotly_chart(fig_donut, use_container_width=True)

    st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
    st.markdown('<div class="gh-panel-label">COMPARISON · VERY POSITIVE RATE BY PRICE TIER</div>', unsafe_allow_html=True)
    st.subheader("เปรียบเทียบอัตรา Very Positive แยกตามช่วงราคา (บาท)")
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
            textfont=dict(color="#f0f6fc", family="ui-monospace, monospace", size=11),
            customdata=tier_df["game_count"],
            hovertemplate="<b>%{x}</b><br>Very Positive: %{y:.1f}%<br>จำนวนเกม: %{customdata:,} เกม<extra></extra>",
        )
    )
    fig_tier.add_hline(
        y=vp_pct,
        line_dash="dash",
        line_color="#ff7b72",
        annotation_text=f"Avg {vp_pct:.1f}%",
        annotation_position="top right",
        annotation_font=dict(color="#ff7b72", family="ui-monospace, monospace", size=11),
    )
    fig_tier.update_layout(
        **GH_PLOT_LAYOUT,
        xaxis=dict(**GH_AXIS_STYLE, title="ช่วงราคาเกม (THB)", showgrid=False),
        yaxis=dict(**GH_AXIS_STYLE, title="อัตรา Very Positive (%)", range=[0, 102]),
        height=360,
        margin=dict(l=20, r=20, t=30, b=25),
    )
    st.plotly_chart(fig_tier, use_container_width=True)

# ===================== TAB 2: GENRE & FEATURE STRATEGY ======================
with tab2:
    st.markdown('<div class="gh-panel-label">RELATIONSHIP · GENRE OPPORTUNITY MATRIX</div>', unsafe_allow_html=True)
    st.subheader("Genre Opportunity Matrix: ปริมาณคู่แข่ง เทียบอัตราความพึงพอใจ")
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
                        "ราคามัธยฐาน (บาท)": sub["price_thb"].median(),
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
            color="ราคามัธยฐาน (บาท)",
            text="Genre",
            size_max=46,
            color_continuous_scale=[[0.0, "#2e374a"], [0.5, "#4493f8"], [1.0, "#8dd6ff"]],
            labels={"Game Count": "จำนวนเกมในตลาด (คู่แข่ง)", "Very Positive Rate (%)": "อัตรา Very Positive (%)"},
        )
        fig_g.update_traces(
            textposition="top center",
            textfont=dict(color="#f0f6fc", size=11),
            marker=dict(line=dict(width=1.2, color="#0d1117")),
            hovertemplate=(
                "<b>%{text}</b><br>"
                "จำนวนเกมในตลาด: %{x:,} เกม<br>"
                "Very Positive: %{y:.1f}%<br>"
                "ราคามัธยฐาน: ฿%{marker.color:,.0f}<extra></extra>"
            ),
        )
        fig_g.add_hline(
            y=vp_pct,
            line_dash="dash",
            line_color="#ff7b72",
            annotation_text=f"Avg {vp_pct:.1f}%",
            annotation_font=dict(color="#ff7b72", family="ui-monospace, monospace", size=11),
        )
        fig_g.add_annotation(
            x=best_g["Game Count"],
            y=best_g["Very Positive Rate (%)"],
            text=f"Top: {best_g['Genre']} ({best_g['Very Positive Rate (%)']:.1f}%)",
            showarrow=True,
            arrowhead=2,
            arrowcolor="#5fed83",
            ax=55,
            ay=-32,
            bgcolor="#010409",
            bordercolor="#5fed83",
            borderwidth=1,
            font=dict(color="#5fed83", size=11, family="ui-monospace, monospace"),
        )
        fig_g.update_layout(
            **GH_PLOT_LAYOUT,
            xaxis=dict(**GH_AXIS_STYLE),
            yaxis=dict(**GH_AXIS_STYLE),
            coloraxis_colorbar=dict(
                title=dict(text="บาท", font=dict(color="#9198a1")),
                tickfont=dict(color="#9198a1"),
            ),
            height=470,
            margin=dict(l=20, r=20, t=25, b=20),
        )
        st.plotly_chart(fig_g, use_container_width=True)

    st.markdown("<div style='height:0.8rem'></div>", unsafe_allow_html=True)
    f1, f2 = st.columns(2)

    with f1:
        st.markdown('<div class="gh-panel-label">FEATURE IMPACT · PERCENTAGE POINT LIFT</div>', unsafe_allow_html=True)
        st.subheader("ผลกระทบของฟีเจอร์ Steam ต่ออัตรา Very Positive")
        feature_map = {
            "Steam Cloud": "has_steam_cloud",
            "Achievements": "has_achievements",
            "Has DLC": "has_dlc",
            "Mac Support": "mac",
            "Linux Support": "linux",
            "Steam Workshop": "has_workshop",
            "Controller Support": "has_controller",
            "รองรับภาษาไทย": "has_thai_support",
            "เสียงพากย์ (Full Audio)": "has_full_audio",
            "Co-op Mode": "is_coop",
            "Multiplayer Mode": "is_multiplayer",
        }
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
                    textfont=dict(color="#f0f6fc", family="ui-monospace, monospace", size=10.5),
                    hovertemplate="<b>%{y}</b><br>Lift: %{x:+.2f} pp<extra></extra>",
                )
            )
            fig_lift.add_vline(x=0, line_color="#484f58", line_width=1.2)
            fig_lift.update_layout(
                **GH_PLOT_LAYOUT,
                xaxis=dict(**GH_AXIS_STYLE, title="Lift (percentage points)"),
                yaxis=dict(**GH_AXIS_STYLE, showgrid=False),
                height=420,
                margin=dict(l=10, r=45, t=15, b=25),
            )
            st.plotly_chart(fig_lift, use_container_width=True)

    with f2:
        st.markdown('<div class="gh-panel-label">DISTRIBUTION · POSITIVE RATE & OUTLIERS</div>', unsafe_allow_html=True)
        st.subheader("การกระจายอัตรารีวิวและ Outliers แยกตามช่วงราคา")
        box_df = filtered.copy()
        box_df["positive_pct"] = box_df["positive_rate"] * 100
        fig_box = px.box(
            box_df,
            x="price_tier_thb",
            y="positive_pct",
            category_orders={"price_tier_thb": TIER_ORDER_THB},
            color="price_tier_thb",
            color_discrete_sequence=["#2e374a", "#4493f8", "#8dd6ff", "#5fed83", "#7873cb"],
            labels={"price_tier_thb": "ช่วงราคา (บาท)", "positive_pct": "อัตรารีวิวเชิงบวก (%)"},
        )
        fig_box.add_hline(
            y=80,
            line_dash="dash",
            line_color="#5fed83",
            annotation_text="Threshold 80%",
            annotation_font=dict(color="#5fed83", family="ui-monospace, monospace", size=11),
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
    st.markdown('<div class="gh-panel-label">CLASSIFICATION INFERENCE · ZERO DATA LEAKAGE (39 PRE-LAUNCH FEATURES)</div>', unsafe_allow_html=True)
    st.subheader(f"ระบบจำลองและทำนายโอกาสความสำเร็จของเกมใหม่ ({model_name})")
    st.caption(
        f"กรอกราคาขายเป็นเงินบาทไทย (฿ THB) และเลือกคุณลักษณะก่อนเปิดตัว ระบบจะแปลงเป็น USD (฿{fx_rate:.2f}/USD) "
        "เพื่อประเมินความน่าจะเป็นของระดับ Very Positive (>= 80%)"
    )

    left_col, right_col = st.columns([1.25, 1])

    with left_col:
        with st.form("game_predictor_form"):
            p_col1, p_col2, p_col3 = st.columns(3)
            in_price_thb = p_col1.number_input(
                "ราคาขายที่วางแผน (บาท)",
                min_value=0,
                max_value=5000,
                value=399,
                step=50,
            )
            in_year = p_col2.number_input("ปีที่วางจำหน่าย", min_value=2015, max_value=2027, value=2025, step=1)
            in_month = p_col3.selectbox("เดือนที่วางจำหน่าย", options=list(range(1, 13)), index=9)

            in_genres = st.multiselect(
                "แนวเกม (Genres)",
                options=TOP_GENRES,
                default=["Indie", "RPG"],
            )

            l_col1, l_col2, l_col3 = st.columns(3)
            in_langs = l_col1.slider("จำนวนภาษาที่รองรับ", 1, 30, 8)
            in_audio = l_col2.slider("จำนวนภาษาเสียงพากย์", 0, 15, 1)
            in_achievements = l_col3.number_input("จำนวน Achievements", min_value=0, max_value=500, value=30, step=5)

            d_col1, d_col2, d_col3 = st.columns(3)
            in_dlc = d_col1.number_input("จำนวน DLC", min_value=0, max_value=50, value=1, step=1)
            in_age = d_col2.selectbox("อายุขั้นต่ำ (Required Age)", options=[0, 12, 16, 18], index=0)
            in_desc_words = d_col3.slider("ความยาวคำอธิบายหน้าร้าน (คำ)", 30, 800, 280)

            st.markdown("<div class='gh-panel-label' style='margin-top:0.4rem'>PLATFORMS & STEAM FEATURES</div>", unsafe_allow_html=True)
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
            in_thai = fc12.checkbox("รองรับภาษาไทย", value=True)

            st.form_submit_button("คำนวณโอกาสความสำเร็จ", use_container_width=True, type="primary")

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
            f'<div class="gh-verdict-pass"><span class="gh-accent-dot"></span>&nbsp; <strong>ผลการทำนาย: มีแนวโน้มได้ระดับ Very Positive</strong> (ความน่าจะเป็น {prob_vp:.1f}%)</div>'
            if pred_class == 1
            else f'<div class="gh-verdict-warn"><strong>ผลการทำนาย: มีความเสี่ยงได้คะแนนต่ำกว่า 80%</strong> (โอกาส Very Positive {prob_vp:.1f}%)</div>'
        )
        # Single scoped Copilot-style purple-indigo radial atmospheric (github.design.md)
        st.markdown(
            f"""
            <div class="gh-copilot-glow">
                <div class="gh-copilot-header">
                    <span class="gh-copilot-title">AI PREDICTION OUTPUT · {model_name.upper()}</span>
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
                number={"suffix": "%", "font": {"size": 42, "family": "ui-monospace, monospace", "color": "#ffffff"}},
                title={"text": "ความน่าจะเป็น Very Positive (>=80%)", "font": {"size": 13, "color": "#9198a1"}},
                gauge={
                    "axis": {"range": [0, 100], "tickcolor": "#484f58", "tickfont": {"color": "#9198a1"}},
                    "bar": {"color": "#8dd6ff"},
                    "bgcolor": "#0d1117",
                    "bordercolor": "#24292f",
                    "steps": [
                        {"range": [0, 45], "color": "rgba(255, 123, 114, 0.20)"},
                        {"range": [45, 70], "color": "rgba(68, 147, 248, 0.18)"},
                        {"range": [70, 100], "color": "rgba(95, 237, 131, 0.20)"},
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
            height=265,
            margin=dict(l=20, r=20, t=48, b=10),
        )
        st.plotly_chart(fig_gauge, use_container_width=True)

        tips = []
        if not in_cloud:
            tips.append("เพิ่ม <strong>Steam Cloud</strong> (+15.8 pp Lift สูงสุดในข้อมูลจริง)")
        if in_achievements == 0:
            tips.append("เพิ่ม <strong>Steam Achievements</strong> (+11.9 pp Lift)")
        if not in_controller:
            tips.append("เพิ่ม <strong>Controller Support</strong> (+8.5 pp Lift) เพื่อรองรับจอยและ Steam Deck")
        if not in_workshop:
            tips.append("พิจารณาเปิด <strong>Steam Workshop</strong> (+9.0 pp Lift) หากแนวเกมรองรับ Mod")
        if in_price_thb == 0 or in_price_thb > int(round(30 * fx_rate)):
            tips.append(f"พิจารณาช่วงราคา Sweet Spot <strong>฿{int(round(5*fx_rate)):,}–฿{int(round(14.99*fx_rate)):,}</strong> (Very Positive เฉลี่ย 63.3%)")
        if in_langs < 8:
            tips.append("เพิ่มการรองรับภาษา (Localization) โดยเฉพาะกลุ่ม 16+ ภาษา (Very Positive 63.1%)")

        if tips:
            items_html = "".join([f"<li>{t}</li>" for t in tips[:4]])
            st.markdown(
                f"""
                <div class="gh-tips-box">
                    <div class="gh-panel-label">DECISION SUPPORT RECOMMENDATIONS</div>
                    <ul>{items_html}</ul>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="gh-tips-box">
                    <div class="gh-panel-label">DECISION SUPPORT</div>
                    สเปกและช่วงราคาของเกมอยู่ในเกณฑ์ที่สมดุลและครอบคลุมฟีเจอร์ QoL หลักครบถ้วนแล้ว
                </div>
                """,
                unsafe_allow_html=True,
            )

    if metadata is not None:
        st.markdown("<div style='height:1.1rem'></div>", unsafe_allow_html=True)
        st.markdown('<div class="gh-panel-label">EVALUATION METRICS · STRATIFIED 80/20 TEST SET (5,477 GAMES)</div>', unsafe_allow_html=True)
        st.subheader("ประสิทธิภาพของแบบจำลอง (Performance Evaluation)")
        m = metadata.get("metrics", {})
        mc1, mc2, mc3, mc4, mc5, mc6 = st.columns(6)
        mc1.metric("Accuracy", f"{m.get('accuracy', 0)*100:.1f}%")
        mc2.metric("Precision", f"{m.get('precision', 0)*100:.1f}%")
        mc3.metric("Recall", f"{m.get('recall', 0)*100:.1f}%")
        mc4.metric("F1-Score", f"{m.get('f1_score', 0)*100:.1f}%")
        mc5.metric("ROC-AUC", f"{m.get('roc_auc', 0):.3f}")
        mc6.metric("PR-AUC", f"{m.get('pr_auc', 0):.3f}")

        st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
        ev1, ev2 = st.columns([1.2, 1])
        with ev1:
            if "all_models_comparison" in metadata:
                st.markdown('<div class="gh-panel-label">BENCHMARK · 4 CLASSIFICATION MODELS</div>', unsafe_allow_html=True)
                st.dataframe(pd.DataFrame(metadata["all_models_comparison"]), use_container_width=True, hide_index=True)
        with ev2:
            if "top_features" in metadata:
                st.markdown('<div class="gh-panel-label">EXPLAINABILITY · TOP 10 FEATURES (XGBOOST)</div>', unsafe_allow_html=True)
                df_fi = pd.DataFrame(metadata["top_features"]).head(10).sort_values("Importance", ascending=True)
                fig_fi = go.Figure(
                    go.Bar(
                        x=df_fi["Importance"],
                        y=df_fi["Feature"],
                        orientation="h",
                        marker_color="#8dd6ff",
                        hovertemplate="<b>%{y}</b><br>Importance: %{x:.4f}<extra></extra>",
                    )
                )
                fig_fi.update_layout(
                    **GH_PLOT_LAYOUT,
                    xaxis=dict(**GH_AXIS_STYLE, title="Importance Score"),
                    yaxis={
                        **GH_AXIS_STYLE,
                        "showgrid": False,
                        "tickfont": dict(color="#f0f6fc", family="ui-monospace, monospace", size=11),
                    },
                    height=330,
                    margin=dict(l=10, r=15, t=12, b=20),
                )
                st.plotly_chart(fig_fi, use_container_width=True)

# ========================== TAB 4: DATASET EXPLORER =========================
with tab4:
    st.markdown('<div class="gh-panel-label">WORKFLOW TABLE · INTERACTIVE QUERY & EXPORT</div>', unsafe_allow_html=True)
    st.subheader("สำรวจและค้นหาข้อมูลเกมในชุดข้อมูล (ราคาบาทไทย)")
    search_col, sort_col = st.columns([2, 1])
    query = search_col.text_input("ค้นหาชื่อเกม", placeholder="พิมพ์ชื่อเกม เช่น Hollow Knight, Stardew, Hades, Elden Ring")
    sort_options = {
        "จำนวนรีวิวรวม (มาก -> น้อย)": "total_reviews",
        "อัตรารีวิวเชิงบวก % (มาก -> น้อย)": "positive_rate",
        "ราคาบาท (มาก -> น้อย)": "price_thb",
        "ยอดผู้ครอบครองประเมิน": "mid_owners",
        "ปีที่วางจำหน่าย (ใหม่ -> เก่า)": "release_year",
    }
    sort_label = sort_col.selectbox("เรียงลำดับตาม", options=list(sort_options.keys()), index=0)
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

    rename_th = {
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
    view_th = view_df.rename(columns=rename_th)

    st.dataframe(
        view_th.head(500),
        use_container_width=True,
        hide_index=True,
        column_config={
            "ราคา (บาท)": st.column_config.NumberColumn(format="฿%d"),
            "รีวิวบวก (%)": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f%%"),
            "จำนวนรีวิว": st.column_config.NumberColumn(format="%d"),
            "ผู้เล่นประเมิน": st.column_config.NumberColumn(format="%d"),
        },
    )

    csv_bytes = view_th.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        label="ดาวน์โหลดข้อมูลที่กรองแล้ว (.csv)",
        data=csv_bytes,
        file_name="steam_games_filtered_thb.csv",
        mime="text/csv",
    )

# ---------------------------------------------------------------------------
# Bottom Pure-Black Footer Band (#000000 canvas-pure, 0px radius)
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="gh-footer-band">
        <div>
            Mini Project 1: Data Visualization and Analytics · 2569-2 คคพ.68-1 Selected Topics in Computer Software<br>
            จัดทำโดย นายวงศ์รพี ศิริวารินทร์ (056860405034-0) · สาขาวิชาวิศวกรรมคอมพิวเตอร์ คณะวิศวกรรมศาสตร์ มทร.พระนคร
        </div>
        <div style="display:flex; gap:1.25rem;">
            <a href="https://huggingface.co/datasets/FronkonGames/steam-games-dataset" target="_blank">FronkonGames Dataset</a>
            <a href="https://github.com/wongrapee-s-hash/steam-game-analytics" target="_blank">GitHub Repository</a>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)
