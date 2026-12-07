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
    page_title="Steam Games Analytics (THB) & AI Predictor",
    page_icon="🎮",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Modern Thai UI Styling (Prompt Font + Teal Theme + Card Shadows)
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Prompt:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"], .stApp {
        font-family: 'Prompt', -apple-system, BlinkMacSystemFont, sans-serif !important;
        background-color: #f6faf9;
        color: #102a27;
    }

    /* Fix top clipping & center wide container cleanly */
    .block-container {
        padding-top: 2.4rem !important;
        padding-bottom: 2.5rem !important;
        max-width: 1400px;
    }

    /* Sidebar polish */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #ffffff 0%, #eef7f5 100%);
        border-right: 1px solid #d7eae6;
    }
    section[data-testid="stSidebar"] .stSlider [data-baseweb="slider"] div[role="slider"] {
        background-color: #1f6f78 !important;
        border-color: #1f6f78 !important;
    }

    /* Hero Header Banner */
    .hero-banner {
        background: linear-gradient(135deg, #0d3b35 0%, #1a666f 55%, #2a9d8f 100%);
        padding: 1.7rem 2rem;
        border-radius: 16px;
        color: #ffffff;
        box-shadow: 0 10px 26px rgba(15, 61, 54, 0.16);
        margin-bottom: 1.25rem;
        position: relative;
        overflow: hidden;
    }
    .hero-banner h1 {
        margin: 0;
        font-size: 1.85rem;
        font-weight: 700;
        letter-spacing: -0.01em;
        color: #ffffff !important;
        line-height: 1.3;
    }
    .hero-banner p {
        margin: 0.45rem 0 0.85rem 0;
        font-size: 0.96rem;
        color: rgba(255, 255, 255, 0.92);
        font-weight: 300;
    }
    .hero-badges {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
    }
    .hero-badge {
        background: rgba(255, 255, 255, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.28);
        backdrop-filter: blur(6px);
        color: #ffffff;
        padding: 0.28rem 0.78rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 500;
    }

    /* Segmented Pill Tabs (override default red underline) */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
        background-color: #e9f4f2;
        padding: 0.35rem;
        border-radius: 12px;
        margin-bottom: 1rem;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 9px !important;
        padding: 0.55rem 1.05rem !important;
        font-weight: 500 !important;
        color: #1f4f4a !important;
        border: none !important;
    }
    .stTabs [aria-selected="true"] {
        background-color: #1f6f78 !important;
        color: #ffffff !important;
        box-shadow: 0 3px 10px rgba(31, 111, 120, 0.25);
    }
    .stTabs [data-baseweb="tab-highlight"] {
        display: none !important;
    }

    /* Storytelling Strip */
    .story-banner {
        background: #ffffff;
        border: 1px solid #d5ebe7;
        border-left: 5px solid #1f6f78;
        padding: 0.95rem 1.25rem;
        border-radius: 12px;
        margin-bottom: 1.1rem;
        box-shadow: 0 2px 10px rgba(16, 42, 39, 0.04);
        font-size: 0.92rem;
        line-height: 1.6;
    }
    .story-tag {
        display: inline-block;
        background: #e6f5f2;
        color: #165a54;
        font-weight: 600;
        padding: 0.08rem 0.48rem;
        border-radius: 6px;
        font-size: 0.82rem;
    }

    /* Metric KPI Cards */
    div[data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #dceee9;
        border-top: 4px solid #2a9d8f;
        padding: 1rem 1.2rem;
        border-radius: 14px;
        box-shadow: 0 4px 14px rgba(16, 42, 39, 0.05);
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    div[data-testid="stMetric"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 20px rgba(16, 42, 39, 0.09);
    }
    div[data-testid="stMetricLabel"] {
        color: #476b66 !important;
        font-weight: 500 !important;
        font-size: 0.88rem !important;
    }
    div[data-testid="stMetricValue"] {
        color: #0f3d36 !important;
        font-weight: 700 !important;
    }

    /* Primary Button Teal Override */
    button[kind="primary"] {
        background: linear-gradient(135deg, #1f6f78 0%, #2a9d8f 100%) !important;
        border: none !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        padding: 0.6rem 1.2rem !important;
        box-shadow: 0 4px 12px rgba(31, 111, 120, 0.25);
    }
    button[kind="primary"]:hover {
        filter: brightness(1.06);
    }

    /* Author Badge in Sidebar */
    .author-card {
        background: #ffffff;
        border: 1px solid #d5ebe7;
        border-radius: 12px;
        padding: 0.85rem 0.95rem;
        font-size: 0.8rem;
        color: #2c4a46;
        line-height: 1.55;
        margin-top: 0.5rem;
    }
    .author-card strong {
        color: #0f3d36;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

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

PLOT_FONT = dict(family="Prompt, sans-serif", color="#102a27")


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

st.sidebar.markdown("## ⚙️ ตัวกรองและตั้งค่า")

if data_path is None:
    st.warning(
        "ยังไม่พบไฟล์ `data/steam_games_cleaned.csv` ในโปรเจกต์ กรุณาอัปโหลดไฟล์ด้านล่างเพื่อเริ่มใช้งานแดชบอร์ด"
    )
    uploaded_csv = st.file_uploader("อัปโหลดไฟล์ steam_games_cleaned.csv", type=["csv"])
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
# Sidebar Controls (Currency in THB + Filters)
# ---------------------------------------------------------------------------
fx_rate = st.sidebar.number_input(
    "💱 อัตราแลกเปลี่ยน (บาท / 1 USD)",
    min_value=25.0,
    max_value=45.0,
    value=34.0,
    step=0.5,
    help="ใช้แปลงราคาจาก USD ในชุดข้อมูล Steam เป็นเงินบาทไทย (THB)",
)

df = df.copy()
df["price_thb"] = (df["price"] * fx_rate).round(0)
tier_map_thb, TIER_ORDER_THB = build_thb_tier_map(fx_rate)
df["price_tier_thb"] = df["price_tier"].map(tier_map_thb).fillna("อื่นๆ")

st.sidebar.markdown("---")

min_yr, max_yr = int(df["release_year"].min()), int(df["release_year"].max())
year_range = st.sidebar.slider(
    "📅 ช่วงปีที่วางจำหน่าย",
    min_value=min_yr,
    max_value=max_yr,
    value=(min_yr, max_yr),
)

max_price_thb = int(np.ceil(df["price_thb"].max() / 100.0) * 100)
price_range_thb = st.sidebar.slider(
    "💰 ช่วงราคาเกม (บาท - THB)",
    min_value=0,
    max_value=max_price_thb,
    value=(0, max_price_thb),
    step=50,
    format="฿%d",
)

selected_genres = st.sidebar.multiselect(
    "🕹️ แนวเกม (Genres)",
    options=TOP_GENRES,
    default=[],
    placeholder="ทุกแนวเกม (เลือกเพื่อกรอง)",
)

platform_filter = st.sidebar.radio(
    "💻 ระบบปฏิบัติการที่รองรับ",
    options=["ทั้งหมด", "รองรับ Mac", "รองรับ Linux", "รองรับครบ 3 ระบบ (Win/Mac/Linux)"],
    index=0,
)

price_type_filter = st.sidebar.radio(
    "🏷️ รูปแบบราคา",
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
    <div class="author-card">
        <strong>📌 สถานะข้อมูล</strong><br>
        แสดงผล <strong>{len(filtered):,}</strong> เกม จากทั้งหมด <strong>{len(df):,}</strong> เกม<br>
        อัตราแลกเปลี่ยน: <strong>1 USD = ฿{fx_rate:.2f}</strong><br><br>
        <strong>👨‍💻 ผู้จัดทำ</strong><br>
        นายวงศ์รพี ศิริวารินทร์ (056860405034-0)<br>
        วิศวกรรมคอมพิวเตอร์ คณะวิศวกรรมศาสตร์ มทร.พระนคร (RMUTP)
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Hero Banner
# ---------------------------------------------------------------------------
roc_badge = (
    f"ROC-AUC {metadata['metrics']['roc_auc']:.3f}"
    if metadata and "metrics" in metadata and "roc_auc" in metadata["metrics"]
    else "AI Classification"
)
st.markdown(
    f"""
    <div class="hero-banner">
        <h1>🎮 Steam Games Market Analytics &amp; AI Success Predictor</h1>
        <p>แดชบอร์ดวิเคราะห์ตลาดเกมบน Steam และระบบทำนายโอกาสได้รีวิวระดับ Very Positive (&ge; 80%) แสดงผลในสกุลเงินบาทไทย (THB)</p>
        <div class="hero-badges">
            <span class="hero-badge">📦 {len(df):,} เกม (2015–2025)</span>
            <span class="hero-badge">💱 ค่าเงินบาทไทย (฿{fx_rate:.0f}/USD)</span>
            <span class="hero-badge">🤖 โมเดล {model_name} ({roc_badge})</span>
            <span class="hero-badge">🎓 Mini Project 1 • RMUTP</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if len(filtered) == 0:
    st.warning("ไม่พบข้อมูลเกมที่ตรงกับเงื่อนไขตัวกรอง กรุณาปรับตัวกรองด้านซ้าย")
    st.stop()

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "📊 ภาพรวมตลาด (Market Overview)",
        "🎯 กลยุทธ์แนวเกมและฟีเจอร์",
        "🤖 ทำนายความสำเร็จเกมด้วย AI",
        "🔎 ค้นหาและดาวน์โหลดข้อมูล",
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
        <div class="story-banner">
            <span class="story-tag">DATA</span> วิเคราะห์ข้อมูล <strong>{len(filtered):,} เกม</strong> &nbsp;&rarr;&nbsp;
            <span class="story-tag">INFORMATION</span> อัตรา Very Positive เฉลี่ย <strong>{vp_pct:.1f}%</strong> | ราคามัธยฐาน <strong>฿{median_price_thb:,.0f}</strong> &nbsp;&rarr;&nbsp;
            <span class="story-tag">INSIGHT</span> ช่วงราคา <strong>{best_tier_label}</strong> ทำผลงานดีที่สุดที่ <strong>{best_tier_val:.1f}%</strong> &nbsp;&rarr;&nbsp;
            <span class="story-tag">DECISION</span> ทดลองปรับสเปกและราคาเกมในแท็บ <em>ทำนายความสำเร็จเกมด้วย AI</em>
        </div>
        """,
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("🎮 จำนวนเกมในกลุ่มที่เลือก", f"{len(filtered):,} เกม")
    k2.metric(
        "⭐ อัตรา Very Positive (>=80%)",
        f"{vp_pct:.1f}%",
        delta=f"{vp_pct - overall_vp_pct:+.1f} pp เทียบตลาดรวม",
    )
    k3.metric(
        "💰 ราคามัธยฐาน (Median Price)",
        f"฿{median_price_thb:,.0f}",
        delta=f"≈ ${median_price_usd:.2f} USD",
        delta_color="off",
    )
    k4.metric("⏱️ เวลาเล่นมัธยฐาน", f"{median_play_hrs:.1f} ชม.")

    st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
    c1, c2 = st.columns([1.35, 1])

    with c1:
        st.subheader("📈 แนวโน้มการเปิดตัวเกมรายปี & อัตราความพึงพอใจ")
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
            marker_color="#1F6F78",
            hovertemplate="<b>ปี %{x}</b><br>เกมเสียเงิน: %{y:,} เกม<extra></extra>",
        )
        fig_trend.add_bar(
            x=yearly["release_year"],
            y=yearly["free_games"],
            name="เกมฟรี (Free-to-Play)",
            marker_color="#93E4C1",
            hovertemplate="<b>ปี %{x}</b><br>เกมฟรี: %{y:,} เกม<extra></extra>",
        )
        fig_trend.add_trace(
            go.Scatter(
                x=yearly["release_year"],
                y=yearly["vp_rate"],
                name="อัตรา Very Positive (%)",
                yaxis="y2",
                mode="lines+markers",
                line=dict(color="#E76F51", width=3),
                marker=dict(size=8, line=dict(width=1.5, color="white")),
                hovertemplate="<b>ปี %{x}</b><br>Very Positive: %{y:.1f}%<extra></extra>",
            )
        )
        fig_trend.add_annotation(
            x=peak_yr["release_year"],
            y=peak_yr["total_games"],
            text=f"สูงสุดปี {int(peak_yr['release_year'])} ({int(peak_yr['total_games']):,} เกม)",
            showarrow=True,
            arrowhead=2,
            ax=-45,
            ay=-35,
            bgcolor="#FFF1F2",
            bordercolor="#D62828",
            font=dict(color="#D62828", size=11, family="Prompt, sans-serif"),
        )
        fig_trend.update_layout(
            barmode="stack",
            font=PLOT_FONT,
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#F8FBFA",
            xaxis=dict(dtick=1, title="ปีที่วางจำหน่าย"),
            yaxis=dict(title="จำนวนเกม", showgrid=True, gridcolor="#E2EEEB"),
            yaxis2=dict(
                title="Very Positive (%)",
                overlaying="y",
                side="right",
                range=[0, 100],
                dtick=20,
                showgrid=False,
            ),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
            height=430,
            margin=dict(l=20, r=20, t=45, b=25),
        )
        st.plotly_chart(fig_trend, use_container_width=True)

    with c2:
        st.subheader("🍩 สัดส่วนตลาดตามช่วงราคา (บาท)")
        comp_df = (
            filtered["price_tier_thb"].value_counts().reindex(TIER_ORDER_THB).dropna().reset_index()
        )
        comp_df.columns = ["ช่วงราคา", "จำนวนเกม"]
        fig_donut = px.pie(
            comp_df,
            names="ช่วงราคา",
            values="จำนวนเกม",
            hole=0.56,
            color_discrete_sequence=["#93E4C1", "#4FBDBA", "#2A9D8F", "#1F6F78", "#0F3D36"],
        )
        fig_donut.update_traces(
            textposition="inside",
            textinfo="percent",
            insidetextfont=dict(color="white", size=12, family="Prompt, sans-serif"),
            hovertemplate="<b>%{label}</b><br>จำนวนเกม: %{value:,} เกม<br>สัดส่วน: %{percent}<extra></extra>",
        )
        fig_donut.add_annotation(
            text=f"<b>{len(filtered):,}</b><br>เกมทั้งหมด",
            x=0.5,
            y=0.5,
            font=dict(size=16, color="#0F3D36", family="Prompt, sans-serif"),
            showarrow=False,
        )
        fig_donut.update_layout(
            font=PLOT_FONT,
            paper_bgcolor="#FFFFFF",
            legend=dict(orientation="h", yanchor="top", y=-0.05, xanchor="center", x=0.5),
            height=430,
            margin=dict(l=15, r=15, t=25, b=55),
        )
        st.plotly_chart(fig_donut, use_container_width=True)

    st.subheader("💵 เปรียบเทียบอัตรา Very Positive ตามช่วงราคา (บาท)")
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
    bar_colors = ["#E76F51" if v == max_vp_tier else "#1F6F78" for v in tier_df["vp_rate"]]

    fig_tier = go.Figure(
        go.Bar(
            x=tier_df["price_tier_thb"],
            y=tier_df["vp_rate"],
            marker_color=bar_colors,
            text=tier_df["vp_rate"].map(lambda v: f"{v:.1f}%"),
            textposition="outside",
            customdata=tier_df["game_count"],
            hovertemplate="<b>%{x}</b><br>Very Positive: %{y:.1f}%<br>จำนวนเกม: %{customdata:,} เกม<extra></extra>",
        )
    )
    fig_tier.add_hline(
        y=vp_pct,
        line_dash="dash",
        line_color="#D62828",
        annotation_text=f"ค่าเฉลี่ยกลุ่มที่เลือก ({vp_pct:.1f}%)",
        annotation_position="top right",
    )
    fig_tier.update_layout(
        font=PLOT_FONT,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FBFA",
        xaxis_title="ช่วงราคาเกม (บาท - THB)",
        yaxis_title="อัตรา Very Positive (%)",
        yaxis=dict(range=[0, 102], showgrid=True, gridcolor="#E2EEEB"),
        height=370,
        margin=dict(l=20, r=20, t=35, b=25),
    )
    st.plotly_chart(fig_tier, use_container_width=True)

# ===================== TAB 2: GENRE & FEATURE STRATEGY ======================
with tab2:
    st.subheader("🎯 Genre Opportunity Matrix: คู่แข่ง vs อัตราความพึงพอใจ (ราคาเฉลี่ยเป็นบาท)")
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
            size_max=48,
            color_continuous_scale="Tealgrn",
            labels={"Game Count": "จำนวนเกมในตลาด (คู่แข่ง)", "Very Positive Rate (%)": "อัตรา Very Positive (%)"},
        )
        fig_g.update_traces(
            textposition="top center",
            marker=dict(line=dict(width=1.5, color="white")),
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
            line_color="#E76F51",
            annotation_text=f"ค่าเฉลี่ย ({vp_pct:.1f}%)",
        )
        fig_g.add_annotation(
            x=best_g["Game Count"],
            y=best_g["Very Positive Rate (%)"],
            text=f"แนวเกมคะแนนสูงสุด: {best_g['Genre']} ({best_g['Very Positive Rate (%)']:.1f}%)",
            showarrow=True,
            arrowhead=2,
            ax=65,
            ay=-35,
            bgcolor="#FFF1F2",
            bordercolor="#D62828",
            font=dict(color="#D62828", size=11, family="Prompt, sans-serif"),
        )
        fig_g.update_layout(
            font=PLOT_FONT,
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#F8FBFA",
            height=480,
            margin=dict(l=20, r=20, t=30, b=20),
        )
        st.plotly_chart(fig_g, use_container_width=True)

    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
    f1, f2 = st.columns(2)

    with f1:
        st.subheader("🚀 ผลกระทบของฟีเจอร์ Steam ต่ออัตรา Very Positive")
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
            lift_colors = ["#2A9D8F" if x >= 0 else "#E76F51" for x in df_lift["Lift (pp)"]]
            fig_lift = go.Figure(
                go.Bar(
                    x=df_lift["Lift (pp)"],
                    y=df_lift["Feature"],
                    orientation="h",
                    marker_color=lift_colors,
                    text=df_lift["Lift (pp)"].map(lambda x: f"{x:+.1f} pp"),
                    textposition="outside",
                    hovertemplate="<b>%{y}</b><br>ผลกระทบ (Lift): %{x:+.2f} percentage points<extra></extra>",
                )
            )
            fig_lift.add_vline(x=0, line_color="#102a27", line_width=1.2)
            fig_lift.update_layout(
                font=PLOT_FONT,
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#F8FBFA",
                xaxis_title="การเปลี่ยนแปลงของอัตรา Very Positive (percentage points)",
                height=420,
                margin=dict(l=10, r=35, t=20, b=25),
            )
            st.plotly_chart(fig_lift, use_container_width=True)

    with f2:
        st.subheader("📦 การกระจายอัตรารีวิวและ Outliers แยกตามช่วงราคา (บาท)")
        box_df = filtered.copy()
        box_df["positive_pct"] = box_df["positive_rate"] * 100
        fig_box = px.box(
            box_df,
            x="price_tier_thb",
            y="positive_pct",
            category_orders={"price_tier_thb": TIER_ORDER_THB},
            color="price_tier_thb",
            color_discrete_sequence=["#93E4C1", "#4FBDBA", "#2A9D8F", "#1F6F78", "#0F3D36"],
            labels={"price_tier_thb": "ช่วงราคา (บาท)", "positive_pct": "อัตรารีวิวเชิงบวก (%)"},
        )
        fig_box.add_hline(y=80, line_dash="dash", line_color="#E76F51", annotation_text="เกณฑ์ 80%")
        fig_box.update_layout(
            font=PLOT_FONT,
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#F8FBFA",
            showlegend=False,
            height=420,
            margin=dict(l=10, r=20, t=20, b=25),
        )
        st.plotly_chart(fig_box, use_container_width=True)

# ======================== TAB 3: AI SUCCESS PREDICTOR =======================
with tab3:
    st.subheader(f"🤖 ระบบจำลองและทำนายโอกาสความสำเร็จของเกมใหม่ ({model_name})")
    st.caption(
        f"ตั้งราคาเป็นเงินบาทไทย (฿ THB) และเลือกฟีเจอร์ที่วางแผนจะพัฒนา ระบบจะแปลงเป็นค่าอ้างอิง (฿{fx_rate:.2f}/USD) "
        "และคำนวณความน่าจะเป็นที่จะได้รีวิวระดับ Very Positive (>= 80%) ด้วย 39 Features ปลอด Data Leakage"
    )

    left_col, right_col = st.columns([1.25, 1])

    with left_col:
        with st.form("game_predictor_form"):
            p_col1, p_col2, p_col3 = st.columns(3)
            in_price_thb = p_col1.number_input(
                "💰 ราคาขายที่วางแผน (บาท)",
                min_value=0,
                max_value=5000,
                value=399,
                step=50,
            )
            in_year = p_col2.number_input("📅 ปีที่วางจำหน่าย", min_value=2015, max_value=2027, value=2025, step=1)
            in_month = p_col3.selectbox("🗓️ เดือนที่วางจำหน่าย", options=list(range(1, 13)), index=9)

            in_genres = st.multiselect(
                "🕹️ เลือกแนวเกม (Genres)",
                options=TOP_GENRES,
                default=["Indie", "RPG"],
            )

            l_col1, l_col2, l_col3 = st.columns(3)
            in_langs = l_col1.slider("🌐 จำนวนภาษาที่รองรับ", 1, 30, 8)
            in_audio = l_col2.slider("🎙️ จำนวนภาษาเสียงพากย์", 0, 15, 1)
            in_achievements = l_col3.number_input("🏆 จำนวน Achievements", min_value=0, max_value=500, value=30, step=5)

            d_col1, d_col2, d_col3 = st.columns(3)
            in_dlc = d_col1.number_input("🧩 จำนวน DLC", min_value=0, max_value=50, value=1, step=1)
            in_age = d_col2.selectbox("🔞 อายุขั้นต่ำ (Required Age)", options=[0, 12, 16, 18], index=0)
            in_desc_words = d_col3.slider("📝 ความยาวคำอธิบายหน้าร้าน (คำ)", 30, 800, 280)

            st.markdown("**💻 ระบบปฏิบัติการ & ฟีเจอร์ Steam**")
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

            st.form_submit_button("🔮 คำนวณโอกาสความสำเร็จด้วย AI", use_container_width=True, type="primary")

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
        st.caption(f"ราคาที่ประเมิน: **฿{in_price_thb:,}** *(≈ ${in_price_usd:.2f} USD)*")
        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=prob_vp,
                number={"suffix": "%", "font": {"size": 44, "family": "Prompt, sans-serif", "color": "#0F3D36"}},
                title={"text": "โอกาสได้รับรีวิว Very Positive (>=80%)", "font": {"size": 15, "family": "Prompt, sans-serif"}},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#1F6F78"},
                    "steps": [
                        {"range": [0, 45], "color": "#FDE2DC"},
                        {"range": [45, 70], "color": "#FFF3CD"},
                        {"range": [70, 100], "color": "#D1F2EB"},
                    ],
                    "threshold": {
                        "line": {"color": "#E76F51", "width": 3},
                        "thickness": 0.75,
                        "value": 50,
                    },
                },
            )
        )
        fig_gauge.update_layout(
            paper_bgcolor="#FFFFFF",
            height=295,
            margin=dict(l=20, r=20, t=55, b=10),
        )
        st.plotly_chart(fig_gauge, use_container_width=True)

        if pred_class == 1:
            st.success(f"**ผลการทำนาย: มีแนวโน้มได้ระดับ Very Positive** (ความมั่นใจ {prob_vp:.1f}%)")
        else:
            st.warning(f"**ผลการทำนาย: มีความเสี่ยงได้คะแนนต่ำกว่า 80%** (โอกาส Very Positive {prob_vp:.1f}%)")

        tips = []
        if not in_cloud:
            tips.append("เพิ่ม **Steam Cloud** (+15.8 pp Lift สูงสุดในข้อมูลจริง)")
        if in_achievements == 0:
            tips.append("เพิ่ม **Steam Achievements** (+11.9 pp Lift)")
        if not in_controller:
            tips.append("เพิ่ม **Controller Support** (+8.5 pp Lift) เพื่อรองรับจอยและ Steam Deck")
        if not in_workshop:
            tips.append("พิจารณาเปิด **Steam Workshop** (+9.0 pp Lift) หากเกมรองรับ Mod")
        if in_price_thb == 0 or in_price_thb > int(round(30 * fx_rate)):
            tips.append(f"พิจารณาช่วงราคา Sweet Spot **฿{int(round(5*fx_rate)):,}–฿{int(round(14.99*fx_rate)):,}** (Very Positive เฉลี่ย 63.3%)")
        if in_langs < 8:
            tips.append("เพิ่มการรองรับภาษา (Localization) โดยเฉพาะกลุ่ม 16+ ภาษาที่มีอัตรา Very Positive 63.1%")

        if tips:
            st.markdown("**💡 ข้อเสนอแนะเชิงกลยุทธ์ (Decision Support):**")
            for t in tips[:4]:
                st.markdown(f"- {t}")
        else:
            st.info("สเปกและช่วงราคาของเกมอยู่ในเกณฑ์ที่เหมาะสมมากแล้ว!")

    if metadata is not None:
        st.markdown("---")
        st.subheader("📈 ประสิทธิภาพของแบบจำลอง (Performance Evaluation)")
        m = metadata.get("metrics", {})
        mc1, mc2, mc3, mc4, mc5, mc6 = st.columns(6)
        mc1.metric("Accuracy", f"{m.get('accuracy', 0)*100:.1f}%")
        mc2.metric("Precision", f"{m.get('precision', 0)*100:.1f}%")
        mc3.metric("Recall", f"{m.get('recall', 0)*100:.1f}%")
        mc4.metric("F1-Score", f"{m.get('f1_score', 0)*100:.1f}%")
        mc5.metric("ROC-AUC", f"{m.get('roc_auc', 0):.3f}")
        mc6.metric("PR-AUC", f"{m.get('pr_auc', 0):.3f}")

        ev1, ev2 = st.columns([1.2, 1])
        with ev1:
            if "all_models_comparison" in metadata:
                st.markdown("**ตารางเปรียบเทียบ 4 โมเดล (Test Set 5,477 เกม)**")
                st.dataframe(pd.DataFrame(metadata["all_models_comparison"]), use_container_width=True, hide_index=True)
        with ev2:
            if "top_features" in metadata:
                st.markdown("**Top 10 Features ที่มีอิทธิพลสูงสุด (XGBoost)**")
                df_fi = pd.DataFrame(metadata["top_features"]).head(10).sort_values("Importance", ascending=True)
                fig_fi = px.bar(
                    df_fi,
                    x="Importance",
                    y="Feature",
                    orientation="h",
                    color="Importance",
                    color_continuous_scale="Teal",
                )
                fig_fi.update_layout(
                    font=PLOT_FONT,
                    paper_bgcolor="#FFFFFF",
                    plot_bgcolor="#F8FBFA",
                    coloraxis_showscale=False,
                    height=330,
                    margin=dict(l=10, r=10, t=10, b=10),
                )
                st.plotly_chart(fig_fi, use_container_width=True)

# ========================== TAB 4: DATASET EXPLORER =========================
with tab4:
    st.subheader("🔎 สำรวจและค้นหาข้อมูลเกมในชุดข้อมูล (ราคาแสดงเป็นบาทไทย)")
    search_col, sort_col = st.columns([2, 1])
    query = search_col.text_input("ค้นหาชื่อเกม (เช่น Hollow Knight, Stardew, Hades, Elden Ring)")
    sort_options = {
        "จำนวนรีวิวรวม (มาก → น้อย)": "total_reviews",
        "อัตรารีวิวเชิงบวก % (มาก → น้อย)": "positive_rate",
        "ราคาบาท (มาก → น้อย)": "price_thb",
        "ยอดผู้ครอบครองประเมิน": "mid_owners",
        "ปีที่วางจำหน่าย (ใหม่ → เก่า)": "release_year",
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
        label="⬇️ ดาวน์โหลดข้อมูลที่กรองแล้ว (.csv)",
        data=csv_bytes,
        file_name="steam_games_filtered_thb.csv",
        mime="text/csv",
    )
