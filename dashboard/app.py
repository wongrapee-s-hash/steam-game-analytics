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
# Page Configuration & Styling (RMUTP Teal/Emerald Theme — Chapter 3.1)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Steam Games Market Analytics & AI Predictor",
    page_icon="🎮",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main-header {
        background: linear-gradient(135deg, #164e45 0%, #2a9d8f 100%);
        padding: 1.4rem 1.8rem;
        border-radius: 12px;
        color: white;
        margin-bottom: 1rem;
    }
    .main-header h1 {
        margin: 0;
        font-size: 1.85rem;
        color: white;
    }
    .main-header p {
        margin: 0.35rem 0 0 0;
        font-size: 0.96rem;
        opacity: 0.92;
    }
    .story-banner {
        background-color: #f4faf8;
        border-left: 5px solid #1f6f78;
        padding: 0.75rem 1.1rem;
        border-radius: 8px;
        margin-bottom: 1rem;
        font-size: 0.92rem;
    }
    div[data-testid="stMetric"] {
        background-color: #f4faf8;
        border: 1px solid #d5ece7;
        padding: 0.85rem 1rem;
        border-radius: 10px;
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

TIER_ORDER = ["Free", "$0.01-$4.99", "$5-$14.99", "$15-$29.99", "$30+"]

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


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="main-header">
        <h1>🎮 Steam Games Market Analytics & AI Success Predictor</h1>
        <p>Mini Project 1: Data Visualization and Analytics | DATA &rarr; INFORMATION &rarr; INSIGHT &rarr; DECISION</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Load Data & Model (with File Upload Fallback)
# ---------------------------------------------------------------------------
data_path = find_existing_path(DATA_CANDIDATES)
model_path = find_existing_path(MODEL_CANDIDATES)
meta_path = find_existing_path(META_CANDIDATES)

st.sidebar.header("⚙️ การตั้งค่าและตัวกรองข้อมูล")

if data_path is None:
    st.warning(
        "ยังไม่พบไฟล์ `data/steam_games_cleaned.csv` ในโปรเจกต์ กรุณารัน Google Colab Notebook "
        "(`notebooks/Steam_Game_Analytics_MiniProject1.ipynb`) เพื่อส่งออกไฟล์ข้อมูล แล้ววางในโฟลเดอร์ `data/` "
        "หรืออัปโหลดไฟล์ด้านล่างเพื่อเริ่มใช้งานแดชบอร์ดทันที"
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
    model_name = metadata.get("best_model_name", "Trained Classification Model")
elif model is not None:
    feature_cols = [c for c in DEFAULT_FEATURE_COLS if c in df.columns]
    model_name = type(model).__name__
else:
    model, feature_cols = train_fallback_model(df)
    model_name = "Random Forest (On-the-fly Fallback)"

# ---------------------------------------------------------------------------
# Sidebar Filters
# ---------------------------------------------------------------------------
min_yr, max_yr = int(df["release_year"].min()), int(df["release_year"].max())
year_range = st.sidebar.slider(
    "ช่วงปีที่วางจำหน่าย (Release Year)",
    min_value=min_yr,
    max_value=max_yr,
    value=(min_yr, max_yr),
)

max_price_val = float(min(100.0, max(10.0, np.ceil(df["price"].max()))))
price_range = st.sidebar.slider(
    "ช่วงราคาเกม (USD)",
    min_value=0.0,
    max_value=max_price_val,
    value=(0.0, max_price_val),
    step=1.0,
)

selected_genres = st.sidebar.multiselect(
    "แนวเกม (Genres)",
    options=TOP_GENRES,
    default=[],
    help="ปล่อยว่างเพื่อแสดงทุกแนวเกม หรือเลือกเฉพาะแนวที่สนใจ",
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
    & (df["price"] >= price_range[0])
    & (df["price"] <= price_range[1])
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

st.sidebar.markdown("---")
st.sidebar.caption(
    f"แสดงผล **{len(filtered):,}** เกม จากทั้งหมด **{len(df):,}** เกม\n\n"
    f"แหล่งข้อมูล: FronkonGames Steam Games Dataset (Hugging Face / Steam Web API)\n\n"
    f"จัดทำโดย: นายวงศ์รพี ศิริวารินทร์ (056860405034-0)\n"
    f"สาขาวิชาวิศวกรรมคอมพิวเตอร์ คณะวิศวกรรมศาสตร์ RMUTP"
)

if len(filtered) == 0:
    st.warning("ไม่พบข้อมูลเกมที่ตรงกับเงื่อนไขตัวกรอง กรุณาปรับตัวกรองด้านซ้าย")
    st.stop()

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "📊 Market Overview (Trend & Composition)",
        "🎯 Genre, Distribution & Feature Strategy",
        "🤖 AI Success Predictor & Evaluation",
        "🔎 Dataset Explorer",
    ]
)

# ========================== TAB 1: MARKET OVERVIEW ==========================
with tab1:
    vp_pct = filtered["is_very_positive"].mean() * 100
    overall_vp_pct = df["is_very_positive"].mean() * 100
    median_price = filtered["price"].median()
    median_play_hrs = filtered["median_playtime_forever"].median() / 60.0

    # DATA -> INFORMATION -> INSIGHT -> DECISION dynamic summary (Chapter 1.1 p.20)
    top_tier_row = (
        filtered.groupby("price_tier")["is_very_positive"].mean().mul(100).sort_values(ascending=False)
    )
    best_tier_label = top_tier_row.index[0] if len(top_tier_row) > 0 else "-"
    best_tier_val = top_tier_row.iloc[0] if len(top_tier_row) > 0 else 0.0

    st.markdown(
        f"""
        <div class="story-banner">
            <strong>กรอบการเล่าเรื่อง (Chapter 1.1):</strong>
            <b>DATA</b> ({len(filtered):,} เกมที่คัดกรอง) &rarr;
            <b>INFORMATION</b> (อัตรา Very Positive เฉลี่ย {vp_pct:.1f}%, ราคามัธยฐาน ${median_price:.2f}) &rarr;
            <b>INSIGHT</b> (ช่วงราคา <u>{best_tier_label}</u> ได้ Very Positive สูงสุดที่ {best_tier_val:.1f}%) &rarr;
            <b>DECISION</b> (ปรับสเปกและทดสอบโอกาสสำเร็จในแท็บ AI Predictor)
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
    k3.metric("ราคามัธยฐาน (Median Price)", f"${median_price:.2f}")
    k4.metric("เวลาเล่นมัธยฐาน (Median Playtime)", f"{median_play_hrs:.1f} ชม.")

    st.markdown("---")
    c1, c2 = st.columns([1.3, 1])

    with c1:
        st.subheader("Trend Chart: แนวโน้มการเปิดตัวเกมรายปี & ความพึงพอใจ")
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
            name="Paid Games",
            marker_color="#1F6F78",
            hovertemplate="<b>ปี %{x}</b><br>Paid Games: %{y:,}<extra></extra>",
        )
        fig_trend.add_bar(
            x=yearly["release_year"],
            y=yearly["free_games"],
            name="Free-to-Play",
            marker_color="#93E4C1",
            hovertemplate="<b>ปี %{x}</b><br>Free-to-Play: %{y:,}<extra></extra>",
        )
        fig_trend.add_trace(
            go.Scatter(
                x=yearly["release_year"],
                y=yearly["vp_rate"],
                name="Very Positive (%)",
                yaxis="y2",
                mode="lines+markers",
                line=dict(color="#E76F51", width=3),
                marker=dict(size=8, line=dict(width=1, color="white")),
                hovertemplate="<b>ปี %{x}</b><br>Very Positive: %{y:.1f}%<extra></extra>",
            )
        )
        fig_trend.add_annotation(
            x=peak_yr["release_year"],
            y=peak_yr["total_games"],
            text=f"Peak: {int(peak_yr['release_year'])} ({int(peak_yr['total_games']):,})",
            showarrow=True,
            arrowhead=2,
            ax=-40,
            ay=-35,
            font=dict(color="#D62828", size=12),
        )
        fig_trend.update_layout(
            barmode="stack",
            plot_bgcolor="#F8FAFC",
            yaxis=dict(title="จำนวนเกม", showgrid=True, gridcolor="#E2E8F0"),
            yaxis2=dict(title="Very Positive (%)", overlaying="y", side="right", range=[0, 100]),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
            height=420,
            margin=dict(l=20, r=20, t=40, b=20),
        )
        st.plotly_chart(fig_trend, use_container_width=True)

    with c2:
        st.subheader("Composition Chart: สัดส่วนตลาดตามช่วงราคา (Donut)")
        comp_df = (
            filtered["price_tier"].value_counts().reindex(TIER_ORDER).dropna().reset_index()
        )
        comp_df.columns = ["Price Tier", "Count"]
        fig_donut = px.pie(
            comp_df,
            names="Price Tier",
            values="Count",
            hole=0.52,
            color_discrete_sequence=["#93E4C1", "#4FBDBA", "#2A9D8F", "#1F6F78", "#164E45"],
        )
        fig_donut.update_traces(
            textposition="outside",
            textinfo="label+percent",
            hovertemplate="<b>%{label}</b><br>จำนวนเกม: %{value:,}<br>สัดส่วน: %{percent}<extra></extra>",
        )
        fig_donut.update_layout(
            showlegend=False,
            height=420,
            margin=dict(l=20, r=20, t=30, b=20),
        )
        st.plotly_chart(fig_donut, use_container_width=True)

    st.subheader("Comparison Chart: อัตรา Very Positive ตามช่วงราคา (เทียบเส้นค่าเฉลี่ย)")
    tier_df = (
        filtered.groupby("price_tier")
        .agg(
            game_count=("app_id", "count"),
            vp_rate=("is_very_positive", lambda x: x.mean() * 100),
        )
        .reindex(TIER_ORDER)
        .dropna()
        .reset_index()
    )
    fig_tier = px.bar(
        tier_df,
        x="price_tier",
        y="vp_rate",
        text=tier_df["vp_rate"].map(lambda v: f"{v:.1f}%"),
        color="vp_rate",
        color_continuous_scale="Teal",
        custom_data=["game_count"],
        labels={"price_tier": "ช่วงราคา (USD)", "vp_rate": "Very Positive Rate (%)"},
    )
    fig_tier.update_traces(
        textposition="outside",
        hovertemplate="<b>%{x}</b><br>Very Positive: %{y:.1f}%<br>จำนวนเกม: %{customdata[0]:,}<extra></extra>",
    )
    fig_tier.add_hline(
        y=vp_pct,
        line_dash="dash",
        line_color="#D62828",
        annotation_text=f"ค่าเฉลี่ย ({vp_pct:.1f}%)",
    )
    fig_tier.update_layout(
        yaxis_range=[0, 105],
        coloraxis_showscale=False,
        plot_bgcolor="#F8FAFC",
        height=360,
        margin=dict(l=20, r=20, t=30, b=20),
    )
    st.plotly_chart(fig_tier, use_container_width=True)

# ===================== TAB 2: GENRE & FEATURE STRATEGY ======================
with tab2:
    st.subheader("Relationship Chart: Genre Opportunity Matrix (คู่แข่ง vs อัตราความพึงพอใจ)")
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
                        "Median Price ($)": sub["price"].median(),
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
            color="Median Price ($)",
            text="Genre",
            size_max=48,
            color_continuous_scale="Tealgrn",
        )
        fig_g.update_traces(
            textposition="top center",
            marker=dict(line=dict(width=1.2, color="white")),
            hovertemplate=(
                "<b>%{text}</b><br>"
                "จำนวนเกม: %{x:,}<br>"
                "Very Positive: %{y:.1f}%<br>"
                "ราคามัธยฐาน: $%{marker.color:.2f}<extra></extra>"
            ),
        )
        fig_g.add_hline(
            y=vp_pct,
            line_dash="dash",
            line_color="#E76F51",
            annotation_text=f"ค่าเฉลี่ยกลุ่มที่เลือก ({vp_pct:.1f}%)",
        )
        fig_g.add_annotation(
            x=best_g["Game Count"],
            y=best_g["Very Positive Rate (%)"],
            text=f"Top Genre: {best_g['Genre']} ({best_g['Very Positive Rate (%)']:.1f}%)",
            showarrow=True,
            arrowhead=2,
            ax=55,
            ay=-35,
            font=dict(color="#D62828", size=12),
        )
        fig_g.update_layout(plot_bgcolor="#F8FAFC", height=470, margin=dict(l=20, r=20, t=30, b=20))
        st.plotly_chart(fig_g, use_container_width=True)

    st.markdown("---")
    f1, f2 = st.columns(2)

    with f1:
        st.subheader("Comparison Chart (Diverging): ผลกระทบของฟีเจอร์ Steam (Lift)")
        feature_map = {
            "Steam Workshop": "has_workshop",
            "Steam Cloud": "has_steam_cloud",
            "Controller Support": "has_controller",
            "Co-op Mode": "is_coop",
            "Full Audio Voice": "has_full_audio",
            "Achievements": "has_achievements",
            "Has DLC": "has_dlc",
            "Mac Support": "mac",
            "Linux Support": "linux",
            "Thai Support": "has_thai_support",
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
            fig_lift = px.bar(
                df_lift,
                x="Lift (pp)",
                y="Feature",
                orientation="h",
                text=df_lift["Lift (pp)"].map(lambda x: f"{x:+.1f} pp"),
                color="Lift (pp)",
                color_continuous_scale="RdYlGn",
                color_continuous_midpoint=0,
            )
            fig_lift.update_traces(
                hovertemplate="<b>%{y}</b><br>Lift: %{x:+.2f} percentage points<extra></extra>"
            )
            fig_lift.update_layout(
                coloraxis_showscale=False, plot_bgcolor="#F8FAFC", height=400, margin=dict(l=10, r=20, t=20, b=20)
            )
            st.plotly_chart(fig_lift, use_container_width=True)

    with f2:
        st.subheader("Distribution Chart: การกระจายอัตรารีวิวและ Outliers (Box Plot)")
        box_df = filtered.copy()
        box_df["positive_pct"] = box_df["positive_rate"] * 100
        fig_box = px.box(
            box_df,
            x="price_tier",
            y="positive_pct",
            category_orders={"price_tier": TIER_ORDER},
            color="price_tier",
            color_discrete_sequence=["#93E4C1", "#4FBDBA", "#2A9D8F", "#1F6F78", "#164E45"],
            labels={"price_tier": "ช่วงราคา (USD)", "positive_pct": "Positive Review Rate (%)"},
        )
        fig_box.add_hline(y=80, line_dash="dash", line_color="#E76F51", annotation_text="เกณฑ์ 80%")
        fig_box.update_layout(
            showlegend=False, plot_bgcolor="#F8FAFC", height=400, margin=dict(l=10, r=20, t=20, b=20)
        )
        st.plotly_chart(fig_box, use_container_width=True)

# ======================== TAB 3: AI SUCCESS PREDICTOR =======================
with tab3:
    st.subheader(f"🤖 ระบบจำลองและทำนายโอกาสความสำเร็จของเกมใหม่ ({model_name})")
    st.caption(
        "ปรับตั้งค่าคุณลักษณะ Pre-launch ของเกม (39 Features ปลอด Data Leakage) เพื่อประเมินโอกาสได้รีวิวระดับ Very Positive (>= 80%)"
    )

    left_col, right_col = st.columns([1.2, 1])

    with left_col:
        with st.form("game_predictor_form"):
            p_col1, p_col2, p_col3 = st.columns(3)
            in_price = p_col1.number_input("ราคาขาย (USD)", min_value=0.0, max_value=100.0, value=14.99, step=1.0)
            in_year = p_col2.number_input("ปีที่วางจำหน่าย", min_value=2015, max_value=2027, value=2025, step=1)
            in_month = p_col3.selectbox("เดือนที่วางจำหน่าย", options=list(range(1, 13)), index=9)

            in_genres = st.multiselect(
                "เลือกแนวเกม (Genres)",
                options=TOP_GENRES,
                default=["Indie", "RPG"],
            )

            l_col1, l_col2, l_col3 = st.columns(3)
            in_langs = l_col1.slider("จำนวนภาษาที่รองรับ", 1, 30, 8)
            in_audio = l_col2.slider("จำนวนภาษาที่มีเสียงพากย์", 0, 15, 1)
            in_achievements = l_col3.number_input("จำนวน Achievements", min_value=0, max_value=500, value=30, step=5)

            d_col1, d_col2, d_col3 = st.columns(3)
            in_dlc = d_col1.number_input("จำนวน DLC ที่วางแผน", min_value=0, max_value=50, value=1, step=1)
            in_age = d_col2.selectbox("Required Age", options=[0, 12, 16, 18], index=0)
            in_desc_words = d_col3.slider("ความยาวคำอธิบายหน้าร้าน (คำ)", 30, 800, 280)

            st.markdown("**ระบบปฏิบัติการ & ฟีเจอร์ Steam**")
            fc1, fc2, fc3 = st.columns(3)
            in_win = fc1.checkbox("Windows", value=True)
            in_mac = fc2.checkbox("macOS", value=True)
            in_linux = fc3.checkbox("Linux", value=False)

            fc4, fc5, fc6 = st.columns(3)
            in_single = fc4.checkbox("Single-player", value=True)
            in_multi = fc5.checkbox("Multiplayer / PvP", value=False)
            in_coop = fc6.checkbox("Co-op", value=True)

            fc7, fc8, fc9 = st.columns(3)
            in_controller = fc7.checkbox("Controller Support", value=True)
            in_workshop = fc8.checkbox("Steam Workshop", value=True)
            in_cloud = fc9.checkbox("Steam Cloud", value=True)

            fc10, fc11, fc12 = st.columns(3)
            in_cards = fc10.checkbox("Trading Cards", value=True)
            in_website = fc11.checkbox("Official Website", value=True)
            in_thai = fc12.checkbox("รองรับภาษาไทย", value=True)

            st.form_submit_button("🔮 ทำนายโอกาสความสำเร็จ", use_container_width=True, type="primary")

    input_row = {col: 0 for col in feature_cols}
    input_row.update(
        {
            "price": float(in_price),
            "is_free": int(in_price == 0.0),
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
        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=prob_vp,
                number={"suffix": "%", "font": {"size": 42}},
                title={"text": "ความน่าจะเป็นที่จะได้ Very Positive (>=80%)"},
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
        fig_gauge.update_layout(height=300, margin=dict(l=20, r=20, t=50, b=10))
        st.plotly_chart(fig_gauge, use_container_width=True)

        if pred_class == 1:
            st.success(f"**ผลการทำนาย: มีแนวโน้มได้ระดับ Very Positive** (ความมั่นใจ {prob_vp:.1f}%)")
        else:
            st.warning(f"**ผลการทำนาย: มีความเสี่ยงได้คะแนนต่ำกว่า 80%** (โอกาส Very Positive {prob_vp:.1f}%)")

        tips = []
        if not in_cloud:
            tips.append("เพิ่ม **Steam Cloud** เพื่อความสะดวกในการซิงก์เซฟของผู้เล่น")
        if not in_controller:
            tips.append("เพิ่ม **Controller Support** เพื่อรองรับผู้เล่นจอยและ Steam Deck")
        if not in_workshop:
            tips.append("พิจารณาเปิด **Steam Workshop** หากแนวเกมรองรับ Mod จากคอมมูนิตี้")
        if in_langs < 4:
            tips.append("เพิ่มการแปลภาษา (Localization) อย่างน้อย 4–8 ภาษาหลักเพื่อขยายฐานผู้เล่น")
        if in_achievements == 0:
            tips.append("เพิ่ม **Steam Achievements** เพื่อสร้างแรงจูงใจในการเล่นต่อ")

        if tips:
            st.markdown("**💡 ข้อเสนอแนะเชิงตัดสินใจ (Decision Support):**")
            for t in tips[:4]:
                st.markdown(f"- {t}")
        else:
            st.info("สเปกเกมของคุณมีองค์ประกอบ Quality-of-Life และการรองรับภาษาที่ครบถ้วนมากแล้ว!")

    if metadata is not None:
        st.markdown("---")
        st.subheader("📈 ประสิทธิภาพของแบบจำลอง (Performance Evaluation — Chapter 1.1)")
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
                st.markdown("**ตารางเปรียบเทียบ 4 โมเดล**")
                st.dataframe(pd.DataFrame(metadata["all_models_comparison"]), use_container_width=True, hide_index=True)
        with ev2:
            if "top_features" in metadata:
                st.markdown("**Top Features ที่มีผลต่อการทำนาย**")
                df_fi = pd.DataFrame(metadata["top_features"]).head(10).sort_values("Importance", ascending=True)
                fig_fi = px.bar(
                    df_fi, x="Importance", y="Feature", orientation="h",
                    color="Importance", color_continuous_scale="Teal"
                )
                fig_fi.update_layout(coloraxis_showscale=False, height=320, margin=dict(l=10, r=10, t=10, b=10))
                st.plotly_chart(fig_fi, use_container_width=True)

# ========================== TAB 4: DATASET EXPLORER =========================
with tab4:
    st.subheader("🔎 สำรวจและค้นหาข้อมูลเกมในชุดข้อมูล")
    search_col, sort_col = st.columns([2, 1])
    query = search_col.text_input("ค้นหาชื่อเกม (เช่น Hollow Knight, Stardew, Hades)")
    sort_by = sort_col.selectbox(
        "เรียงลำดับตาม",
        options=["total_reviews", "positive_rate", "price", "mid_owners", "release_year"],
        index=0,
    )

    view_df = filtered.copy()
    if query.strip():
        view_df = view_df[view_df["name"].str.contains(query.strip(), case=False, na=False)]

    display_cols = [
        c
        for c in [
            "app_id",
            "name",
            "release_year",
            "price",
            "primary_genre",
            "total_reviews",
            "positive_rate",
            "is_very_positive",
            "num_languages",
            "mid_owners",
        ]
        if c in view_df.columns
    ]
    view_df = view_df.sort_values(sort_by, ascending=False)[display_cols]
    if "positive_rate" in view_df.columns:
        view_df["positive_rate"] = (view_df["positive_rate"] * 100).round(2)

    st.dataframe(view_df.head(500), use_container_width=True, hide_index=True)

    csv_bytes = view_df.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        label="⬇️ ดาวน์โหลดข้อมูลที่กรองแล้ว (.csv)",
        data=csv_bytes,
        file_name="steam_games_filtered.csv",
        mime="text/csv",
    )
