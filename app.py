"""
Titanic Survival Dashboard
EDA Course Project — Streamlit Application
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

from filters import load_data, apply_filters
import charts as ch

# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Titanic Survival Dashboard",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Custom CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* Background */
.stApp { background-color: #0D1117; color: #E6EDF3; }
[data-testid="stSidebar"] { background-color: #161B22; }
/* KPI cards */
.kpi-card {
    background: #161B22;
    border: 1px solid #21262D;
    border-radius: 10px;
    padding: 16px 20px;
    text-align: center;
    margin-bottom: 8px;
}
.kpi-value { font-size: 2rem; font-weight: 700; color: #1F6FEB; }
.kpi-label { font-size: 0.8rem; color: #8B949E; text-transform: uppercase; letter-spacing: 1px; }
/* Section headers */
.section-header {
    color: #1F6FEB;
    font-size: 1.1rem;
    font-weight: 600;
    border-bottom: 2px solid #1F6FEB;
    padding-bottom: 4px;
    margin-bottom: 12px;
}
/* Hide default Streamlit menu */
#MainMenu, footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────────────────
DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "tested.csv")

@st.cache_data
def get_data():
    return load_data(DATA_PATH)

try:
    df_raw = get_data()
except FileNotFoundError:
    st.error("⚠️ Dataset not found. Place your CSV file in the `data/` folder and keep the exact filename.")
    st.info("Expected path: `data/tested.csv`")
    st.stop()

# ─────────────────────────────────────────────────────────────────────────────
# Sidebar Filters
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🔍 Filters")
    st.markdown("---")

    # Search / Text Filter
    search_text = st.text_input("🔎 Search (keyword in any column)", value="")

    # Category Filter — Sex
    sex_options = sorted(df_raw["Sex"].dropna().unique().tolist()) if "Sex" in df_raw.columns else []
    sex_filter  = st.multiselect("👤 Sex", sex_options, default=sex_options)

    # Multi-Select Filter — Passenger Class
    pclass_options = sorted(df_raw["Pclass"].dropna().unique().tolist()) if "Pclass" in df_raw.columns else []
    pclass_filter  = st.multiselect("🎫 Passenger Class", pclass_options, default=pclass_options)

    # Embarked Multi-Select
    embarked_options = sorted(df_raw["Embarked"].dropna().unique().tolist()) if "Embarked" in df_raw.columns else []
    embarked_map     = {"C": "Cherbourg (C)", "Q": "Queenstown (Q)", "S": "Southampton (S)"}
    embarked_display = [embarked_map.get(e, e) for e in embarked_options]
    embarked_sel     = st.multiselect("⚓ Port of Embarkation", embarked_display, default=embarked_display)
    embarked_filter  = [k for k, v in embarked_map.items() if v in embarked_sel] + \
                       [e for e in embarked_options if e not in embarked_map]

    # Numerical Range Slider — Age
    if "Age" in df_raw.columns:
        age_min, age_max = float(df_raw["Age"].min()), float(df_raw["Age"].max())
        age_range = st.slider("🎂 Age Range", age_min, age_max, (age_min, age_max))
    else:
        age_range = (0.0, 100.0)

    # Numerical Range Slider — Fare
    if "Fare" in df_raw.columns:
        fare_min, fare_max = float(df_raw["Fare"].min()), float(df_raw["Fare"].max())
        fare_range = st.slider("💷 Fare Range", fare_min, fare_max, (fare_min, fare_max))
    else:
        fare_range = (0.0, 600.0)

    st.markdown("---")
    # Reset button
    if st.button("🔄 Reset All Filters"):
        st.rerun()

# ─────────────────────────────────────────────────────────────────────────────
# Apply filters
# ─────────────────────────────────────────────────────────────────────────────
df = apply_filters(
    df_raw,
    sex_filter=sex_filter,
    pclass_filter=pclass_filter,
    age_range=age_range,
    fare_range=fare_range,
    embarked_filter=embarked_filter,
    search_text=search_text,
)

# ─────────────────────────────────────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<h1 style='color:#E6EDF3; margin-bottom:0;'>🚢 Titanic Survival Dashboard</h1>
<p style='color:#8B949E; margin-top:4px;'>
    Exploratory Data Analysis of 418 historical Titanic passengers.
    Use the sidebar filters to drill into any segment.
</p>
<hr style='border-color:#21262D;'>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# KPI Cards
# ─────────────────────────────────────────────────────────────────────────────
total       = len(df)
surv_rate   = df["Survived"].mean() * 100 if "Survived" in df.columns and total > 0 else 0
avg_age     = df["Age"].mean() if "Age" in df.columns else 0
avg_fare    = df["Fare"].mean() if "Fare" in df.columns else 0
pct_female  = (df["Sex"].str.lower() == "female").mean() * 100 if "Sex" in df.columns and total > 0 else 0

k1, k2, k3, k4, k5 = st.columns(5)
def kpi(col, value, label):
    col.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-value">{value}</div>
        <div class="kpi-label">{label}</div>
    </div>""", unsafe_allow_html=True)

kpi(k1, f"{total:,}", "Total Records")
kpi(k2, f"{surv_rate:.1f}%", "Survival Rate")
kpi(k3, f"{avg_age:.1f}", "Avg Age")
kpi(k4, f"£{avg_fare:.0f}", "Avg Fare")
kpi(k5, f"{pct_female:.1f}%", "Female Passengers")

st.markdown("<br>", unsafe_allow_html=True)

if total == 0:
    st.warning("No records match the current filters. Please adjust the sidebar.")
    st.stop()

# ─────────────────────────────────────────────────────────────────────────────
# Section 1 — Overview  (Pie + Histogram + Line)
# ─────────────────────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">📊 Overview & Demographics</div>', unsafe_allow_html=True)
c1, c2, c3 = st.columns(3)

with c1:
    fig = ch.pie_survival(df)
    if fig: st.pyplot(fig, use_container_width=True)
    plt.close("all")

with c2:
    fig = ch.histogram_age(df)
    if fig: st.pyplot(fig, use_container_width=True)
    plt.close("all")

with c3:
    fig = ch.line_survival_by_age(df)
    if fig: st.pyplot(fig, use_container_width=True)
    plt.close("all")

# ─────────────────────────────────────────────────────────────────────────────
# Section 2 — Class & Fare Analysis  (Bar + Box + Scatter)
# ─────────────────────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">🎫 Class & Fare Analysis</div>', unsafe_allow_html=True)
c4, c5, c6 = st.columns(3)

with c4:
    fig = ch.bar_survival_by_class(df)
    if fig: st.pyplot(fig, use_container_width=True)
    plt.close("all")

with c5:
    fig = ch.box_fare_by_class(df)
    if fig: st.pyplot(fig, use_container_width=True)
    plt.close("all")

with c6:
    fig = ch.scatter_age_fare(df)
    if fig: st.pyplot(fig, use_container_width=True)
    plt.close("all")

# ─────────────────────────────────────────────────────────────────────────────
# Section 3 — Distributions  (Violin + Count + Area)
# ─────────────────────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">🔬 Distribution Analysis</div>', unsafe_allow_html=True)
c7, c8, c9 = st.columns(3)

with c7:
    fig = ch.violin_age_class(df)
    if fig: st.pyplot(fig, use_container_width=True)
    plt.close("all")

with c8:
    fig = ch.count_sex(df)
    if fig: st.pyplot(fig, use_container_width=True)
    plt.close("all")

with c9:
    fig = ch.area_cumulative_survivors(df)
    if fig: st.pyplot(fig, use_container_width=True)
    plt.close("all")

# ─────────────────────────────────────────────────────────────────────────────
# Section 4 — Correlation Heatmap (full width)
# ─────────────────────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">🌡️ Feature Correlation</div>', unsafe_allow_html=True)
h1, h2 = st.columns([2, 1])
with h1:
    fig = ch.heatmap_correlation(df)
    if fig: st.pyplot(fig, use_container_width=True)
    plt.close("all")
with h2:
    st.markdown("""
    <div style='background:#161B22;border:1px solid #21262D;border-radius:10px;padding:16px;'>
    <p style='color:#8B949E;font-size:0.85rem;'>
    <b style='color:#E6EDF3;'>How to read this heatmap</b><br><br>
    Values closer to <b style='color:#1F6FEB;'>+1</b> mean strong positive correlation —
    both variables increase together.<br><br>
    Values closer to <b style='color:#E85D04;'>−1</b> mean strong negative correlation —
    as one increases, the other decreases.<br><br>
    Values near <b>0</b> suggest little linear relationship.
    </p>
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Section 5 — Raw Data Preview
# ─────────────────────────────────────────────────────────────────────────────
with st.expander("📋 View Filtered Raw Data"):
    st.dataframe(df.reset_index(drop=True), use_container_width=True, height=300)
    st.caption(f"Showing {len(df):,} of {len(df_raw):,} records after filters.")
