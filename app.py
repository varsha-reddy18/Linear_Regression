import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from src.models.predict import predict_sales

# ======================================
# PAGE CONFIG
# ======================================

st.set_page_config(
    page_title="Advertising Sales Dashboard",
    page_icon="📊",
    layout="wide"
)

# ======================================
# LOAD CSS
# ======================================

def load_css(file_name):
    with open(file_name) as f:
        st.markdown(
            f"<style>{f.read()}</style>",
            unsafe_allow_html=True
        )

load_css("style.css")

# ======================================
# LOAD DATA
# ======================================

@st.cache_data
def load_data():

    df = pd.read_csv(
        "data/cleaned/cleaned_advertising.csv"
    )

    return df

df = load_data()

# ======================================
# HEADER
# ======================================

st.markdown("""
<div class="main-header">
    <h1>📊 Advertising Sales Prediction Dashboard</h1>
    <p>
        Machine Learning powered dashboard for analyzing
        advertising budgets and predicting sales.
    </p>
</div>
""", unsafe_allow_html=True)

# ======================================
# SIDEBAR
# ======================================

st.sidebar.title("📌 Navigation")

section = st.sidebar.radio(
    "Go To",
    [
        "Dashboard",
        "Dataset Overview",
        "Visualizations",
        "Sales Prediction"
    ]
)

# ======================================
# DASHBOARD
# ======================================

if section == "Dashboard":

    st.markdown(
        '<div class="card">',
        unsafe_allow_html=True
    )

    st.subheader("📈 Dataset Summary")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Rows", df.shape[0])
    c2.metric("Columns", df.shape[1])
    c3.metric("Average Sales", round(df["sales"].mean(), 2))
    c4.metric("Max TV Budget", round(df["TV"].max(), 2))

    st.markdown('</div>', unsafe_allow_html=True)

    # ===============================
    # Correlation Heatmap
    # ===============================

    st.markdown(
        '<div class="card">',
        unsafe_allow_html=True
    )

    st.subheader("🔥 Correlation Heatmap")

    fig, ax = plt.subplots(figsize=(8, 5))

    sns.heatmap(
        df.corr(),
        annot=True,
        cmap="RdPu",
        linewidths=1
    )

    st.pyplot(fig)

    st.markdown('</div>', unsafe_allow_html=True)

    # ===============================
    # Pairplot
    # ===============================

    st.markdown(
        '<div class="card">',
        unsafe_allow_html=True
    )

    st.subheader("📊 Feature Relationships")

    pair_fig = sns.pairplot(df)

    st.pyplot(pair_fig.figure)

    st.markdown('</div>', unsafe_allow_html=True)

# ======================================
# DATASET OVERVIEW
# ======================================

elif section == "Dataset Overview":

    st.markdown(
        '<div class="card">',
        unsafe_allow_html=True
    )

    st.subheader("📋 Dataset Preview")

    st.dataframe(df.head(10))

    st.markdown('</div>', unsafe_allow_html=True)

    # ===============================
    # DATA INFO
    # ===============================

    st.markdown(
        '<div class="card">',
        unsafe_allow_html=True
    )

    st.subheader("🧾 Dataset Information")

    info_df = pd.DataFrame({
    "Column": df.columns,
    "Data Type": df.dtypes.astype(str),
    "Missing Values": df.isnull().sum().values
})

    st.table(info_df)

    st.markdown('</div>', unsafe_allow_html=True)

    # ===============================
    # STATISTICS
    # ===============================

    st.markdown(
        '<div class="card">',
        unsafe_allow_html=True
    )

    st.subheader("📌 Statistical Summary")

    st.dataframe(df.describe())

    st.markdown('</div>', unsafe_allow_html=True)

# ======================================
# VISUALIZATIONS
# ======================================

elif section == "Visualizations":

    # ===============================
    # TV vs Sales
    # ===============================

    st.markdown(
        '<div class="card">',
        unsafe_allow_html=True
    )

    st.subheader("📺 TV Budget vs Sales")

    fig, ax = plt.subplots(figsize=(8, 5))

    sns.scatterplot(
        x=df["TV"],
        y=df["sales"],
        color="#ff4b91"
    )

    st.pyplot(fig)

    st.markdown('</div>', unsafe_allow_html=True)

    # ===============================
    # Radio vs Sales
    # ===============================

    st.markdown(
        '<div class="card">',
        unsafe_allow_html=True
    )

    st.subheader("📻 Radio Budget vs Sales")

    fig, ax = plt.subplots(figsize=(8, 5))

    sns.scatterplot(
        x=df["radio"],
        y=df["sales"],
        color="#d63384"
    )

    st.pyplot(fig)

    st.markdown('</div>', unsafe_allow_html=True)

    # ===============================
    # Distribution Plot
    # ===============================

    st.markdown(
        '<div class="card">',
        unsafe_allow_html=True
    )

    st.subheader("📈 Sales Distribution")

    fig, ax = plt.subplots(figsize=(8, 5))

    sns.histplot(
        df["sales"],
        kde=True,
        color="#ff85a2"
    )

    st.pyplot(fig)

    st.markdown('</div>', unsafe_allow_html=True)

# ======================================
# SALES PREDICTION
# ======================================

elif section == "Sales Prediction":

    st.markdown(
        '<div class="card">',
        unsafe_allow_html=True
    )

    st.subheader("🤖 Predict Sales")

    tv = st.slider(
        "TV Advertisement Budget",
        0.0,
        float(df["TV"].max()),
        150.0
    )

    radio = st.slider(
        "Radio Advertisement Budget",
        0.0,
        float(df["radio"].max()),
        25.0
    )

    newspaper = st.slider(
        "Newspaper Advertisement Budget",
        0.0,
        float(df["newspaper"].max()),
        20.0
    )

    if st.button("Predict Sales 🚀"):

        prediction = predict_sales(
            tv,
            radio,
            newspaper
        )

        st.markdown(
            f"""
            <div class="prediction-box">
                Predicted Sales
                <br>
                <h1>{prediction:.2f}</h1>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown('</div>', unsafe_allow_html=True)