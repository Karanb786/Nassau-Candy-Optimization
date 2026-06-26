import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

# =====================================
# PAGE CONFIG
# =====================================

st.set_page_config(
    page_title="Nassau Candy Optimization",
    page_icon="📦",
    layout="wide"
)

# =====================================
# LOAD DATA
# =====================================

@st.cache_data
def load_data():
    return pd.read_csv("Nassau_Candy_With_Factory.csv")

df = load_data()

# =====================================
# LOAD MODEL
# =====================================

pipeline = joblib.load(
    "lead_time_pipeline_model.pkl"
)

# =====================================
# SIDEBAR
# =====================================

st.sidebar.title("⚙ Optimization Controls")

product = st.sidebar.selectbox(
    "Select Product",
    sorted(df["Product Name"].dropna().unique())
)

region = st.sidebar.selectbox(
    "Select Region",
    sorted(df["Region"].dropna().unique())
)

ship_mode = st.sidebar.selectbox(
    "Select Ship Mode",
    sorted(df["Ship Mode"].dropna().unique())
)

division = st.sidebar.selectbox(
    "Select Division",
    sorted(df["Division"].dropna().unique())
)

priority = st.sidebar.slider(
    "Optimization Priority",
    0,
    100,
    50
)

st.sidebar.write(
    f"Speed ↔ Profit : {priority}"
)

# =====================================
# TITLE
# =====================================

st.title("📦 Nassau Candy Factory Optimization Dashboard")

st.markdown("---")

# =====================================
# FACTORY SIMULATION
# =====================================

factories = sorted(
    df["Factory"].unique()
)

results = []

for factory in factories:

    input_df = pd.DataFrame({
        "Product Name": [product],
        "Region": [region],
        "Ship Mode": [ship_mode],
        "Division": [division],
        "Factory": [factory]
    })

    pred = pipeline.predict(
        input_df
    )[0]

    results.append(
        [factory, pred]
    )

result_df = pd.DataFrame(
    results,
    columns=[
        "Factory",
        "Predicted Lead Time"
    ]
)

result_df = result_df.sort_values(
    "Predicted Lead Time"
)

# =====================================
# BEST FACTORY
# =====================================

best_factory = result_df.iloc[0]

current_factory = result_df.iloc[-1]

improvement = (
    (
        current_factory[
            "Predicted Lead Time"
        ]
        -
        best_factory[
            "Predicted Lead Time"
        ]
    )
    /
    current_factory[
        "Predicted Lead Time"
    ]
) * 100

# =====================================
# KPI CALCULATIONS
# =====================================

best_lead = best_factory["Predicted Lead Time"]
worst_lead = current_factory["Predicted Lead Time"]

lead_time_reduction = (
    (worst_lead - best_lead) / worst_lead
) * 100

# Risk Score

risk_score = (
    (worst_lead - best_lead)
    /
    worst_lead
) * 100

# Profit Impact (Estimated)

profit_impact = (
    worst_lead - best_lead
) * 100

# Confidence Score

confidence_score = max(
    70,
    100 - risk_score
)

# =====================================
# KPI SECTION
# =====================================

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "🏭 Recommended Factory",
        best_factory["Factory"]
    )

with col2:
    st.metric(
        "🚚 Lead Time",
        f"{best_lead:.2f} Days"
    )

with col3:
    st.metric(
        "📈 Reduction %",
        f"{lead_time_reduction:.2f}%"
    )

with col4:
    st.metric(
        "🎯 Confidence",
        f"{confidence_score:.1f}%"
    )

# =====================================
# RECOMMENDATION TABLE
# =====================================

st.subheader(
    "🏆 Factory Ranking"
)

st.dataframe(
    result_df,
    use_container_width=True
)

st.markdown("---")

st.subheader("🏆 Top Factory Recommendations")

top3 = result_df.head(3)

st.dataframe(
    top3,
    use_container_width=True
)

csv = result_df.to_csv(
    index=False
)

st.download_button(
    "📥 Download Recommendations",
    csv,
    file_name="factory_recommendations.csv",
    mime="text/csv"
)

# =====================================
# BAR CHART
# =====================================

st.subheader(
    "📊 Factory Performance Comparison"
)

fig = px.bar(
    result_df,
    x="Factory",
    y="Predicted Lead Time",
    title="Predicted Lead Time by Factory"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# =====================================
# WHAT IF ANALYSIS
# =====================================

st.subheader(
    "🔍 What-If Scenario Analysis"
)

selected_factory = st.selectbox(
    "Compare With Factory",
    factories
)

compare_df = pd.DataFrame({
    "Product Name": [product],
    "Region": [region],
    "Ship Mode": [ship_mode],
    "Division": [division],
    "Factory": [selected_factory]
})

compare_prediction = pipeline.predict(
    compare_df
)[0]

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "Recommended Factory",
        f"{best_factory['Predicted Lead Time']:.2f} Days"
    )

with col2:
    st.metric(
        selected_factory,
        f"{compare_prediction:.2f} Days"
    )

# =====================================
# RISK PANEL
# =====================================

st.markdown("---")

st.subheader("⚠ Risk & Impact Analysis")

if risk_score >= 50:

    st.error(
        "HIGH RISK: Large lead time impact detected."
    )

elif risk_score >= 20:

    st.warning(
        "MEDIUM RISK: Moderate operational impact."
    )

else:

    st.success(
        "LOW RISK: Safe reassignment option."
    )

st.metric(
    "Risk Score",
    f"{risk_score:.2f}%"
)

# =====================================
# REGION ANALYSIS
# =====================================

st.markdown("---")

st.subheader(
    "🌍 Region Distribution"
)

region_chart = px.histogram(
    df,
    x="Region"
)

st.plotly_chart(
    region_chart,
    use_container_width=True
)

# =====================================
# SHIP MODE ANALYSIS
# =====================================

st.subheader(
    "🚛 Ship Mode Distribution"
)

ship_chart = px.histogram(
    df,
    x="Ship Mode"
)

st.plotly_chart(
    ship_chart,
    use_container_width=True
)

# =====================================
# RAW DATA
# =====================================

st.subheader("💰 Financial Impact")

if profit_impact > 0:

    st.success(
        f"Estimated Savings: ${profit_impact:.2f}"
    )

else:

    st.warning(
        "No significant savings identified."
    )

    


    