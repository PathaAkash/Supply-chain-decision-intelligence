import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from pathlib import Path

st.set_page_config(
    page_title="Supply Chain Decision Intelligence",
    page_icon="📦",
    layout="wide",
)

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
PROC_DIR = BASE_DIR / "data" / "processed"

@st.cache_data
def load_data():
    decisions = pd.read_csv(PROC_DIR / "order_decisions.csv")
    inventory = pd.read_csv(PROC_DIR / "inventory_optimization.csv")
    metrics = pd.read_csv(PROC_DIR / "model_comparison_results.csv")
    return decisions, inventory, metrics

decisions_df, inv_df, metrics_df = load_data()

st.title("📦 Supply Chain Decision Intelligence System")
st.caption("Explainable Predictive & Prescriptive Analytics for Risk & Inventory Optimization")

# Tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Executive Control Tower",
    "🎯 Risk–Profit Decision Matrix",
    "📐 Inventory What-If Simulator",
    "🤖 Model Evaluation",
])

# --- TAB 1: EXECUTIVE CONTROL TOWER ---
with tab1:
    total_orders = len(decisions_df)
    late_rate = decisions_df["Late_delivery_risk"].mean() * 100
    total_sales = decisions_df["Sales"].sum()
    total_profit = decisions_df["Order Profit Per Order"].sum()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Orders", f"{total_orders:,}")
    c2.metric("Actual Late Delivery Rate", f"{late_rate:.1f}%")
    c3.metric("Total Sales", f"${total_sales:,.0f}")
    c4.metric("Total Profit", f"${total_profit:,.0f}")

    st.subheader("Late Delivery Rate by Shipping Mode")
    mode_summary = (
        decisions_df.groupby("Shipping Mode")
        .agg(
            orders=("Late_delivery_risk", "count"),
            late_rate=("Late_delivery_risk", lambda s: s.mean() * 100),
            avg_prob=("predicted_delay_prob", lambda s: s.mean() * 100),
        )
        .reset_index()
    )
    fig_mode = px.bar(
        mode_summary,
        x="Shipping Mode",
        y=["late_rate", "avg_prob"],
        barmode="group",
        labels={"value": "Rate (%)", "variable": "Metric"},
        title="Actual Late Rate vs. Predicted Delay Probability",
    )
    st.plotly_chart(fig_mode, use_container_width=True)

# --- TAB 2: RISK-PROFIT DECISION MATRIX ---
with tab2:
    st.subheader("Prescriptive Order Prioritization")
    action_counts = decisions_df["recommended_action"].value_counts().reset_index()
    action_counts.columns = ["Recommended Action", "Order Count"]

    col_a, col_b = st.columns([1, 2])
    with col_a:
        st.dataframe(action_counts, hide_index=True, use_container_width=True)
    with col_b:
        fig_act = px.pie(
            action_counts,
            names="Recommended Action",
            values="Order Count",
            hole=0.4,
            title="Distribution of Recommended Actions",
        )
        st.plotly_chart(fig_act, use_container_width=True)

    sample = decisions_df.sample(min(2000, len(decisions_df)), random_state=42)
    fig_scatter = px.scatter(
        sample,
        x="predicted_delay_prob",
        y="Order Profit Per Order",
        color="recommended_action",
        opacity=0.65,
        title="Risk–Profit Matrix (2,000-order sample)",
        labels={
            "predicted_delay_prob": "Predicted Delay Probability",
            "Order Profit Per Order": "Order Profit ($)",
        },
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

# --- TAB 3: INVENTORY WHAT-IF SIMULATOR ---
with tab3:
    st.subheader("Interactive Inventory Optimization (EOQ, Safety Stock & ROP)")
    selected_cat = st.selectbox("Select Product Category", inv_df["Category Name"].tolist())
    row = inv_df[inv_df["Category Name"] == selected_cat].iloc[0]

    col_s1, col_s2, col_s3 = st.columns(3)
    demand_surge = col_s1.slider("Demand Surge (%)", -30, 100, 0, step=5)
    service_level = col_s2.selectbox("Target Service Level", ["90%", "95%", "98%", "99%"], index=1)
    ordering_cost = col_s3.number_input("Ordering Cost ($/order)", min_value=10, max_value=500, value=50, step=10)

    z_map = {"90%": 1.282, "95%": 1.645, "98%": 2.054, "99%": 2.326}
    z = z_map[service_level]

    adj_daily_demand = row["avg_daily_demand"] * (1 + demand_surge / 100)
    adj_annual_demand = adj_daily_demand * 365
    holding_cost = max(row["holding_cost_per_unit"], 0.01)

    safety_stock = int(np.ceil(
        z * np.sqrt(
            row["avg_lead_time"] * (row["std_daily_demand"] ** 2)
            + (adj_daily_demand ** 2) * (row["std_lead_time"] ** 2)
        )
    ))
    rop = int(np.ceil((adj_daily_demand * row["avg_lead_time"]) + safety_stock))
    eoq = int(np.ceil(np.sqrt((2 * adj_annual_demand * ordering_cost) / holding_cost)))

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Adjusted Annual Demand", f"{adj_annual_demand:,.0f} units")
    m2.metric("Safety Stock", f"{safety_stock:,} units")
    m3.metric("Reorder Point (ROP)", f"{rop:,} units")
    m4.metric("Optimal Batch (EOQ)", f"{eoq:,} units")

    st.dataframe(
        inv_df[["Category Name", "annual_demand", "avg_lead_time", "safety_stock", "reorder_point", "eoq"]],
        hide_index=True,
        use_container_width=True,
    )

# --- TAB 4: MODEL EVALUATION ---
with tab4:
    st.subheader("Leak-Free Delivery Risk Model Comparison")
    st.dataframe(metrics_df, hide_index=True, use_container_width=True)
    fig_m = px.bar(
        metrics_df.melt(id_vars="Model", var_name="Metric", value_name="Score"),
        x="Metric",
        y="Score",
        color="Model",
        barmode="group",
        title="Model Performance Benchmark",
    )
    st.plotly_chart(fig_m, use_container_width=True)