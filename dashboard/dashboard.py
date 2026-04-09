import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import json
import os

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Last Mile Delivery Intelligence",
    page_icon="🚚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0f1117; }
    .metric-card {
        background: linear-gradient(135deg, #1a1d2e, #16213e);
        border: 1px solid #00d4ff33;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        margin: 5px;
    }
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: #00d4ff;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #aaa;
        margin-top: 4px;
    }
    .metric-delta-good { color: #6bcb77; font-size: 0.85rem; }
    .metric-delta-bad  { color: #ff6b6b; font-size: 0.85rem; }
    .section-header {
        font-size: 1.3rem;
        font-weight: 600;
        color: #00d4ff;
        border-bottom: 1px solid #00d4ff44;
        padding-bottom: 8px;
        margin: 20px 0 15px 0;
    }
    .risk-high   { background:#ff6b6b22; border:1px solid #ff6b6b; border-radius:8px; padding:15px; }
    .risk-medium { background:#ffd93d22; border:1px solid #ffd93d; border-radius:8px; padding:15px; }
    .risk-low    { background:#6bcb7722; border:1px solid #6bcb77; border-radius:8px; padding:15px; }
    .stTabs [data-baseweb="tab"] { font-size: 1rem; }
</style>
""", unsafe_allow_html=True)

# ── Load Data & Model ─────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("data/clean_delivery.csv")
    DELAY_THRESHOLD = round(df["delivery_duration_min"].median() * 1.25)
    df["delay_flag"] = (df["delivery_duration_min"] > DELAY_THRESHOLD).astype(int)
    return df, DELAY_THRESHOLD

@st.cache_resource
def load_model():
    model    = joblib.load("models/delay_model.pkl")
    encoders = joblib.load("models/encoders.pkl")
    features = joblib.load("models/features.pkl")
    return model, encoders, features

@st.cache_data
def load_metrics():
    with open("models/metrics.json") as f:
        return json.load(f)

@st.cache_data
def load_roi():
    with open("reports/roi_summary.json") as f:
        return json.load(f)

df, DELAY_THRESHOLD = load_data()
model, encoders, features = load_model()
metrics = load_metrics()
roi     = load_roi()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/delivery.png", width=60)
    st.title("🚚 Delivery Intel")
    st.markdown("---")

    st.markdown("### 🔍 Filters")
    weather_options = ["All"] + sorted(df["weather"].dropna().unique().tolist())
    traffic_options = ["All"] + sorted(df["traffic"].dropna().unique().tolist())
    area_options    = ["All"] + sorted(df["area"].dropna().unique().tolist())

    sel_weather = st.selectbox("Weather", weather_options)
    sel_traffic = st.selectbox("Traffic", traffic_options)
    sel_area    = st.selectbox("Area", area_options)

    st.markdown("---")
    st.markdown("### 📊 Model Metrics")
    st.metric("Accuracy",  f"{metrics['accuracy']*100:.1f}%")
    st.metric("Precision", f"{metrics['precision']*100:.1f}%")
    st.metric("Recall",    f"{metrics['recall']*100:.1f}%")
    st.metric("F1 Score",  f"{metrics['f1']*100:.1f}%")

    st.markdown("---")
    st.caption("Data: Amazon Delivery Dataset | Model: XGBoost")

# ── Apply Filters ─────────────────────────────────────────────────────────────
dff = df.copy()
if sel_weather != "All": dff = dff[dff["weather"] == sel_weather]
if sel_traffic != "All": dff = dff[dff["traffic"] == sel_traffic]
if sel_area    != "All": dff = dff[dff["area"]    == sel_area]

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("# 🚚 Last Mile Delivery Intelligence Platform")
st.markdown("*Real-time delay prediction • Agent fatigue monitoring • ROI quantification*")
st.markdown("---")

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Overview",
    "🤖 Delay Predictor",
    "💰 ROI Simulator",
    "😴 Agent Fatigue"
])

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 — OVERVIEW
# ═══════════════════════════════════════════════════════════════════════════════
with tab1:
    # KPI Cards
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-value">{len(dff):,}</div>
            <div class="metric-label">Total Orders</div>
        </div>""", unsafe_allow_html=True)
    with col2:
        delay_rate = dff["delay_flag"].mean()
        st.markdown(f"""<div class="metric-card">
            <div class="metric-value">{delay_rate:.1%}</div>
            <div class="metric-label">Delay Rate</div>
            <div class="metric-delta-bad">▲ Needs attention</div>
        </div>""", unsafe_allow_html=True)
    with col3:
        avg_time = dff["delivery_duration_min"].mean()
        st.markdown(f"""<div class="metric-card">
            <div class="metric-value">{avg_time:.0f} min</div>
            <div class="metric-label">Avg Delivery Time</div>
        </div>""", unsafe_allow_html=True)
    with col4:
        avg_dist = dff["distance_km"].mean()
        st.markdown(f"""<div class="metric-card">
            <div class="metric-value">{avg_dist:.1f} km</div>
            <div class="metric-label">Avg Distance</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Row 1 — Weather & Traffic
    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="section-header">Delay Rate by Weather</div>', unsafe_allow_html=True)
        weather_data = (dff.groupby("weather")["delay_flag"]
                          .mean().reset_index()
                          .sort_values("delay_flag", ascending=False))
        weather_data.columns = ["Weather", "Delay Rate"]
        fig = px.bar(weather_data, x="Weather", y="Delay Rate",
                     color="Delay Rate", color_continuous_scale="RdYlGn_r",
                     text=weather_data["Delay Rate"].apply(lambda x: f"{x:.1%}"))
        fig.update_layout(paper_bgcolor="#0f1117", plot_bgcolor="#0f1117",
                          font_color="white", showlegend=False,
                          coloraxis_showscale=False, height=350)
        fig.update_traces(textposition="outside")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown('<div class="section-header">Delay Rate by Traffic</div>', unsafe_allow_html=True)
        traffic_data = (dff.groupby("traffic")["delay_flag"]
                          .mean().reset_index()
                          .sort_values("delay_flag", ascending=False))
        traffic_data.columns = ["Traffic", "Delay Rate"]
        fig = px.bar(traffic_data, x="Traffic", y="Delay Rate",
                     color="Delay Rate", color_continuous_scale="RdYlGn_r",
                     text=traffic_data["Delay Rate"].apply(lambda x: f"{x:.1%}"))
        fig.update_layout(paper_bgcolor="#0f1117", plot_bgcolor="#0f1117",
                          font_color="white", showlegend=False,
                          coloraxis_showscale=False, height=350)
        fig.update_traces(textposition="outside")
        st.plotly_chart(fig, use_container_width=True)

    # Row 2 — Time Slot & Distance
    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="section-header">Delay Rate by Time Slot</div>', unsafe_allow_html=True)
        slot_data = (dff.groupby("time_slot", observed=True)["delay_flag"]
                       .mean().reset_index())
        slot_data.columns = ["Time Slot", "Delay Rate"]
        fig = px.bar(slot_data, x="Time Slot", y="Delay Rate",
                     color="Delay Rate", color_continuous_scale="RdYlGn_r",
                     text=slot_data["Delay Rate"].apply(lambda x: f"{x:.1%}"))
        fig.update_layout(paper_bgcolor="#0f1117", plot_bgcolor="#0f1117",
                          font_color="white", showlegend=False,
                          coloraxis_showscale=False, height=350)
        fig.update_traces(textposition="outside")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown('<div class="section-header">Distance vs Delivery Time</div>', unsafe_allow_html=True)
        sample = dff.sample(min(2000, len(dff)), random_state=42)
        fig = px.scatter(sample, x="distance_km", y="delivery_duration_min",
                         color=sample["delay_flag"].map({0: "On Time", 1: "Delayed"}),
                         color_discrete_map={"On Time": "#6bcb77", "Delayed": "#ff6b6b"},
                         opacity=0.5, labels={"distance_km": "Distance (km)",
                                              "delivery_duration_min": "Delivery Time (min)"})
        fig.update_layout(paper_bgcolor="#0f1117", plot_bgcolor="#0f1117",
                          font_color="white", height=350,
                          legend=dict(title="Status"))
        st.plotly_chart(fig, use_container_width=True)

    # Row 3 — Vehicle & Area
    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="section-header">Delay Rate by Vehicle Type</div>', unsafe_allow_html=True)
        vehicle_data = (dff.groupby("vehicle")["delay_flag"]
                          .mean().reset_index()
                          .sort_values("delay_flag", ascending=False))
        vehicle_data.columns = ["Vehicle", "Delay Rate"]
        fig = px.pie(vehicle_data, names="Vehicle", values="Delay Rate",
                     color_discrete_sequence=["#00d4ff","#ff6b6b","#ffd93d","#6bcb77"])
        fig.update_layout(paper_bgcolor="#0f1117", plot_bgcolor="#0f1117",
                          font_color="white", height=350)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown('<div class="section-header">Orders by Area Type</div>', unsafe_allow_html=True)
        area_data = dff.groupby("area").agg(
            total=("delay_flag", "count"),
            delayed=("delay_flag", "sum")
        ).reset_index()
        area_data["on_time"] = area_data["total"] - area_data["delayed"]
        fig = go.Figure()
        fig.add_bar(name="On Time", x=area_data["area"], y=area_data["on_time"],
                    marker_color="#6bcb77")
        fig.add_bar(name="Delayed", x=area_data["area"], y=area_data["delayed"],
                    marker_color="#ff6b6b")
        fig.update_layout(barmode="stack", paper_bgcolor="#0f1117",
                          plot_bgcolor="#0f1117", font_color="white", height=350)
        st.plotly_chart(fig, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 — DELAY PREDICTOR
# ═══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown("## 🤖 Live Delay Risk Predictor")
    st.markdown("Enter delivery details below to get an instant delay risk score.")
    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**📦 Order Details**")
        distance   = st.slider("Distance (km)", 1.0, 100.0, 15.0, 0.5)
        order_hour = st.slider("Order Hour (0-23)", 0, 23, 12)
        area       = st.selectbox("Area Type", sorted(df["area"].dropna().unique()))

    with col2:
        st.markdown("**🌦️ Conditions**")
        weather = st.selectbox("Weather", sorted(df["weather"].dropna().unique()))
        traffic = st.selectbox("Traffic Level", sorted(df["traffic"].dropna().unique()))
        vehicle = st.selectbox("Vehicle Type", sorted(df["vehicle"].dropna().unique()))

    with col3:
        st.markdown("**👤 Agent Details**")
        agent_age       = st.slider("Agent Age", 18, 55, 28)
        agent_rating    = st.slider("Agent Rating", 1.0, 5.0, 4.0, 0.1)
        fatigue_score   = st.slider("Fatigue Score", 0.0, 1.0, 0.3, 0.01)
        pickup_delay    = st.slider("Pickup Delay (min)", 0, 60, 10)

    st.markdown("---")

    if st.button("🔮 Predict Delay Risk", use_container_width=True, type="primary"):
        # Build input
        input_data = {
            "agent_age":       agent_age,
            "agent_rating":    agent_rating,
            "distance_km":     distance,
            "pickup_delay_min": pickup_delay,
            "fatigue_score":   fatigue_score,
            "order_hour":      order_hour,
            "weather":         weather,
            "traffic":         traffic,
            "vehicle":         vehicle,
            "area":            area,
        }

        input_df = pd.DataFrame([input_data])

        # Encode categoricals
        for col, le in encoders.items():
            if col in input_df.columns:
                val = input_df[col].astype(str).iloc[0]
                if val in le.classes_:
                    input_df[col] = le.transform([val])
                else:
                    input_df[col] = le.transform([le.classes_[0]])

        # Align features
        input_df = input_df.reindex(columns=features, fill_value=0)

        # Predict
        risk_score = model.predict_proba(input_df)[0][1]
        prediction = model.predict(input_df)[0]

        # Display result
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            if risk_score >= 0.7:
                st.markdown(f"""<div class="risk-high">
                    <h2 style="color:#ff6b6b; text-align:center">⚠️ HIGH DELAY RISK</h2>
                    <h1 style="color:#ff6b6b; text-align:center; font-size:3rem">{risk_score:.1%}</h1>
                    <p style="text-align:center; color:#ccc">Immediate intervention recommended.<br>
                    Consider reassigning agent or rerouting.</p>
                </div>""", unsafe_allow_html=True)
            elif risk_score >= 0.4:
                st.markdown(f"""<div class="risk-medium">
                    <h2 style="color:#ffd93d; text-align:center">⚡ MEDIUM DELAY RISK</h2>
                    <h1 style="color:#ffd93d; text-align:center; font-size:3rem">{risk_score:.1%}</h1>
                    <p style="text-align:center; color:#ccc">Monitor this delivery closely.<br>
                    Consider alerting the agent.</p>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""<div class="risk-low">
                    <h2 style="color:#6bcb77; text-align:center">✅ LOW DELAY RISK</h2>
                    <h1 style="color:#6bcb77; text-align:center; font-size:3rem">{risk_score:.1%}</h1>
                    <p style="text-align:center; color:#ccc">Delivery is likely to be on time.<br>
                    No intervention needed.</p>
                </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Risk factors
        st.markdown("### 🔍 Key Risk Factors")
        risk_factors = {
            "Distance":      distance / 100,
            "Fatigue Score": fatigue_score,
            "Traffic":       0.9 if "Jam" in str(traffic) else 0.6 if "High" in str(traffic) else 0.3,
            "Weather":       0.8 if any(w in str(weather) for w in ["Storm","Fog","Sand"]) else 0.4,
            "Pickup Delay":  min(pickup_delay / 60, 1.0),
        }
        factors_df = pd.DataFrame(list(risk_factors.items()), columns=["Factor", "Impact"])
        fig = px.bar(factors_df, x="Impact", y="Factor", orientation="h",
                     color="Impact", color_continuous_scale="RdYlGn_r",
                     range_x=[0, 1])
        fig.update_layout(paper_bgcolor="#0f1117", plot_bgcolor="#0f1117",
                          font_color="white", height=300,
                          coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3 — ROI SIMULATOR
# ═══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown("## 💰 ROI Simulator")
    st.markdown("Adjust the sliders to simulate cost savings for any delivery operation.")
    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**⚙️ Operation Parameters**")
        monthly_vol    = st.slider("Monthly Deliveries", 10_000, 2_000_000, 500_000, 10_000,
                                   format="%d")
        delay_rate_in  = st.slider("Current Delay Rate (%)", 5, 60,
                                   int(roi["current_delay_rate"] * 100)) / 100
        intervention   = st.slider("Intervention Success Rate (%)", 30, 90, 65) / 100

    with col2:
        st.markdown("**💸 Cost Parameters (₹ per delayed order)**")
        refund_cost    = st.slider("Refund / Coupon Cost (₹)", 10, 200, 50)
        overtime_cost  = st.slider("Agent Overtime Cost (₹)", 5, 100, 20)
        brand_cost     = st.slider("Brand Damage Cost (₹)", 5, 100, 15)

    # Calculate
    total_cost       = refund_cost + overtime_cost + brand_cost
    delayed_orders   = int(monthly_vol * delay_rate_in)
    detected         = int(delayed_orders * metrics["recall"])
    prevented        = int(detected * intervention)
    monthly_saving   = prevented * total_cost
    annual_saving    = monthly_saving * 12
    new_rate         = (delayed_orders - prevented) / monthly_vol

    st.markdown("---")
    st.markdown("### 📊 Simulation Results")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Delays Prevented/Month", f"{prevented:,}")
    col2.metric("Monthly Savings", f"₹{monthly_saving/100_000:.1f}L")
    col3.metric("Annual Savings", f"₹{annual_saving/10_000_000:.2f}Cr")
    col4.metric("New Delay Rate", f"{new_rate:.1%}",
                delta=f"{new_rate - delay_rate_in:.1%}")

    # Savings across scales chart
    scales = {
        "10K": 10_000, "50K": 50_000, "100K": 100_000,
        "200K": 200_000, "500K": 500_000, "1M": 1_000_000, "2M": 2_000_000
    }
    scale_savings = {
        k: int(v * delay_rate_in * metrics["recall"] * intervention * total_cost) / 100_000
        for k, v in scales.items()
    }
    fig = px.line(
        x=list(scale_savings.keys()),
        y=list(scale_savings.values()),
        markers=True,
        labels={"x": "Monthly Delivery Volume", "y": "Monthly Savings (₹ Lakh)"},
        title="Monthly Savings vs Delivery Volume"
    )
    fig.update_traces(line_color="#00d4ff", marker_color="#ffd93d", marker_size=10)
    fig.update_layout(paper_bgcolor="#0f1117", plot_bgcolor="#0f1117",
                      font_color="white", height=400)
    st.plotly_chart(fig, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 4 — AGENT FATIGUE
# ═══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown("## 😴 Agent Fatigue Monitor")
    st.markdown("---")

    col1, col2, col3 = st.columns(3)
    high_f   = (dff["fatigue_level"] == "High").sum()
    medium_f = (dff["fatigue_level"] == "Medium").sum()
    low_f    = (dff["fatigue_level"] == "Low").sum()

    col1.metric("🔴 High Fatigue Orders",   f"{high_f:,}",
                f"{high_f/len(dff):.1%} of total")
    col2.metric("🟡 Medium Fatigue Orders", f"{medium_f:,}",
                f"{medium_f/len(dff):.1%} of total")
    col3.metric("🟢 Low Fatigue Orders",    f"{low_f:,}",
                f"{low_f/len(dff):.1%} of total")

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="section-header">Fatigue Level Distribution</div>',
                    unsafe_allow_html=True)
        fatigue_counts = dff["fatigue_level"].value_counts().reset_index()
        fatigue_counts.columns = ["Fatigue Level", "Count"]
        fig = px.pie(fatigue_counts, names="Fatigue Level", values="Count",
                     color="Fatigue Level",
                     color_discrete_map={"High": "#ff6b6b",
                                         "Medium": "#ffd93d",
                                         "Low": "#6bcb77"})
        fig.update_layout(paper_bgcolor="#0f1117", font_color="white", height=350)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown('<div class="section-header">Fatigue vs Delay Rate</div>',
                    unsafe_allow_html=True)
        fatigue_delay = (dff.groupby("fatigue_level", observed=True)["delay_flag"]
                           .mean().reset_index())
        fatigue_delay.columns = ["Fatigue Level", "Delay Rate"]
        fig = px.bar(fatigue_delay, x="Fatigue Level", y="Delay Rate",
                     color="Fatigue Level",
                     color_discrete_map={"High": "#ff6b6b",
                                         "Medium": "#ffd93d",
                                         "Low": "#6bcb77"},
                     text=fatigue_delay["Delay Rate"].apply(lambda x: f"{x:.1%}"))
        fig.update_layout(paper_bgcolor="#0f1117", plot_bgcolor="#0f1117",
                          font_color="white", height=350, showlegend=False)
        fig.update_traces(textposition="outside")
        st.plotly_chart(fig, use_container_width=True)

    # Fatigue score distribution
    st.markdown('<div class="section-header">Fatigue Score Distribution</div>',
                unsafe_allow_html=True)
    fig = px.histogram(dff, x="fatigue_score", nbins=50,
                       color_discrete_sequence=["#00d4ff"],
                       labels={"fatigue_score": "Fatigue Score (0=Fresh, 1=Exhausted)"})
    fig.add_vline(x=0.33, line_dash="dash", line_color="#6bcb77",
                  annotation_text="Low/Medium boundary")
    fig.add_vline(x=0.66, line_dash="dash", line_color="#ff6b6b",
                  annotation_text="Medium/High boundary")
    fig.update_layout(paper_bgcolor="#0f1117", plot_bgcolor="#0f1117",
                      font_color="white", height=350)
    st.plotly_chart(fig, use_container_width=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<div style='text-align:center; color:#666; font-size:0.8rem'>"
    "Last Mile Delivery Intelligence Platform · "
    "Data: Amazon Delivery Dataset (Kaggle) · "
    "Model: XGBoost · Built with Streamlit"
    "</div>",
    unsafe_allow_html=True
)
