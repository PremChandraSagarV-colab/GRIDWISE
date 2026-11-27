import streamlit as st
import pandas as pd
import numpy as np
import altair as alt
import requests
import time
from datetime import datetime, timedelta

st.set_page_config(
    page_title="GridWise - Intelligent Energy Management",
    page_icon="⚡",
    layout="wide"
)

# Utility tariff rate in INR per kWh & Emission Factor
TARIFF_INR_PER_KWH = 12.0
CO2_KG_PER_KWH = 0.82

# ---------------------------------------------------------
# Load Anomaly & Consumption Dataset
# ---------------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("anomaly_detection_results.csv")
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df

df = load_data()

# ---------------------------------------------------------
# Custom Visual Styling (Dark Theme & Floating AI Icon)
# ---------------------------------------------------------
st.markdown("""
<style>
div[data-testid="stMetricValue"] {
    font-size: 26px !important;
    font-weight: 700 !important;
    color: #0080FF !important;
}

/* Pin the popover container to the bottom-right corner */
div[data-testid="stPopover"] {
    position: fixed !important;
    bottom: 28px !important;
    right: 28px !important;
    z-index: 999999 !important;
    width: auto !important;
}

/* Style popover trigger as a floating circular button */
div[data-testid="stPopover"] > button {
    width: 60px !important;
    height: 60px !important;
    border-radius: 50% !important;
    background-color: #0080FF !important;
    color: white !important;
    font-size: 24px !important;
    border: none !important;
    box-shadow: 0 4px 16px rgba(0, 128, 255, 0.5) !important;
    padding: 0 !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    transition: transform 0.2s ease, background-color 0.2s ease !important;
}

div[data-testid="stPopover"] > button:hover {
    background-color: #0059B3 !important;
    transform: scale(1.08) !important;
}

/* Hide default dropdown chevron inside popover button */
div[data-testid="stPopover"] > button svg {
    display: none !important;
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# Smart Hybrid AI Engine (Live Dataset + Conversational Memory)
# ---------------------------------------------------------
def query_huggingface(prompt_text):
    hf_token = st.session_state.get("hf_token", "").strip()
    
    total_events = int(df['flagged_anomaly'].sum())
    total_cost_inr = round(df[df['flagged_anomaly'] == 1]['residual_error'].sum() * TARIFF_INR_PER_KWH, 2)
    
    if hf_token:
        API_URL = "https://router.huggingface.co/hf-inference/models/mistralai/Mistral-7B-Instruct-v0.2"
        headers = {
            "Authorization": f"Bearer {hf_token}",
            "Content-Type": "application/json"
        }
        system_instructions = (
            f"You are GridWise AI, an expert energy analytics assistant. "
            f"Monitored zones: {list(df['zone'].unique())}. "
            f"Total anomalies: {total_events}, total financial waste: ₹{total_cost_inr:,.2f} INR (at ₹12/kWh). "
            f"LSTM forecasting MAPE: 10.38% overall (Hostel A: 7.68%, Hostel B: 7.41%, Library: 9.56%, Academic Block: 16.93%). "
            f"Be concise, natural, and insightful."
        )
        payload = {
            "inputs": f"<s>[INST] {system_instructions}\n\nUser: {prompt_text} [/INST]",
            "parameters": {"max_new_tokens": 250, "temperature": 0.7, "return_full_text": False}
        }
        try:
            response = requests.post(API_URL, headers=headers, json=payload, timeout=8)
            if response.status_code == 200:
                result = response.json()
                if isinstance(result, list) and len(result) > 0:
                    return result[0].get("generated_text", "").strip()
                elif isinstance(result, dict) and "generated_text" in result:
                    return result["generated_text"].strip()
        except Exception:
            pass

    return smart_local_assistant(prompt_text)


def smart_local_assistant(prompt):
    p = prompt.strip().lower()
    if "chat_topic" not in st.session_state:
        st.session_state.chat_topic = "overview"

    # Pre-calculate live dataset statistics
    total_kwh = df["actual_kwh"].sum()
    total_events = int(df["flagged_anomaly"].sum())
    waste_df = df[df["flagged_anomaly"] == 1]
    total_waste_kwh = waste_df["residual_error"].sum()
    total_cost_inr = total_waste_kwh * TARIFF_INR_PER_KWH
    total_co2 = total_waste_kwh * CO2_KG_PER_KWH

    # Zone-by-zone breakdown
    zone_waste = waste_df.groupby("zone")["residual_error"].sum().sort_values(ascending=False)
    worst_zone = zone_waste.index[0]
    worst_zone_cost = zone_waste.iloc[0] * TARIFF_INR_PER_KWH

    # 1. Greetings & Small Talk
    if p in ["hi", "hello", "hey", "hi there", "hello!", "yo"]:
        return "Hey! 👋 I'm GridWise AI. Ask me for a **project briefing**, **worst-performing zone**, **financial waste breakdown**, **model accuracy**, or **live simulation status**!"
    if "how are you" in p:
        return "Running smoothly at 100% uptime! Ready to analyze campus energy consumption or anomalies whenever you are."
    if p in ["bye", "goodbye", "see you", "exit"]:
        return "Goodbye! Best of luck with your GridWise presentation! ⚡"
    if "thank" in p:
        return "You're welcome! Let me know if you want to dive deeper into any zone or metric."

    # 2. Follow-up handling ("and?", "more", "elaborate", "what else")
    if p in ["and?", "and", "more", "tell me more", "what else", "what else?", "details", "elaborate", "continue"]:
        topic = st.session_state.chat_topic
        if topic == "brief":
            st.session_state.chat_topic = "zones"
            return (
                f"**Diving deeper into the numbers:**\n\n"
                f"• **Highest Waste Zone:** `{worst_zone}` is the biggest contributor, losing **₹{worst_zone_cost:,.2f} INR** across unscheduled draws.\n"
                f"• **Environmental Impact:** Total excess draw ({total_waste_kwh:,.1f} kWh) generated **{total_co2:,.1f} kg of avoidable CO₂**.\n"
                f"• **Live Action:** You can switch to Tab 3 to simulate an overnight HVAC fault and test BMS auto-shutoff!"
            )
        elif topic == "zones":
            st.session_state.chat_topic = "model"
            return (
                f"**Technical Architecture Behind GridWise:**\n\n"
                f"• **Forecasting Engine:** PyTorch LSTM trained on a 24-hour lookback window achieving **10.38% overall MAPE**.\n"
                f"• **Detection Logic:** Dynamic residual thresholding ($\\text{{Residual}} > \\text{{Mean}} + k \\cdot \\text{{StdDev}}$) prevents false alarms during normal daytime peaks."
            )
        else:
            st.session_state.chat_topic = "brief"
            return f"We are also tracking real-time telemetry in **Tab 3**, where faults cost **₹{TARIFF_INR_PER_KWH:.0f}/kWh** until isolated by the BMS shutoff trigger."

    # 3. Project Briefing / Overview
    if any(w in p for w in ["brief", "summary", "overview", "going on", "about", "status", "explain project"]):
        st.session_state.chat_topic = "brief"
        return (
            f"**⚡ GridWise Executive Briefing:**\n\n"
            f"• **Scope:** Monitoring **{len(df['zone'].unique())} campus zones** ({', '.join(df['zone'].unique())}) across {len(df):,} hourly smart-meter readings.\n"
            f"• **Consumption & Anomalies:** Total draw is **{total_kwh:,.1f} kWh**, with **{total_events} anomaly events** flagged.\n"
            f"• **Financial Loss:** Unbudgeted energy spikes caused **{total_waste_kwh:,.1f} kWh** of waste, costing **₹{total_cost_inr:,.2f} INR** (at ₹12/kWh).\n\n"
            f"*Ask **'and?'** or **'which zone is worst?'** for a deeper breakdown!*"
        )

    # 4. Worst Zone / Comparison
    if any(w in p for w in ["worst", "highest", "most", "compare", "zones", "ranking"]):
        st.session_state.chat_topic = "zones"
        breakdown = "\n".join([f"• **{z}:** ₹{val * TARIFF_INR_PER_KWH:,.2f} INR ({val:,.1f} kWh waste)" for z, val in zone_waste.items()])
        return f"**📊 Financial Waste by Campus Zone:**\n\n{breakdown}\n\n`{worst_zone}` requires immediate HVAC/overnight schedule auditing."

    # 5. Specific Zone Queries
    if "academic" in p:
        st.session_state.chat_topic = "zones"
        ac_cost = zone_waste.get("Academic_Block", 0) * TARIFF_INR_PER_KWH
        return f"**Academic Block** accounts for **₹{ac_cost:,.2f} INR** in excess energy waste—primarily driven by overnight HVAC and lab equipment left running between 00:00 and 05:00 AM."
    if "hostel" in p:
        st.session_state.chat_topic = "zones"
        ha_cost = zone_waste.get("Hostel_A", 0) * TARIFF_INR_PER_KWH
        hb_cost = zone_waste.get("Hostel_B", 0) * TARIFF_INR_PER_KWH
        return f"**Hostel A** (₹{ha_cost:,.2f} waste) and **Hostel B** (₹{hb_cost:,.2f} waste) follow predictable morning (7–9 AM) and evening (6–11 PM) residential peaks, achieving ~7.5% LSTM forecasting MAPE."
    if "library" in p:
        st.session_state.chat_topic = "zones"
        lib_cost = zone_waste.get("Library", 0) * TARIFF_INR_PER_KWH
        return f"**Library** maintains steady daytime climate-control loads with **9.56% forecasting MAPE** and **₹{lib_cost:,.2f} INR** in flagged anomaly waste."

    # 6. Financial / Cost / Carbon Queries
    if any(w in p for w in ["waste", "cost", "financial", "money", "rupee", "inr", "tariff", "carbon", "co2"]):
        st.session_state.chat_topic = "brief"
        return (
            f"**💰 Financial & Carbon Impact:**\n\n"
            f"• **Tariff Rate:** ₹{TARIFF_INR_PER_KWH:.2f} per kWh\n"
            f"• **Total Excess Energy:** {total_waste_kwh:,.1f} kWh across {total_events} anomalies\n"
            f"• **Total Loss:** **₹{total_cost_inr:,.2f} INR**\n"
            f"• **Avoidable Emissions:** **{total_co2:,.1f} kg CO₂** (at 0.82 kg CO₂/kWh)"
        )

    # 7. Model / Accuracy / Technical Queries
    if any(w in p for w in ["model", "lstm", "accuracy", "mape", "algorithm", "how does it work", "tech"]):
        st.session_state.chat_topic = "model"
        return (
            "**🧠 GridWise AI Architecture:**\n\n"
            "• **Model:** Multi-zone PyTorch LSTM network with a 24-hour sliding lookback window.\n"
            "• **Accuracy:** **10.38% overall MAPE** (Hostel B: 7.41%, Hostel A: 7.68%, Library: 9.56%, Academic Block: 16.93%).\n"
            "• **Anomaly Detection:** Flags points where $\\text{Actual} - \\text{Predicted} > \\text{Dynamic Threshold}$."
        )

    # 8. Simulation Status
    if any(w in p for w in ["sim", "live", "wave", "oscilloscope", "fault"]):
        if "sim_history" in st.session_state:
            latest = st.session_state.sim_history.iloc[-1]
            return f"**🔴 Live Simulation ({st.session_state.sim_zone}):** Currently drawing **{latest['Live_Actual_kWh']} kWh** vs **{latest['Predicted_Baseline_kWh']} kWh** expected. Status: **{latest['Status']}**."
        return "Open **Tab 3 (Live Oscilloscope Telemetry)** and toggle **Stream Live Wave** ON to test real-time fault injection!"

    # Default smart response
    return (
        f"I'm tracking **{total_events} anomalies** totaling **₹{total_cost_inr:,.2f} INR** in waste across 4 zones. "
        f"Try asking me:\n• *'Brief me on the project'*\n• *'Which zone wastes the most money?'*\n• *'What is the LSTM model accuracy?'*"
    )

# ---------------------------------------------------------
# Floating AI Assistant Icon (Rendered First so it Always Shows)
# ---------------------------------------------------------
with st.popover("💬"):
    st.subheader("💬 GridWise Universal AI")
    st.caption("Smart Energy Analytics & Conversational Assistant")
    
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {"role": "assistant", "content": "Hello! Ask me for a **project briefing**, **zone rankings**, **financial waste**, or **model accuracy**."}
        ]

    chat_container = st.container(height=320)
    for msg in st.session_state.messages:
        chat_container.chat_message(msg["role"]).write(msg["content"])

    user_input = st.chat_input("Ask about the project, zones, waste, or say Hi...")
    if user_input:
        st.session_state.messages.append({"role": "user", "content": user_input})
        chat_container.chat_message("user").write(user_input)
        
        ai_response = query_huggingface(user_input)
            
        st.session_state.messages.append({"role": "assistant", "content": ai_response})
        chat_container.chat_message("assistant").write(ai_response)
        st.rerun()

# ---------------------------------------------------------
# Sidebar Controls & Live System Status
# ---------------------------------------------------------
st.sidebar.markdown("""
<div style="background-color: #0E1117; padding: 12px; border-radius: 8px; border-left: 5px solid #00FF66; margin-bottom: 20px;">
    <p style="margin:0; font-weight:bold; color:#00FF66; font-size: 14px;">🟢 SYSTEM STATUS: ONLINE</p>
    <p style="margin:0; font-size:11px; color:#A0A0A0;">LSTM Inference Engine Active | High-Freq Stream</p>
</div>
""", unsafe_allow_html=True)

st.sidebar.title("⚡ GridWise Controls")
selected_zone = st.sidebar.selectbox("Select Target Zone / Building", df["zone"].unique())
date_range = st.sidebar.date_input(
    "Select Date Range",
    [df["timestamp"].min().date(), df["timestamp"].max().date()]
)

with st.sidebar.expander("🤖 Optional: Hugging Face API Key"):
    st.text_input("HF Bearer Token (Optional)", type="password", key="hf_token", help="Leave blank to use built-in smart analytics engine")

filtered_df = df[
    (df["zone"] == selected_zone) &
    (df["timestamp"].dt.date >= date_range[0]) &
    (df["timestamp"].dt.date <= date_range[1])
]

# ---------------------------------------------------------
# Dashboard Header & Top Metric Cards
# ---------------------------------------------------------
st.title("⚡ GridWise: Energy Anomaly & Forecasting Dashboard")
st.markdown("Real-time consumption analytics, predictive baseline monitoring, and AI-driven wastage explanations.")

col1, col2, col3, col4 = st.columns(4)
total_actual = filtered_df["actual_kwh"].sum()
total_pred = filtered_df["predicted_kwh"].sum()
anomalies_count = filtered_df["flagged_anomaly"].sum()
total_waste_kwh = filtered_df[filtered_df["flagged_anomaly"] == 1]["residual_error"].sum()
est_cost_waste_inr = round(total_waste_kwh * TARIFF_INR_PER_KWH, 2)

col1.metric("Total Consumption", f"{total_actual:,.1f} kWh")
col2.metric("Forecasted Baseline", f"{total_pred:,.1f} kWh")
col3.metric("Flagged Anomalies", f"{anomalies_count} Events", delta=f"{anomalies_count}", delta_color="inverse")
col4.metric("Est. Financial Waste", f"₹{est_cost_waste_inr:,.2f}", delta=f"+{total_waste_kwh:.1f} kWh", delta_color="inverse")

st.divider()

# ---------------------------------------------------------
# Tab Navigation
# ---------------------------------------------------------
tab1, tab2, tab3 = st.tabs([
    "📈 Historical Analytics", 
    "🚨 AI Diagnostic Reports", 
    "🔴 Live Oscilloscope Telemetry (Simulation)"
])

# --- TAB 1 ---
with tab1:
    st.subheader(f"Hourly Load Forecast vs. Actual Usage — {selected_zone}")
    chart_data = filtered_df[["timestamp", "actual_kwh", "predicted_kwh"]].set_index("timestamp")
    st.line_chart(chart_data)
    
    if anomalies_count > 0:
        st.subheader("Flagged Wastage & Anomaly Log")
        anomalies_df = filtered_df[filtered_df["flagged_anomaly"] == 1][["timestamp", "actual_kwh", "predicted_kwh", "residual_error", "anomaly_type"]].copy()
        anomalies_df["cost_waste_inr"] = (anomalies_df["residual_error"] * TARIFF_INR_PER_KWH).round(2)
        st.dataframe(anomalies_df, width="stretch")
        
        csv_data = anomalies_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Export Anomaly Log (CSV)",
            data=csv_data,
            file_name=f"GridWise_Anomalies_{selected_zone}.csv",
            mime="text/csv"
        )

    st.markdown("---")
    with st.expander("📊 Campus-Wide Zone Comparative Analysis"):
        st.markdown("Side-by-side consumption vs. detected wastage comparison across all zones.")
        zone_summary = df.groupby("zone").agg(
            Total_kWh=("actual_kwh", "sum"),
            Anomalies=("flagged_anomaly", "sum")
        ).reset_index()
        zone_wastage = df[df["flagged_anomaly"] == 1].groupby("zone")["residual_error"].sum().reset_index()
        zone_wastage.columns = ["zone", "Wastage_kWh"]
        zone_summary = pd.merge(zone_summary, zone_wastage, on="zone", how="left").fillna(0)
        st.bar_chart(zone_summary.set_index("zone")[["Total_kWh", "Wastage_kWh"]])

# --- TAB 2 ---
with tab2:
    st.subheader("🚨 Automated AI Diagnostic Feed")
    anomalies_only = filtered_df[filtered_df["flagged_anomaly"] == 1]
    
    if len(anomalies_only) == 0:
        st.success("No critical energy anomalies detected in the selected timeframe.")
    else:
        for idx, row in anomalies_only.head(5).iterrows():
            waste = row['residual_error']
            cost_inr = round(waste * TARIFF_INR_PER_KWH, 2)
            with st.expander(f"⚠️ Alert: {row['zone']} at {row['timestamp']} | Waste: +{waste} kWh (₹{cost_inr})"):
                st.markdown(f"**Actual Load:** `{row['actual_kwh']} kWh` | **Expected Forecast:** `{row['predicted_kwh']} kWh`")
                st.error(f"**Diagnosis:** Unscheduled excessive draw in `{row['zone']}`. Load is running `{round((row['residual_error']/max(row['predicted_kwh'], 1))*100, 1)}%` above expected baseline.")
                st.warning(f"**Financial Impact:** Loss of **₹{cost_inr} INR** (+{waste} kWh unbudgeted draw).")
                st.info(f"**Recommended Action:** Dispatch facility manager or trigger automated BMS shutoff for high-power HVAC/appliances in {row['zone']}.")

# --- TAB 3: SLITHERING WAVE LIVE SIMULATION ---
with tab3:
    st.subheader(f"🔴 Real-Time Oscilloscope Telemetry — {selected_zone}")
    
    if "sim_zone" not in st.session_state or st.session_state.sim_zone != selected_zone:
        st.session_state.sim_zone = selected_zone
        base_val = float(df[df["zone"] == selected_zone]["predicted_kwh"].mean())
        now = datetime.now().replace(second=0, microsecond=0)
        
        timestamps = [now - timedelta(minutes=5 * (40 - i)) for i in range(40)]
        t_vals = np.linspace(0, 4 * np.pi, 40)
        baselines = (base_val + 6.0 * np.sin(t_vals)).round(2)
        actuals = (baselines + 1.5 * np.cos(t_vals * 1.7)).round(2)
        
        st.session_state.sim_history = pd.DataFrame({
            "Timestamp": timestamps,
            "Predicted_Baseline_kWh": baselines,
            "Live_Actual_kWh": actuals,
            "Status": ["✅ Normal"] * 40,
            "Excess_kWh": [0.0] * 40,
            "Waste_Cost_INR": [0.0] * 40
        })
        st.session_state.wave_tick = 40
        st.session_state.active_fault_kw = 0.0
        st.session_state.current_ramp_kw = 0.0
        st.session_state.active_fault_name = "None"

    ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([1.2, 1.8, 1])
    
    with ctrl_col1:
        auto_stream = st.toggle("🐍 Stream Live Wave (Slither Mode)", value=False, help="Toggle ON to start continuous slithering wave")
        step_btn = st.button("⏭️ Step +1 Tick", use_container_width=True)

    with ctrl_col2:
        fault_type = st.selectbox(
            "Select Anomaly Scenario to Inject",
            ["None (Normal Operation)", "❄️ Overnight HVAC Left On (+35 kWh)", "⚡ Lab/Equipment Short Surge (+55 kWh)", "🔥 Severe Chiller Malfunction (+85 kWh)"]
        )
        
        b1, b2 = st.columns(2)
        with b1:
            if st.button("🚨 Trigger Fault", use_container_width=True, type="primary"):
                if "HVAC" in fault_type:
                    st.session_state.active_fault_kw = 35.0
                    st.session_state.active_fault_name = "Overnight HVAC Surge"
                elif "Lab" in fault_type:
                    st.session_state.active_fault_kw = 55.0
                    st.session_state.active_fault_name = "Equipment Surge"
                elif "Chiller" in fault_type:
                    st.session_state.active_fault_kw = 85.0
                    st.session_state.active_fault_name = "Chiller Malfunction"
                else:
                    st.session_state.active_fault_kw = 0.0
                    st.session_state.active_fault_name = "None"
        with b2:
            if st.button("🛡️ BMS Auto-Shutoff (Fix)", use_container_width=True):
                st.session_state.active_fault_kw = 0.0
                st.session_state.active_fault_name = "None"
                st.toast(f"BMS Shutoff signal sent to {selected_zone}!", icon="🛡️")

    with ctrl_col3:
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("🔄 Reset Wave", use_container_width=True):
            del st.session_state.sim_history
            st.rerun()

    if auto_stream or step_btn:
        base_val = float(df[df["zone"] == selected_zone]["predicted_kwh"].mean())
        t = st.session_state.wave_tick * 0.35
        
        target = st.session_state.active_fault_kw
        curr = st.session_state.current_ramp_kw
        st.session_state.current_ramp_kw = curr + (target - curr) * 0.45
        
        baseline = round(base_val + 6.0 * np.sin(t) + 2.0 * np.cos(t * 0.5), 2)
        ripple = 1.8 * np.sin(t * 2.3) + np.random.uniform(-0.6, 0.6)
        actual_load = round(max(1.0, baseline + ripple + st.session_state.current_ramp_kw), 2)
        residual = round(actual_load - baseline, 2)
        
        next_time = st.session_state.sim_history["Timestamp"].iloc[-1] + timedelta(minutes=5)
        
        if residual > 12.0:
            status = f"🚨 {st.session_state.active_fault_name}"
            excess = residual
            waste_cost = round(excess * TARIFF_INR_PER_KWH, 2)
        else:
            status = "✅ Normal"
            excess = 0.0
            waste_cost = 0.0

        new_row = pd.DataFrame({
            "Timestamp": [next_time],
            "Predicted_Baseline_kWh": [baseline],
            "Live_Actual_kWh": [actual_load],
            "Status": [status],
            "Excess_kWh": [excess],
            "Waste_Cost_INR": [waste_cost]
        })

        st.session_state.sim_history = pd.concat([st.session_state.sim_history, new_row], ignore_index=True).iloc[1:]
        st.session_state.wave_tick += 1

    sim_df = st.session_state.sim_history
    latest = sim_df.iloc[-1]
    total_sim_waste_kwh = sim_df["Excess_kWh"].sum()
    total_sim_cost_inr = sim_df["Waste_Cost_INR"].sum()
    total_sim_co2 = round(total_sim_waste_kwh * CO2_KG_PER_KWH, 2)

    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi1.metric("Current Live Draw", f"{latest['Live_Actual_kWh']} kWh", delta=f"{round(latest['Live_Actual_kWh'] - latest['Predicted_Baseline_kWh'], 2)} kWh vs Base", delta_color="inverse")
    kpi2.metric("Window Unbudgeted Waste", f"{total_sim_waste_kwh:.1f} kWh")
    kpi3.metric("Window Financial Loss", f"₹{total_sim_cost_inr:,.2f}")
    kpi4.metric("Excess Carbon Footprint", f"{total_sim_co2} kg CO₂")

    if "Normal" not in latest["Status"]:
        st.error(
            f"**ACTIVE ANOMALY DETECTED IN {selected_zone.upper()}:** {latest['Status']} | "
            f"Drawing **{latest['Live_Actual_kWh']} kWh** (Expected: {latest['Predicted_Baseline_kWh']} kWh) | "
            f"Burning **₹{latest['Waste_Cost_INR']:,.2f}/hr**."
        )
    else:
        st.success(f"**GRID HEALTH OPTIMAL ({selected_zone}):** Smart meter wave tracking smoothly within predicted tolerance.")

    melted_df = sim_df.melt(
        id_vars=["Timestamp"],
        value_vars=["Predicted_Baseline_kWh", "Live_Actual_kWh"],
        var_name="Metric",
        value_name="kWh"
    )

    smooth_chart = alt.Chart(melted_df).mark_line(
        interpolate="monotone",
        strokeWidth=3
    ).encode(
        x=alt.X("Timestamp:T", title="Live Telemetry Time", axis=alt.Axis(format="%H:%M")),
        y=alt.Y("kWh:Q", title="Power Load (kWh)", scale=alt.Scale(zero=False)),
        color=alt.Color(
            "Metric:N",
            scale=alt.Scale(
                domain=["Predicted_Baseline_kWh", "Live_Actual_kWh"],
                range=["#0080FF", "#FF4B4B"]
            ),
            legend=alt.Legend(orient="bottom", title=None)
        )
    ).properties(height=360)

    st.altair_chart(smooth_chart, use_container_width=True)

    with st.expander("📋 View Live Telemetry Packet Log", expanded=False):
        display_df = sim_df.iloc[::-1].copy()
        display_df["Timestamp"] = display_df["Timestamp"].dt.strftime("%Y-%m-%d %H:%M")
        st.dataframe(display_df, width="stretch")

    if auto_stream:
        time.sleep(0.35)
        st.rerun()