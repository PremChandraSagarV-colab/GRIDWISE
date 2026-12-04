import streamlit as st
import pandas as pd
import requests
import time
from grid_data import get_live_grid_data, get_live_karnataka_demand, NPP_DASHBOARD_URL, read_iblend_csv

st.set_page_config(
    page_title="GridWise - Intelligent Energy Management",
    page_icon="⚡",
    layout="wide"
)

# Illustrative demo assumptions only; replace before reporting real costs or emissions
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

@st.cache_data
def load_iblend_sample():
    with open("sample_iblend_academic.csv", "rb") as sample_file:
        return read_iblend_csv(sample_file.read())

iblend_sample = load_iblend_sample()

@st.cache_data(ttl=120, show_spinner=False)
def cached_grid_data():
    return get_live_grid_data()

@st.cache_data(ttl=60, show_spinner=False)
def cached_karnataka_demand():
    return get_live_karnataka_demand()


def render_grid_context():
    st.subheader("Live Karnataka grid context · measured state demand")
    if st.button("↻ Refresh public grid feeds"):
        cached_grid_data.clear()
        cached_karnataka_demand.clear()
    try:
        state_demand = cached_karnataka_demand()
        latest_state = state_demand.iloc[-1]
        state_age = max(0, int((pd.Timestamp.now(tz="Asia/Kolkata") - latest_state["timestamp"]).total_seconds() // 60))
        live_col, state_age_col, source_col = st.columns(3)
        live_col.metric("Karnataka demand", f"{latest_state['demand_mw']:,.0f} MW")
        state_age_col.metric("Latest measured block", f"{latest_state['timestamp']:%H:%M IST}", help=f"Block timestamp: {latest_state['timestamp']:%d %b %Y, %H:%M IST}")
        source_col.metric("Upstream source", str(latest_state["source"]).replace("_", " ").title())
        if state_age > 60:
            st.warning(f"The latest measured Karnataka block is {state_age} minutes old. It may be delayed.")
        state_view = state_demand.tail(96).set_index("timestamp")[["demand_mw"]].rename(columns={"demand_mw": "Measured demand (MW)"})
        st.line_chart(state_view, height=230)
        st.caption("15-minute measured Karnataka state-grid values. Estimated or missing blocks are excluded. This is not one building's meter reading.")
        st.markdown("Source: [India Energy Atlas · Karnataka demand ledger](https://api.energymap.in/api/v1/states/karnataka/demand-15min?hours=24) · [method and source labels](https://www.energymap.in/developer/endpoints/grid)")
    except Exception:
        st.info("The measured Karnataka feed is temporarily unavailable. The historical I-BLEND meter replay remains available.")

    st.subheader("All-India generation mix · National Power Portal")
    st.caption("This is a separate national context feed in MW; it does not drive the building-meter replay.")
    try:
        demand, generation = cached_grid_data()
    except Exception:
        st.info("The public grid feed is temporarily unavailable. The campus demonstration remains usable.")
        st.markdown(f"Source: [National Power Portal · Real Time Data (MERIT India)]({NPP_DASHBOARD_URL})")
        return

    latest = demand.iloc[-1]
    age_minutes = max(0, int((pd.Timestamp.now(tz="Asia/Kolkata") - latest["timestamp"]).total_seconds() // 60))
    demand_col, age_col = st.columns(2)
    demand_col.metric("All-India demand met", f"{latest['value_mw']:,.0f} MW")
    age_col.metric("Feed updated", f"{age_minutes} min ago", help=f"Portal timestamp: {latest['timestamp']:%d %b %Y, %H:%M IST}")

    left, right = st.columns(2)
    demand_view = demand.tail(600).set_index("timestamp")[["value_mw"]].rename(columns={"value_mw": "Demand met (MW)"})
    left.caption("Recent national demand")
    left.line_chart(demand_view, height=250)

    generation_view = generation.pivot_table(
        index="timestamp", columns="name_of_data", values="value_mw", aggfunc="last"
    ).tail(240)
    right.caption("Recent generation by source")
    if not generation_view.empty:
        right.area_chart(generation_view, height=250)
    st.markdown(f"Source: [National Power Portal · Real Time Data (MERIT India)]({NPP_DASHBOARD_URL})")
    if age_minutes > 60:
        st.warning("The portal's latest reading is over an hour old. Treat this feed as delayed until it updates.")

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
# Explanation layer for the synthetic campus demonstration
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
            "You are GridWise AI. All campus readings and injected labels in the app are synthetic demo data. "
            "The separate public National Power Portal panel is all-India grid data in MW, not campus telemetry. "
            "Do not claim a verified campus diagnosis, real savings, or validated forecast accuracy. "
            "Keep explanations concise and state these limits when relevant."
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
    zones = ", ".join(df["zone"].dropna().unique())

    if p in {"hi", "hello", "hey", "hi there", "hello!", "yo"}:
        return "Hello! Ask about the campus demo, live India-grid context, candidate alerts, or the scenario simulator."
    if any(word in p for word in ("accuracy", "mape", "model score", "forecast score")):
        return (
            "The saved MAPE values have not been validated with a chronological holdout. "
            "The current campus series and injected anomalies are synthetic, so no live-campus accuracy is claimed."
        )
    if any(word in p for word in ("live", "grid demand", "national demand", "india grid")):
        return (
            "The live panel uses public all-India demand and generation readings from the National Power Portal. "
            "Those MW values describe the national grid, not a campus meter."
        )
    if any(word in p for word in ("simulation", "simulator", "fault", "wave")):
        return (
            "The default simulator replays historical one-minute I-BLEND meter readings from an academic building. "
            "You can add a clearly marked synthetic what-if overlay, upload another I-BLEND building CSV, or switch to generated demo data."
        )
    if any(word in p for word in ("cost", "money", "rupee", "tariff", "carbon", "co2", "waste")):
        return (
            f"The displayed cost and CO2 values are illustrative calculations over synthetic demo residuals "
            f"(₹{TARIFF_INR_PER_KWH:g}/kWh and {CO2_KG_PER_KWH:g} kg CO2/kWh). "
            "They are not verified savings, billed costs, or audited emissions."
        )
    if any(zone.lower().replace("_", " ") in p for zone in df["zone"].dropna().unique()):
        return f"{zones} are labels in the synthetic campus demonstration. They are not readings from RVCE buildings."
    return (
        "GridWise combines a live public national-grid context panel with a synthetic campus forecasting and "
        "anomaly scenario. The campus portion is not connected to physical meters."
    )

# ---------------------------------------------------------
# Floating AI Assistant Icon (Rendered First so it Always Shows)
# ---------------------------------------------------------
with st.popover("💬"):
    st.subheader("💬 GridWise Universal AI")
    st.caption("Smart Energy Analytics & Conversational Assistant")
    
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {"role": "assistant", "content": "Hello! Ask about the **live India grid feed**, **historical I-BLEND uploads**, **synthetic scenario**, or **data limitations**."}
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
# Sidebar Controls & Data Status
# ---------------------------------------------------------
st.sidebar.markdown("""
<div style="background-color: #0E1117; padding: 12px; border-radius: 8px; border-left: 5px solid #F5B942; margin-bottom: 20px;">
    <p style="margin:0; font-weight:bold; color:#F5B942; font-size: 14px;">DEMO MODE</p>
    <p style="margin:0; font-size:11px; color:#A0A0A0;">Campus series: synthetic | India grid context: public live feed</p>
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
# Real-data-first dashboard header
# ---------------------------------------------------------
st.title("⚡ GridWise: Real Meter Replay")
st.markdown("Explore recorded building-meter readings, add a clearly marked what-if scenario, and compare them with live all-India grid context.")
render_grid_context()
st.info("Building readings are real historical I-BLEND measurements from IIIT-Delhi, recorded on 10 Aug 2013. They are not live RVCE readings. The optional what-if fault is simulated; no meter or equipment is connected.")

sample_mean = iblend_sample["power_kw"].mean()
sample_peak = iblend_sample["power_kw"].max()
sample_last = iblend_sample.iloc[-1]
sample_cols = st.columns(4)
sample_cols[0].metric("Recorded meter readings", f"{len(iblend_sample):,}")
sample_cols[1].metric("Historical mean power", f"{sample_mean:.2f} kW")
sample_cols[2].metric("Historical peak power", f"{sample_peak:.2f} kW")
sample_cols[3].metric("Last recorded value", f"{sample_last['power_kw']:.2f} kW", help=f"{sample_last['timestamp']:%d %b %Y, %H:%M IST}; historical, not live")
st.caption(f"Source: I-BLEND Academic building, {iblend_sample['timestamp'].min():%d %b %Y}–{iblend_sample['timestamp'].max():%d %b %Y} (Asia/Kolkata) · [official dataset record (CC0)](https://doi.org/10.6084/m9.figshare.6007637.v1)")

st.divider()

# ---------------------------------------------------------
# Tab Navigation
# ---------------------------------------------------------
tab1, tab2, tab3 = st.tabs([
    "⚡ Real meter replay",
    "📈 Synthetic campus demo",
    "🚨 Synthetic alert examples"
])

# --- TAB 1 ---
with tab2:
    total_actual = filtered_df["actual_kwh"].sum()
    total_pred = filtered_df["predicted_kwh"].sum()
    anomalies_count = filtered_df["flagged_anomaly"].sum()
    total_waste_kwh = filtered_df[filtered_df["flagged_anomaly"] == 1]["residual_error"].sum()
    est_cost_waste_inr = round(total_waste_kwh * TARIFF_INR_PER_KWH, 2)
    demo_cols = st.columns(4)
    demo_cols[0].metric("Synthetic demo consumption", f"{total_actual:,.1f} kWh")
    demo_cols[1].metric("Saved demo forecast", f"{total_pred:,.1f} kWh")
    demo_cols[2].metric("Candidate alerts · demo", f"{anomalies_count} Events")
    demo_cols[3].metric("Illustrative cost · demo", f"₹{est_cost_waste_inr:,.2f}", delta=f"{total_waste_kwh:.1f} kWh residual", delta_color="inverse")
    st.subheader(f"Synthetic hourly series · {selected_zone}")
    st.caption("Actual and forecast curves here come from the repository's synthetic demo dataset. They are not RVCE meter data.")
    chart_data = filtered_df[["timestamp", "actual_kwh", "predicted_kwh"]].set_index("timestamp")
    st.line_chart(chart_data)
    
    if anomalies_count > 0:
        st.subheader("Candidate deviations in the synthetic demo")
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
        st.markdown("Compare synthetic demo consumption and candidate residuals across the four example zones.")
        zone_summary = df.groupby("zone").agg(
            Total_kWh=("actual_kwh", "sum"),
            Anomalies=("flagged_anomaly", "sum")
        ).reset_index()
        zone_wastage = df[df["flagged_anomaly"] == 1].groupby("zone")["residual_error"].sum().reset_index()
        zone_wastage.columns = ["zone", "Residual_kWh_demo"]
        zone_summary = pd.merge(zone_summary, zone_wastage, on="zone", how="left").fillna(0)
        st.bar_chart(zone_summary.set_index("zone")[["Total_kWh", "Residual_kWh_demo"]])

# --- TAB 2 ---
with tab3:
    st.subheader("Synthetic candidate alert review")
    anomalies_only = filtered_df[filtered_df["flagged_anomaly"] == 1]
    
    if len(anomalies_only) == 0:
        st.success("No candidate deviations are flagged in the selected synthetic sample.")
    else:
        for idx, row in anomalies_only.head(5).iterrows():
            waste = row['residual_error']
            cost_inr = round(waste * TARIFF_INR_PER_KWH, 2)
            with st.expander(f"⚠️ Candidate deviation: {row['zone']} at {row['timestamp']} | Residual: +{waste} kWh"):
                st.markdown(f"**Actual Load:** `{row['actual_kwh']} kWh` | **Expected Forecast:** `{row['predicted_kwh']} kWh`")
                st.warning(f"**Candidate deviation:** The demo reading is `{round((row['residual_error']/max(row['predicted_kwh'], 1))*100, 1)}%` above its saved baseline. The data does not establish the cause.")
                st.info(f"**Illustrative estimate:** ₹{cost_inr} at the demo tariff for a {waste} kWh residual. This is not a verified loss or saving.")
                st.caption("Review occupancy, schedules, equipment and meter quality before interpreting an alert. This prototype sends no BMS command.")

# --- TAB 3: REAL-METER REPLAY WITH SIMULATED SCENARIO OVERLAY ---
with tab1:
    st.subheader("Meter replay and what-if simulator")
    st.caption("The default run replays a real historical I-BLEND building meter. Simulated faults appear only as overlays on the measured series.")
    replay_mode = st.radio(
        "Simulation input",
        ["Real I-BLEND sample", "Upload I-BLEND building CSV", "Synthetic campus demo"],
        horizontal=True,
        key="simulation_input_mode",
    )

    source_data = None
    source_id = None
    if replay_mode == "Synthetic campus demo":
        source_data = filtered_df[["timestamp", "actual_kwh", "predicted_kwh"]].sort_values("timestamp").reset_index(drop=True)
        if source_data.empty:
            st.warning("No synthetic records fall within the selected date range.")
            source_data = None
        else:
            source_data = source_data.rename(columns={"actual_kwh": "measured", "predicted_kwh": "baseline"})
            source_data["unit"] = "kWh per hour"
            source_id = f"synthetic:{selected_zone}:{len(source_data)}"
            origin_label = "Synthetic campus demo"
    elif replay_mode == "Real I-BLEND sample":
        try:
            source_data = iblend_sample.copy()
            origin_label = "Historical I-BLEND Academic building meter"
            source_id = "iblend-academic-sample"
        except Exception as exc:
            st.error(f"Could not load the bundled I-BLEND sample: {exc}")
    else:
        uploaded_meter = st.file_uploader("Upload one I-BLEND building energy CSV", type=["csv"], key="sim_iblend_upload")
        if uploaded_meter is None:
            st.info("Choose a single-building I-BLEND CSV to start the real-meter replay. The bundled sample remains available in the first option.")
        else:
            try:
                source_data = read_iblend_csv(uploaded_meter.getvalue())
                source_id = f"upload:{uploaded_meter.name}:{len(source_data)}"
                origin_label = f"Uploaded I-BLEND file: {uploaded_meter.name}"
            except Exception as exc:
                st.error(f"Could not read this file as an I-BLEND energy CSV: {exc}")

    if source_data is not None:
        if replay_mode != "Synthetic campus demo":
            source_data = source_data[["timestamp", "power_kw"]].rename(columns={"power_kw": "measured"})
            source_data["baseline"] = source_data["measured"].rolling(15, min_periods=1).median().shift(1)
            source_data["baseline"] = source_data["baseline"].fillna(source_data["measured"])
        if "replay_source_id" not in st.session_state or st.session_state.replay_source_id != source_id:
            st.session_state.replay_source_id = source_id
            st.session_state.replay_index = min(59, len(source_data) - 1)

        if replay_mode == "Synthetic campus demo":
            st.caption("Synthetic source: generated campus hourly values. Use this mode to compare an artificial fault with the saved demo baseline.")
            fault_options = {"No overlay": 0.0, "+10 kWh per hour": 10.0, "+25 kWh per hour": 25.0, "+50 kWh per hour": 50.0}
        else:
            st.caption(f"Measured source: {origin_label}. {len(source_data):,} records at one-minute intervals, {source_data['timestamp'].min():%d %b %Y} to {source_data['timestamp'].max():%d %b %Y} (Asia/Kolkata).")
            st.markdown("[I-BLEND official dataset record (CC0)](https://doi.org/10.6084/m9.figshare.6007637.v1)")
            fault_options = {"No simulated fault": 0.0, "Add +5 kW scenario": 5.0, "Add +15 kW scenario": 15.0, "Add +30 kW scenario": 30.0}

        chosen_fault = st.selectbox("What-if fault overlay", list(fault_options), key=f"simulation_fault_select_{source_id}")
        fault_value = fault_options[chosen_fault]
        button_col, auto_col, reset_col = st.columns([1.2, 1, 1])
        with button_col:
            step_now = st.button("⏭ Step one recorded interval", use_container_width=True)
        with auto_col:
            auto_replay = st.toggle("▶ Auto replay", value=False)
        with reset_col:
            reset_replay = st.button("↺ Restart replay", use_container_width=True)

        if reset_replay:
            st.session_state.replay_index = min(59, len(source_data) - 1)
        elif (step_now or auto_replay) and st.session_state.replay_index < len(source_data) - 1:
            st.session_state.replay_index += 1

        idx = st.session_state.replay_index
        current = source_data.iloc[idx]
        measured_value = float(current["measured"])
        baseline_value = float(current["baseline"])
        scenario_value = measured_value + fault_value
        timestamp = current["timestamp"]
        unit = "kWh" if replay_mode == "Synthetic campus demo" else "kW"
        measurement_name = "Synthetic hourly value" if replay_mode == "Synthetic campus demo" else "Measured meter power"
        status_limit = max(5.0, abs(baseline_value) * 0.15) if replay_mode == "Synthetic campus demo" else max(2.0, abs(baseline_value) * 0.15)
        chart_window = source_data.iloc[max(0, idx - 119):idx + 1].copy()
        chart_window["What-if scenario"] = chart_window["measured"] + fault_value
        chart_window = chart_window.set_index("timestamp")[["measured", "baseline", "What-if scenario"]]
        if replay_mode == "Synthetic campus demo":
            chart_window = chart_window.rename(columns={"measured": "Synthetic demo (kWh/hour)", "baseline": "Saved demo baseline (kWh/hour)"})
        else:
            chart_window = chart_window.rename(columns={"measured": "Measured I-BLEND power (kW)", "baseline": "15-interval rolling median (kW)"})

        k1, k2, k3, k4 = st.columns(4)
        k1.metric(measurement_name, f"{measured_value:,.2f} {unit}", help="Value read from the selected source record.")
        k2.metric("Rolling reference", f"{baseline_value:,.2f} {unit}")
        k3.metric("Simulated overlay", f"+{fault_value:,.1f} {unit}")
        k4.metric("What-if value", f"{scenario_value:,.2f} {unit}", delta=f"{scenario_value - baseline_value:+.2f} vs reference", delta_color="inverse")

        candidate = scenario_value > baseline_value + status_limit
        if candidate:
            st.warning(f"What-if scenario exceeds the demonstration threshold at {timestamp:%d %b %Y, %H:%M IST}. This is a simulated overlay, not a verified fault.")
        else:
            st.success(f"Replay at {timestamp:%d %b %Y, %H:%M IST}. The selected scenario is within the demonstration threshold.")

        st.line_chart(chart_window, height=360)
        if replay_mode == "Synthetic campus demo":
            st.caption("The source and injected fault are synthetic demonstration values. No meter, equipment, or BMS is connected.")
        else:
            st.caption("The meter trace and rolling reference come from recorded I-BLEND readings. Only the what-if fault overlay is synthetic. The replay is historical, not live, and sends no commands to equipment.")
        st.progress(idx / max(1, len(source_data) - 1), text=f"Recorded interval {idx + 1:,} of {len(source_data):,}")
        if auto_replay and idx < len(source_data) - 1:
            time.sleep(0.5)
            st.rerun()
