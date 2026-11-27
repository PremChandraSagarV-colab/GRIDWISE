import pandas as pd
import json

def load_anomaly_data(filepath="anomaly_detection_results.csv"):
    df = pd.read_csv(filepath)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df

def generate_rule_based_context(row):
    """
    Constructs detailed diagnostic context from model output residuals.
    """
    actual = row["actual_kwh"]
    predicted = row["predicted_kwh"]
    residual = row["residual_error"]
    zone = row["zone"]
    hour = row["timestamp"].hour
    anomaly_type = row["anomaly_type"]
    
    pct_deviation = round(((actual - predicted) / max(predicted, 1.0)) * 100, 1)
    
    context = {
        "zone": zone,
        "timestamp": str(row["timestamp"]),
        "hour": hour,
        "actual_kwh": actual,
        "predicted_kwh": predicted,
        "residual_error_kwh": residual,
        "deviation_pct": pct_deviation,
        "ground_truth_type": anomaly_type
    }
    return context

def format_ai_prompt(context):
    """
    Formats structured data into a prompt for Hugging Face / LLM models.
    """
    prompt = f"""
    [ENERGY ANOMALY SYSTEM ALERT]
    Zone: {context['zone']}
    Time: {context['timestamp']} (Hour: {context['hour']}:00)
    Actual Consumption: {context['actual_kwh']} kWh
    Baseline Forecast: {context['predicted_kwh']} kWh
    Excess Wastage Residual: +{context['residual_error_kwh']} kWh ({context['deviation_pct']}% above expected baseline)

    Task: Provide a concise 3-part facility management breakdown:
    1. DIAGNOSIS: Explain likely physical causes (e.g., HVAC left running, lighting circuit fault, equipment spike).
    2. FINANCIAL IMPACT: Estimated cost waste assuming $0.15/kWh utility tariff.
    3. RECOMMENDED ACTION: Immediate plain-language instruction for non-technical facility personnel.
    """
    return prompt

def mock_ai_response_generator(context):
    """
    Fallback explanation generator that simulates LLM response structure offline.
    Can be seamlessly routed to transformers / OpenAI / Ollama.
    """
    actual = context["actual_kwh"]
    predicted = context["predicted_kwh"]
    waste_kwh = context["residual_error_kwh"]
    cost_impact = round(waste_kwh * 0.15, 2)
    zone = context["zone"]
    hour = context["hour"]

    if 0 <= hour <= 5:
        diagnosis = f"Unscheduled overnight energy draw detected in {zone}. Consumption is {context['deviation_pct']}% above baseline, indicating central AC units or high-power laboratory/facility equipment were left running outside operational hours."
        action = f"Dispatch overnight campus security or automated BMS control to verify and switch off sub-breakers in {zone}."
    elif context['deviation_pct'] > 80:
        diagnosis = f"Critical load spike in {zone}. Current consumption reached {actual} kWh against an expected load of {predicted} kWh, suggesting a potential short-circuit fault, heavy equipment startup surge, or simultaneous appliance overload."
        action = f"Inspect main distribution panel for {zone} immediately to clear thermal overload risks."
    else:
        diagnosis = f"Sustained upward baseline drift in {zone}. Unexplained continuous overhead draw of +{waste_kwh} kWh above historical target."
        action = f"Schedule preventive maintenance on compressor units and auxiliary refrigeration circuits in {zone}."

    explanation = f"""
--- GRIDWISE AI DIAGNOSTIC REPORT ---
📍 Location: {zone} | 🕒 Timestamp: {context['timestamp']}
⚠️ Severity: CRITICAL (+{waste_kwh} kWh waste detected)

1. DIAGNOSIS:
   {diagnosis}

2. ESTIMATED FINANCIAL & ENERGY IMPACT:
   - Excess Energy Wasted: {waste_kwh} kWh
   - Estimated Single-Event Cost Impact: ${cost_impact} USD

3. RECOMMENDED ACTION:
   {action}
-------------------------------------
"""
    return explanation

def run_explanation_pipeline():
    df = load_anomaly_data()
    anomalies = df[df["flagged_anomaly"] == 1]
    
    print(f"Loaded {len(df)} records. Found {len(anomalies)} flagged anomalies.\n")
    
    reports = []
    # Generate explanations for up to 3 flagged anomalies as demonstration
    sample_anomalies = anomalies.head(3)
    
    for idx, row in sample_anomalies.iterrows():
        ctx = generate_rule_based_context(row)
        prompt = format_ai_prompt(ctx)
        report = mock_ai_response_generator(ctx)
        reports.append(report)
        print(report)
        
    with open("ai_generated_explanations.txt", "w", encoding="utf-8") as f:
        f.write("\n\n".join(reports))
        
    print("AI Explanation reports exported to 'ai_generated_explanations.txt'!")

if __name__ == "__main__":
    run_explanation_pipeline()