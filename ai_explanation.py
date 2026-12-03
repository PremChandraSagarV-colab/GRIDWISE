"""Conservative explanations for candidate deviations in the synthetic demo."""

import pandas as pd

DEMO_TARIFF_INR_PER_KWH = 12.0


def load_anomaly_data(filepath="anomaly_detection_results.csv"):
    frame = pd.read_csv(filepath)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    return frame


def generate_rule_based_context(row):
    actual = float(row["actual_kwh"])
    predicted = float(row["predicted_kwh"])
    residual = float(row["residual_error"])
    return {
        "zone": row["zone"],
        "timestamp": str(row["timestamp"]),
        "actual_kwh": actual,
        "predicted_kwh": predicted,
        "residual_error_kwh": residual,
        "deviation_pct": round(((actual - predicted) / max(abs(predicted), 1.0)) * 100, 1),
        "demo_label": row.get("anomaly_type", "Unknown"),
        "data_origin": "synthetic demonstration data",
    }


def format_ai_prompt(context):
    return (
        "Describe this as a candidate deviation in synthetic demonstration data. "
        "State the measured values and residual. Do not infer a physical cause, claim waste or savings, "
        "or recommend switching equipment off. Ask the reader to verify the reading, meter quality, "
        "occupancy and operating schedule before drawing a conclusion.\n"
        f"Zone: {context['zone']}\n"
        f"Timestamp: {context['timestamp']}\n"
        f"Observed energy per interval: {context['actual_kwh']:.2f} kWh\n"
        f"Saved baseline: {context['predicted_kwh']:.2f} kWh\n"
        f"Residual: {context['residual_error_kwh']:.2f} kWh ({context['deviation_pct']:.1f}%)\n"
        f"Synthetic scenario label: {context['demo_label']}"
    )


def mock_ai_response_generator(context):
    residual = context["residual_error_kwh"]
    estimate = residual * DEMO_TARIFF_INR_PER_KWH
    return (
        "--- GRIDWISE CANDIDATE DEVIATION ---\n"
        f"Zone: {context['zone']} | Timestamp: {context['timestamp']}\n"
        f"Observed: {context['actual_kwh']:.2f} kWh per interval\n"
        f"Saved baseline: {context['predicted_kwh']:.2f} kWh per interval\n"
        f"Residual: {residual:.2f} kWh ({context['deviation_pct']:.1f}%)\n\n"
        "Interpretation: This is a synthetic demo candidate, not a confirmed fault or evidence of waste.\n"
        f"Illustrative cost only: ₹{estimate:,.2f} at the demo assumption of ₹{DEMO_TARIFF_INR_PER_KWH:g}/kWh.\n"
        "Review the source reading, meter quality, occupancy and schedule before deciding on an action.\n"
        "No equipment-control command is available in this prototype.\n"
        "------------------------------------"
    )


def run_explanation_pipeline():
    frame = load_anomaly_data()
    candidates = frame[frame["flagged_anomaly"] == 1].head(3)
    reports = [mock_ai_response_generator(generate_rule_based_context(row)) for _, row in candidates.iterrows()]
    output = "\n\n".join(reports) if reports else "No candidate deviations were present in the saved demo results."
    with open("ai_generated_explanations.txt", "w", encoding="utf-8") as stream:
        stream.write(output)
    print(f"Wrote {len(reports)} synthetic demo candidate explanations.")


if __name__ == "__main__":
    run_explanation_pipeline()
