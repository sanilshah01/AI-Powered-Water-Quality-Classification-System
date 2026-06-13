from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import os
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    PageBreak
)

from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors

from io import BytesIO
from flask import send_file
import pandas as pd

app = Flask(__name__)

MODEL_PATH  = os.path.join(os.path.dirname(__file__), "model", "best_rf_model.joblib")
SCALER_PATH = os.path.join(os.path.dirname(__file__), "model", "scaler.joblib")

model  = None
scaler = None
feature_importance = None

def load_model():
    global model, scaler, feature_importance

    # Load model
    try:
        model = joblib.load(MODEL_PATH)
        print("[INFO] Model loaded successfully.")
    except Exception as e:
        print(f"[ERROR] Could not load model: {e}")
        model = None

    # Load scaler (optional — only used if the file exists)
    if os.path.exists(SCALER_PATH):
        try:
            scaler = joblib.load(SCALER_PATH)
            print("[INFO] Scaler loaded successfully.")
            print("[INFO] Predictions will use StandardScaler.")
        except Exception as e:
            print(f"[ERROR] Could not load scaler: {e}")
            scaler = None
    else:
        print("[WARN] No scaler file found at model/scaler.joblib — inputs will NOT be scaled.")

    try:
        feature_importance = pd.read_csv(
            os.path.join(
                os.path.dirname(__file__),
                "model",
                "feature_importance.csv"
            )
        )

        print("[INFO] Feature importance loaded")

    except Exception as e:
        print(f"[ERROR] Could not load feature importance: {e}")

load_model()

# Exact feature order as in training data (is_safe is the target, excluded)
FEATURES = [
    "aluminium",
    "ammonia",
    "arsenic",
    "barium",
    "cadmium",
    "chloramine",
    "chromium",
    "copper",
    "flouride",
    "bacteria",
    "viruses",
    "lead",
    "nitrates",
    "nitrites",
    "mercury",
    "perchlorate",
    "radium",
    "selenium",
    "silver",
    "uranium",
]

# Metadata: label, unit, placeholder, danger threshold, safe_max for UI range hint
FEATURE_META = {
    "aluminium":   {"label": "Aluminium",   "unit": "mg/L",  "placeholder": "e.g. 1.4",    "danger": 2.8,  "icon": "⚗️"},
    "ammonia":     {"label": "Ammonia",     "unit": "mg/L",  "placeholder": "e.g. 16.0",   "danger": 32.5, "icon": "🧪"},
    "arsenic":     {"label": "Arsenic",     "unit": "mg/L",  "placeholder": "e.g. 0.005",  "danger": 0.01, "icon": "☠️"},
    "barium":      {"label": "Barium",      "unit": "mg/L",  "placeholder": "e.g. 1.0",    "danger": 2.0,  "icon": "🔬"},
    "cadmium":     {"label": "Cadmium",     "unit": "mg/L",  "placeholder": "e.g. 0.003",  "danger": 0.005,"icon": "⚠️"},
    "chloramine":  {"label": "Chloramine",  "unit": "mg/L",  "placeholder": "e.g. 2.0",    "danger": 4.0,  "icon": "🧴"},
    "chromium":    {"label": "Chromium",    "unit": "mg/L",  "placeholder": "e.g. 0.05",   "danger": 0.1,  "icon": "🌋"},
    "copper":      {"label": "Copper",      "unit": "mg/L",  "placeholder": "e.g. 0.6",    "danger": 1.3,  "icon": "🟤"},
    "flouride":    {"label": "Fluoride",    "unit": "mg/L",  "placeholder": "e.g. 0.8",    "danger": 1.5,  "icon": "💧"},
    "bacteria":    {"label": "Bacteria",    "unit": "count", "placeholder": "e.g. 0",      "danger": 0,    "icon": "🦠"},
    "viruses":     {"label": "Viruses",     "unit": "count", "placeholder": "e.g. 0",      "danger": 0,    "icon": "🔴"},
    "lead":        {"label": "Lead",        "unit": "mg/L",  "placeholder": "e.g. 0.008",  "danger": 0.015,"icon": "🩶"},
    "nitrates":    {"label": "Nitrates",    "unit": "mg/L",  "placeholder": "e.g. 5.0",    "danger": 10.0, "icon": "🌿"},
    "nitrites":    {"label": "Nitrites",    "unit": "mg/L",  "placeholder": "e.g. 0.5",    "danger": 1.0,  "icon": "🌱"},
    "mercury":     {"label": "Mercury",     "unit": "mg/L",  "placeholder": "e.g. 0.001",  "danger": 0.002,"icon": "🌡️"},
    "perchlorate": {"label": "Perchlorate", "unit": "mg/L",  "placeholder": "e.g. 28.0",   "danger": 56.0, "icon": "⚡"},
    "radium":      {"label": "Radium",      "unit": "pCi/L", "placeholder": "e.g. 2.5",    "danger": 5.0,  "icon": "☢️"},
    "selenium":    {"label": "Selenium",    "unit": "mg/L",  "placeholder": "e.g. 0.25",   "danger": 0.5,  "icon": "💊"},
    "silver":      {"label": "Silver",      "unit": "mg/L",  "placeholder": "e.g. 0.05",   "danger": 0.1,  "icon": "🪙"},
    "uranium":     {"label": "Uranium",     "unit": "mg/L",  "placeholder": "e.g. 0.15",   "danger": 0.3,  "icon": "☣️"},
}

def violates_safety_limits(values):
    dangerous = []

    for i, feat in enumerate(FEATURES):

        threshold = FEATURE_META[feat]["danger"]

        if values[i] > threshold:
            dangerous.append({
                "feature": FEATURE_META[feat]["label"],
                "value": values[i],
                "threshold": threshold,
                "unit": FEATURE_META[feat]["unit"]
            })

    return dangerous

def calculate_water_score(values):

    score = 100

    for i, feat in enumerate(FEATURES):

        value = values[i]
        threshold = FEATURE_META[feat]["danger"]

        # Special handling for Fluoride
        if feat == "flouride":

            if 0.5 <= value <= 1.0:
                pass

            elif 0.3 <= value < 0.5:
                score -= 3

            elif 1.0 < value <= 1.5:
                score -= 3

            else:
                score -= 10

        # Special handling for Chloramine
        elif feat == "chloramine":

            if 1.0 <= value <= 3.0:
                pass

            elif 0.5 <= value < 1.0:
                score -= 2

            elif 3.0 < value <= 4.0:
                score -= 2

            else:
                score -= 8

        # Bacteria and Viruses
        elif feat in ["bacteria", "viruses"]:

            if value > 0:
                score -= 25

        # All other contaminants
        else:

            if threshold > 0:

                percentage = value / threshold

                if percentage > 1:
                    score -= 20

                elif percentage > 0.8:
                    score -= 8

                elif percentage > 0.5:
                    score -= 4

    score = max(0, min(100, score))

    return round(score)

@app.route("/download_report", methods=["POST"])
def download_report():

    try:

        data = request.get_json()

        buffer = BytesIO()

        doc = SimpleDocTemplate(buffer)

        styles = getSampleStyleSheet()

        elements = []

        title = Paragraph(
            "Water Quality Analysis Report",
            styles["Title"]
        )

        elements.append(title)

        elements.append(Spacer(1, 20))

        prediction = data.get("label", "N/A")
        score = data.get("water_score", "N/A")
        quality = data.get("quality_level", "N/A")

        elements.append(
            Paragraph(
                f"<b>Prediction:</b> {prediction}",
                styles["Normal"]
            )
        )

        elements.append(
            Paragraph(
                f"<b>Water Quality Score:</b> {score}/100",
                styles["Normal"]
            )
        )

        elements.append(
            Paragraph(
                f"<b>Quality Level:</b> {quality}",
                styles["Normal"]
            )
        )

        elements.append(Spacer(1, 15))

        elements.append(
            Paragraph(
                "<b>Input Parameters</b>",
                styles["Heading2"]
            )
        )

        inputs = data.get("inputs", {})

        for key, value in inputs.items():

            elements.append(
                Paragraph(
                    f"{key}: {value}",
                    styles["Normal"]
                )
            )

        elements.append(Spacer(1, 15))

        elements.append(
            Paragraph(
                "<b>Exceeded Parameters</b>",
                styles["Heading2"]
            )
        )

        flagged = data.get("flagged", [])

        if len(flagged) == 0:

            elements.append(
                Paragraph(
                    "No parameters exceeded WHO limits.",
                    styles["Normal"]
                )
            )

        else:

            for item in flagged:

                elements.append(
                    Paragraph(
                        f"{item['label']} = {item['value']} "
                        f"(Threshold: {item['threshold']})",
                        styles["Normal"]
                    )
                )

        elements.append(Spacer(1, 15))

        elements.append(
            Paragraph(
                "<b>Top Influential Features</b>",
                styles["Heading2"]
            )
        )

        features = data.get("top_features", [])

        for feature in features:

            elements.append(
                Paragraph(
                    f"{feature['Feature']} : "
                    f"{round(feature['Importance']*100,2)}%",
                    styles["Normal"]
                )
            )

        doc.build(elements)

        buffer.seek(0)

        return send_file(
            buffer,
            as_attachment=True,
            download_name="Water_Quality_Report.pdf",
            mimetype="application/pdf"
        )

    except Exception as e:

        return jsonify({
            "error": str(e)
        }), 500

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", features=FEATURES, meta=FEATURE_META)


@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({"error": "Model not loaded. Ensure best_rf_model.joblib is in the /model directory."}), 500

    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "No data received."}), 400

        values = []
        for feat in FEATURES:
            raw = data.get(feat)
            if raw is None or str(raw).strip() == "":
                return jsonify({"error": f"Missing value for: {FEATURE_META[feat]['label']}"}), 400
            try:
                value = float(raw)

                if value < 0:
                    return jsonify({
                        "error": f"{FEATURE_META[feat]['label']} cannot be negative."
                    }), 400

                values.append(value)
            except (ValueError, TypeError):
                return jsonify({"error": f"Invalid numeric value for: {FEATURE_META[feat]['label']}"}), 400

        input_array = np.array(values).reshape(1, -1)
        water_score = calculate_water_score(values)

        if water_score >= 90:
            score_message = "Water quality is excellent and suitable for drinking."

        elif water_score >= 80:
            score_message = "Water quality is good with minimal contamination risk."

        elif water_score >= 65:
            score_message = "Water quality is acceptable but some parameters are approaching limits."

        elif water_score >= 40:
            score_message = "Water quality is poor and should be monitored carefully."

        else:
            score_message = "Water quality is very poor and not recommended for consumption."   

        # Scale features if a scaler was loaded
        if scaler is not None:
            input_array = scaler.transform(input_array)
        else:
            print("[WARN] Predicting without scaling — results may be inaccurate.")

        dangerous_parameters = violates_safety_limits(values)
        if water_score >= 90:
            quality_level = "EXCELLENT"

        elif water_score >= 80:
            quality_level = "GOOD"

        elif water_score >= 65:
            quality_level = "FAIR"

        elif water_score >= 40:
            quality_level = "POOR"

        else:
            quality_level = "VERY POOR"

        if len(dangerous_parameters) > 0:

            prediction = 0
            confidence = 100.0

        else:

            prediction = int(model.predict(input_array)[0])

            confidence = None

            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(input_array)[0]
                confidence = round(float(max(proba)) * 100, 1)

        # Flag which parameters exceed danger thresholds
        flagged = []

        for item in dangerous_parameters:
            flagged.append({
                "label": item["feature"],
                "value": item["value"],
                "unit": item["unit"],
                "threshold": item["threshold"]
            })

        inputs_summary = {
            FEATURE_META[f]["label"]: f"{values[i]} {FEATURE_META[f]['unit']}"
            for i, f in enumerate(FEATURES)
        }

        return jsonify({
            "prediction": prediction,
            "label": "SAFE" if prediction == 1 else "UNSAFE",
            "confidence": confidence,
            "top_features": feature_importance.head(5).to_dict(
                orient="records"
            ),
            "flagged": flagged,
            "unsafe_reason": (
                "One or more parameters exceed WHO safety limits."
                if len(flagged) > 0
                else None
            ),
            "water_score": water_score,
            "quality_level": quality_level,
            "score_message": score_message,
            "inputs": inputs_summary,
        })

    except Exception as e:
        return jsonify({"error": f"Prediction error: {str(e)}"}), 500


if __name__ == "__main__":
    app.run(debug=True, port=5000)