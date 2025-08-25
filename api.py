"""Simple Flask API to serve anomaly scores from the trained IsolationForest model."""
import os
import joblib
import numpy as np
from flask import Flask, request, jsonify

app = Flask(__name__)
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(PROJECT_ROOT, "model.joblib")
MODEL = None
MODEL_RAW_MIN = None
MODEL_RAW_MAX = None


def load_model():
    global MODEL
    global MODEL, MODEL_RAW_MIN, MODEL_RAW_MAX
    if MODEL is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Model file not found at {MODEL_PATH}. Run train.py first.")
        payload = joblib.load(MODEL_PATH)
        # payload may be either the raw model (old) or dict with calibration (new)
        if isinstance(payload, dict) and "model" in payload:
            MODEL = payload["model"]
            MODEL_RAW_MIN = float(payload.get("raw_min", 0.0))
            MODEL_RAW_MAX = float(payload.get("raw_max", 0.0))
        else:
            MODEL = payload
            MODEL_RAW_MIN = None
            MODEL_RAW_MAX = None
    return MODEL


def compute_anomaly_score(model, X):
    # model.decision_function: higher => more normal.
    raw = model.decision_function(X)
    # Prefer using saved calibration min/max from training so single-record scaling is meaningful
    global MODEL_RAW_MIN, MODEL_RAW_MAX
    if MODEL_RAW_MIN is not None and MODEL_RAW_MAX is not None and MODEL_RAW_MAX != MODEL_RAW_MIN:
        rmax = MODEL_RAW_MAX
        rmin = MODEL_RAW_MIN
    else:
        rmax = float(raw.max())
        rmin = float(raw.min())

    if rmax == rmin:
        return np.ones(len(raw)) * 0.5
    scores = (rmax - raw) / (rmax - rmin)
    scores = np.clip(scores, 0.0, 1.0)
    return scores


@app.route("/predict", methods=["POST"])
def predict():
    model = load_model()
    payload = request.get_json()
    if payload is None:
        return jsonify({"error": "Invalid JSON"}), 400

    # support single record or list
    single = False
    if isinstance(payload, dict):
        data = [payload]
        single = True
    elif isinstance(payload, list):
        data = payload
    else:
        return jsonify({"error": "JSON must be object or list of objects"}), 400

    required = ["temperature", "humidity", "sound_volume"]
    X = []
    for i, rec in enumerate(data):
        if not all(k in rec for k in required):
            return jsonify({"error": f"Missing fields in record {i}; required: {required}"}), 400
        try:
            vals = [float(rec[k]) for k in required]
        except Exception:
            return jsonify({"error": f"Malformed values in record {i}."}), 400
        X.append(vals)

    X = np.array(X)
    scores = compute_anomaly_score(model, X)
    results = []
    for s in scores:
        results.append({"anomaly_score": float(s), "is_anomaly": bool(s > 0.5)})

    return jsonify(results[0] if single else results)


if __name__ == "__main__":
    # load model at startup if available
    try:
        load_model()
        print("Model loaded.")
    except FileNotFoundError:
        print("Model not found. Run train.py to create model.joblib before starting the API.")

    app.run(host="0.0.0.0", port=5000)
