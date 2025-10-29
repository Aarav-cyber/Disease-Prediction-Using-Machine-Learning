# ...existing code...
from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import os
import numpy as np

app = Flask(__name__)
CORS(app)

# helper to load pickle if exists
def load_pickle(fname):
    if not os.path.exists(fname):
        return None
    try:
        with open(fname, "rb") as f:
            return pickle.load(f)
    except Exception as e:
        # Log error and return None so server still runs
        import traceback
        print(f"Failed to load pickle '{fname}': {e}")
        traceback.print_exc()
        return None

# load models and optional scalers (place pickles in same folder or adjust path)
diabetes_model = load_pickle("models\diabetes_model.pkl")
diabetes_scaler = load_pickle("models\diabetes_scaler.pkl")

heart_model = load_pickle("models\heart_model.pkl")
heart_scaler = load_pickle("models\heart_scaler.pkl")

parkinson_model = load_pickle("models\parkinson_model.pkl")
parkinson_scaler = load_pickle("models\parkinson_scaler.pkl")

# expected input lengths (adjust if your feature counts differ)
EXPECTED_LENGTH = {
    "diabetes": 8,
    "heart": 13,
    "parkinson": 22
}

def do_predict(model, scaler, features):
    arr = np.asarray(features).reshape(1, -1)
    if scaler is not None:
        arr = scaler.transform(arr)
    pred = int(model.predict(arr)[0])
    prob = None
    if hasattr(model, "predict_proba"):
        prob = model.predict_proba(arr).tolist()[0]
    return pred, prob

def validate_request_json(req_json, key="input", expected_len=None):
    if not req_json:
        return False, "Empty JSON body"
    if key not in req_json:
        return False, f"JSON must contain key '{key}' with an array of feature values"
    features = req_json[key]
    if not isinstance(features, (list, tuple)):
        return False, "Input must be a list/array of numeric features"
    if expected_len is not None and len(features) != expected_len:
        return False, f"Expected {expected_len} features, got {len(features)}"
    return True, None

@app.route("/", methods=["GET"])
def index():
    return jsonify({
        "message": "Models available: /predict/diabetes, /predict/heart, /predict/parkinson",
        "note": "POST JSON: {\"input\": [feature1, feature2, ...]}"
    })

@app.route("/predict/diabetes", methods=["POST"])
def predict_diabetes():
    if diabetes_model is None:
        return jsonify({"error": "diabetes_model.pkl not found on server"}), 500
    req = request.get_json()
    ok, err = validate_request_json(req, expected_len=EXPECTED_LENGTH["diabetes"])
    if not ok:
        return jsonify({"error": err}), 400
    pred, prob = do_predict(diabetes_model, diabetes_scaler, req["input"])
    return jsonify({"model": "diabetes", "prediction": pred, "probability": prob})

@app.route("/predict/heart", methods=["POST"])
def predict_heart():
    if heart_model is None:
        return jsonify({"error": "heart_model.pkl not found on server"}), 500
    req = request.get_json()
    ok, err = validate_request_json(req, expected_len=EXPECTED_LENGTH["heart"])
    if not ok:
        return jsonify({"error": err}), 400
    pred, prob = do_predict(heart_model, heart_scaler, req["input"])
    return jsonify({"model": "heart", "prediction": pred, "probability": prob})

@app.route("/predict/parkinson", methods=["POST"])
def predict_parkinson():
    if parkinson_model is None:
        return jsonify({"error": "parkinson_model.pkl not found on server"}), 500
    req = request.get_json()
    ok, err = validate_request_json(req, expected_len=EXPECTED_LENGTH["parkinson"])
    if not ok:
        return jsonify({"error": err}), 400
    pred, prob = do_predict(parkinson_model, parkinson_scaler, req["input"])
    return jsonify({"model": "parkinson", "prediction": pred, "probability": prob})

if __name__ == "__main__":
    # production: use a WSGI server (gunicorn) or set debug=False
    app.run(host="0.0.0.0", port=5000, debug=True)
# ...existing code...