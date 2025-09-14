import joblib
import numpy as np
from flask import Flask, request, jsonify, render_template
from werkzeug.middleware.proxy_fix import ProxyFix
import os
import traceback
import ast
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__, template_folder=os.path.join(BASE_DIR, "../templates"))
app.wsgi_app = ProxyFix(app.wsgi_app)

# Load models safely
try:
    m1 = joblib.load(os.path.join(BASE_DIR, "../Models/best_logistic_model.pkl"))
except Exception as e:
    print("Error loading best_logistic_model.pkl:", e)
    print(traceback.format_exc())
    m1 = None




@app.route("/")
def index():
    try:
        return render_template("index.html")
    except Exception as e:
        return f"Error loading template: {e}", 500


@app.route("/predict", methods=['POST'])
def predict():
    if not all([m1]):
        return jsonify({"error": "Models not loaded"}), 500

    feature_names = [
    "danceability", "energy", "key", "loudness", "mode", "speechiness",
    "acousticness", "instrumentalness", "liveness", "valence", "tempo",
    "duration_ms", "time_signature", "chorus_hit", "sections",
    "timeLine_2","timeLine_3","timeLine_4","timeLine_5","timeLine_6"
]

    try:
        features = list()
        val = list(request.form.values())
        for x in range(len(val)):
            try:
                features.append(float(val[x]))
            except:
                features.extend(ast.literal_eval(val[x]))
        features_df = pd.DataFrame([features], columns=feature_names)
        pred1 = float(m1.predict(features_df)[0])
        return jsonify([pred1])
    except Exception as e:
        print("Prediction error:", e)
        print(traceback.format_exc())
        return jsonify({"error": str(e)}), 500


# Note: Remove app.run() on Vercel serverless
if __name__ == "__main__":
    app.run(host="0.0.0.0", debug=True)
