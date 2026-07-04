"""
Flask Web Dashboard — 3 Health Datasets
========================================
Routes:
  /           → Landing page (select dataset)
  /diabetes   → Diabetes dashboard
  /heart      → Heart disease dashboard
  /chronic    → Chronic kidney disease dashboard
  /imbalance  → Chi tiết xử lý mất cân bằng dữ liệu
"""

import os
import sys
import json
import pickle
import numpy as np
from flask import Flask, render_template, jsonify, request, send_from_directory

sys.stdout.reconfigure(encoding="utf-8")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__, template_folder=os.path.join(BASE_DIR, "templates"),
            static_folder=os.path.join(BASE_DIR, "static"))

PLOT_DIR = os.path.join(BASE_DIR, "plots")
RESULT_DIR = os.path.join(BASE_DIR, "results")
MODEL_DIR = os.path.join(BASE_DIR, "models")

DATASET_KEYS = ["diabetes", "heart", "chronic"]


def load_summary(ds_key):
    with open(os.path.join(RESULT_DIR, ds_key, "summary.json"), encoding="utf-8") as f:
        return json.load(f)


def load_model(ds_key, name):
    safe = name.replace(" ", "_")
    p = os.path.join(MODEL_DIR, ds_key, f"{safe}.pkl")
    if os.path.exists(p):
        with open(p, "rb") as f:
            return pickle.load(f)
    return None


# ── Routes ──
@app.route("/")
def index():
    summaries = {}
    for key in DATASET_KEYS:
        summaries[key] = load_summary(key)
    return render_template("index.html", summaries=summaries)


@app.route("/diabetes")
def diabetes():
    s = load_summary("diabetes")
    return render_template("diabetes.html", summary=s)


@app.route("/heart")
def heart():
    s = load_summary("heart")
    return render_template("heart.html", summary=s)


@app.route("/chronic")
def chronic():
    s = load_summary("chronic")
    return render_template("chronic.html", summary=s)


@app.route("/imbalance")
def imbalance():
    summaries = {}
    chart_data = {"diabetes": {}, "heart": {}, "chronic": {}}
    for key in DATASET_KEYS:
        s = load_summary(key)
        summaries[key] = s
        cv = s["cv_results"]
        chart_data[key]["f1"] = [r["f1 (mean)"] for r in cv]
        chart_data[key]["roc_auc"] = [r["roc_auc (mean)"] for r in cv]
        chart_data[key]["models"] = [r["Model"] for r in cv]
        chart_data[key]["ratio"] = s["dataset"]["ratio"]
        best = max(cv, key=lambda r: r["f1 (mean)"])
        chart_data[key]["best_f1"] = best["f1 (mean)"]
    return render_template("imbalance.html", summaries=summaries, chart_data=chart_data)


@app.route("/plots/<ds_key>/<path:filename>")
def serve_plot(ds_key, filename):
    return send_from_directory(os.path.join(PLOT_DIR, ds_key), filename)


@app.route("/api/predict/<ds_key>", methods=["POST"])
def predict(ds_key):
    data = request.json
    summary = load_summary(ds_key)
    features = summary["dataset"]["features"]

    try:
        X = np.array([[float(data[f]) for f in features]])
    except (KeyError, ValueError) as e:
        return jsonify({"error": str(e)}), 400

    results = {}
    model_names = ["SVM", "KNN", "Decision_Tree", "Random_Forest", "XGBoost"]
    for name in model_names:
        model = load_model(ds_key, name)
        if model is None:
            continue
        pred = int(model.predict(X)[0])
        proba = float(model.predict_proba(X)[0, 1]) if hasattr(model.named_steps.get("clf"), "predict_proba") else None
        display = name.replace("_", " ")
        results[display] = {"prediction": pred, "probability": round(proba, 4) if proba is not None else None}

    votes = sum(1 for v in results.values() if v["prediction"] == 1)
    ensemble = 1 if votes >= 3 else 0
    return jsonify({"models": results, "ensemble_vote": ensemble, "n_disease_votes": votes})


if __name__ == "__main__":
    print("Dashboard: http://127.0.0.1:5000")
    app.run(debug=True, use_reloader=False)