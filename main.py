"""
Health ML Dashboard — 3 Kaggle Datasets, 5 Models, Imbalance Handling
======================================================================
Datasets (Kaggle):
  1. Diabetes (PIMA Indian) — mathchi/diabetes-data-set
  2. Heart Disease — johnsmith88/heart-disease-dataset
  3. Chronic Kidney Disease — mansoordaku/ckdisease

Models: SVM, KNN, Decision Tree, Random Forest, XGBoost
Handling: SMOTE (Synthetic Minority Over-sampling)
Metrics: Accuracy, Precision, Recall, F1, Confusion Matrix, ROC-AUC
"""

import os
import sys
import json
import pickle
import warnings

sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    confusion_matrix, classification_report,
    roc_curve, auc, precision_recall_curve, average_precision_score,
)

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

warnings.filterwarnings("ignore")
sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 120
plt.rcParams["font.size"] = 10

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
PLOT_DIR = os.path.join(BASE_DIR, "plots")
RESULT_DIR = os.path.join(BASE_DIR, "results")
MODEL_DIR = os.path.join(BASE_DIR, "models")

DATASETS = {
    "diabetes": {
        "name": "Bệnh Tiểu Đường (Diabetes)",
        "file": "diabetes.csv",
        "target_col": "Outcome",
        "feature_desc": {
            "Pregnancies": "Số lần mang thai",
            "Glucose": "Glucose (mg/dL)",
            "BloodPressure": "Huyết áp (mm Hg)",
            "SkinThickness": "Độ dày da (mm)",
            "Insulin": "Insulin (mu U/ml)",
            "BMI": "BMI (kg/m²)",
            "DiabetesPedigreeFunction": "Hàm số pedigree tiểu đường",
            "Age": "Tuổi",
        },
    },
    "heart": {
        "name": "Bệnh Tim Mạch (Heart Disease)",
        "file": "heart.csv",
        "target_col": "target",
        "feature_desc": {
            "age": "Tuổi",
            "sex": "Giới tính (1=nam, 0=nữ)",
            "cp": "Loại đau ngực (0-3)",
            "trestbps": "Huyết áp nghỉ (mmHg)",
            "chol": "Cholesterol (mg/dl)",
            "fbs": "Đường huyết >120 (1=đúng)",
            "restecg": "Điện tâm đồ nghỉ (0-2)",
            "thalach": "Nhịp tim tối đa",
            "exang": "Đau ngực vận động (1=có)",
            "oldpeak": "ST depression",
            "slope": "Độ dốc ST segment (0-2)",
            "ca": "Số mạch chính (0-4)",
            "thal": "Thalassemia (3=bình thường, 6=cố định, 7=đảo ngược)",
        },
    },
    "chronic": {
        "name": "Bệnh Thận Mạn Tính (CKD)",
        "file": "kidney_disease.csv",
        "target_col": "classification",
        "categorical_cols": ["rbc", "pc", "pcc", "ba", "htn", "dm", "cad", "appet", "pe", "ane"],
        "feature_desc": {
            "age": "Tuổi",
            "bp": "Huyết áp (mm Hg)",
            "sg": "Tỷ trọng nước tiểu",
            "al": "Albumin (0-5)",
            "su": "Đường (0-5)",
            "rbc": "Hồng cầu (bình thường=0/bất thường=1)",
            "pc": "Đúc hồng cầu (bình thường=0/bất thường=1)",
            "pcc": "Đúc bạch cầu (không có=0/có=1)",
            "ba": "Vi khuẩn (không có=0/có=1)",
            "bgr": "Glucose máu (mg/dL)",
            "bu": "Urea máu (mg/dL)",
            "sc": "Creatinine huyết thanh (mg/dL)",
            "sod": "Natri (mEq/L)",
            "pot": "Kali (mEq/L)",
            "hemo": "Hemoglobin (g/dL)",
            "pcv": "Thể tích hồng cầu (%)",
            "wc": "Bạch cầu (/cumm)",
            "rc": "Hồng cầu (/cumm)",
            "htn": "Tăng huyết áp (không=0/có=1)",
            "dm": "Tiểu đường (không=0/có=1)",
            "cad": "Bệnh động mạch vành (không=0/có=1)",
            "appet": "Thèm ăn (kém=0/tốt=1)",
            "pe": "Phù chân (không=0/có=1)",
            "ane": "Thiếu máu (không=0/có=1)",
        },
    },
}


# ──────────────────────────── DATA LOADING ────────────────────────────
def load_diabetes():
    print("  Loading Diabetes (Kaggle)...")
    df = pd.read_csv(os.path.join(DATA_DIR, "diabetes.csv"))
    print(f"    -> {df.shape[0]} samples, {df.shape[1]} columns")
    return df


def load_heart():
    print("  Loading Heart Disease (Kaggle)...")
    df = pd.read_csv(os.path.join(DATA_DIR, "heart.csv"))
    print(f"    -> {df.shape[0]} samples, {df.shape[1]} columns")
    return df


def load_chronic():
    print("  Loading Chronic Kidney Disease (Kaggle)...")
    df = pd.read_csv(os.path.join(DATA_DIR, "kidney_disease.csv"))
    df = df.drop(columns=["id"], errors="ignore")
    # Strip whitespace/tabs from target
    df["classification"] = df["classification"].astype(str).str.strip().str.lower()
    df["target"] = df["classification"].map({"ckd": 1, "notckd": 0})
    df = df.drop(columns=["classification"], errors="ignore")
    df = df.dropna(subset=["target"]).reset_index(drop=True)
    df["target"] = df["target"].astype(int)
    # Encode categorical columns
    le = LabelEncoder()
    for col in DATASETS["chronic"].get("categorical_cols", []):
        if col in df.columns:
            df[col] = df[col].astype(str)
            df[col] = le.fit_transform(df[col])
    # Convert pcv, wc, rc to numeric (they are str with \t)
    for col in ["pcv", "wc", "rc"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col].astype(str).str.strip(), errors="coerce")
    df = df.dropna().reset_index(drop=True)
    print(f"    -> {df.shape[0]} samples, {df.shape[1]} columns")
    return df


LOADERS = {"diabetes": load_diabetes, "heart": load_heart, "chronic": load_chronic}


# ──────────────────────────── EDA ────────────────────────────
def run_eda(ds_key, df):
    print(f"\n[EDA] {DATASETS[ds_key]['name']}")
    plot_dir = os.path.join(PLOT_DIR, ds_key)
    os.makedirs(plot_dir, exist_ok=True)

    # Standardize target column name
    tc = DATASETS[ds_key]["target_col"]
    if "target" not in df.columns:
        df = df.rename(columns={tc: "target"})

    counts = df["target"].value_counts()
    n_total = len(df)
    n_1 = int(counts.get(1, 0))
    n_0 = int(counts.get(0, 0))
    ratio = min(n_0, n_1) / max(n_0, n_1) if max(n_0, n_1) > 0 else 0
    print(f"    Class 0: {n_0} ({n_0/n_total*100:.1f}%) | Class 1: {n_1} ({n_1/n_total*100:.1f}%) | Ratio: {ratio:.3f}")

    # Plot 1: Class distribution + correlation
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.countplot(x="target", data=df, ax=axes[0], palette="Set2")
    axes[0].set_title("Class Distribution")
    axes[0].set_xticks([0, 1]); axes[0].set_xticklabels(["Class 0 (Healthy)", "Class 1 (Disease)"])
    for i, v in enumerate(counts.values):
        axes[0].text(i, v + 2, str(v), ha="center", fontweight="bold")

    corr = df.corr(numeric_only=True)
    sns.heatmap(corr, ax=axes[1], cmap="coolwarm", center=0, annot=False)
    axes[1].set_title("Correlation Heatmap")
    plt.tight_layout()
    fig.savefig(os.path.join(plot_dir, "01_distribution_corr.png"), bbox_inches="tight")
    plt.close()

    # Plot 2: Feature distributions by target
    feature_cols = [c for c in df.columns if c != "target"]
    numeric_cols = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
    if len(numeric_cols) > 0:
        n_cols = min(6, len(numeric_cols))
        fig, axes = plt.subplots(2, 3, figsize=(16, 8))
        for ax, col in zip(axes.flat, numeric_cols[:n_cols]):
            sns.histplot(data=df, x=col, hue="target", kde=True, ax=ax, palette="Set2", bins=20)
            ax.set_title(col)
        plt.tight_layout()
        fig.savefig(os.path.join(plot_dir, "02_feature_distributions.png"), bbox_inches="tight")
        plt.close()

    df.describe().round(2).to_csv(os.path.join(RESULT_DIR, ds_key, "describe.csv"))
    return {"n_total": n_total, "n_disease": n_1, "n_healthy": n_0, "ratio": round(ratio, 3)}


# ──────────────────────────── MODELS ────────────────────────────
def build_models():
    return {
        "SVM": ImbPipeline([
            ("smote", SMOTE(random_state=42)),
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", C=1.0, probability=True, random_state=42)),
        ]),
        "KNN": ImbPipeline([
            ("smote", SMOTE(random_state=42)),
            ("scaler", StandardScaler()),
            ("clf", KNeighborsClassifier(n_neighbors=7)),
        ]),
        "Decision Tree": ImbPipeline([
            ("smote", SMOTE(random_state=42)),
            ("scaler", StandardScaler()),
            ("clf", DecisionTreeClassifier(max_depth=10, random_state=42)),
        ]),
        "Random Forest": ImbPipeline([
            ("smote", SMOTE(random_state=42)),
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)),
        ]),
        "XGBoost": ImbPipeline([
            ("smote", SMOTE(random_state=42)),
            ("scaler", StandardScaler()),
            ("clf", XGBClassifier(
                n_estimators=300, max_depth=5, learning_rate=0.1,
                eval_metric="logloss", random_state=42, n_jobs=-1,
            )),
        ]),
    }


# ─────────────────────────── EVALUATION ────────────────────────────
def evaluate(ds_key, df, models):
    print(f"\n[EVAL] {DATASETS[ds_key]['name']}")
    X = df.drop(columns=["target"]).values
    y = df["target"].values
    feature_names = df.drop(columns=["target"]).columns.tolist()

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    cv_results = []
    for name, pipe in models.items():
        scores = cross_validate(pipe, X, y, cv=cv, scoring=scoring, n_jobs=-1)
        row = {"Model": name}
        for s in scoring:
            row[f"{s} (mean)"] = round(float(scores[f"test_{s}"].mean()), 4)
            row[f"{s} (std)"] = round(float(scores[f"test_{s}"].std()), 4)
        cv_results.append(row)
        print(f"    {name:15s} | Acc={row['accuracy (mean)']:.4f} | F1={row['f1 (mean)']:.4f} | AUC={row['roc_auc (mean)']:.4f}")

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    print(f"    Train: {len(X_tr)} | Test: {len(X_te)}")

    trained = {}
    test_metrics = {}
    cm_data = {}
    roc_data = {}

    fig_cm, axes_cm = plt.subplots(1, 5, figsize=(22, 4.5))
    fig_roc, ax_roc = plt.subplots(figsize=(8, 7))

    for idx, (name, pipe) in enumerate(models.items()):
        pipe.fit(X_tr, y_tr)
        y_pred = pipe.predict(X_te)
        y_proba = pipe.predict_proba(X_te)[:, 1] if hasattr(pipe.named_steps["clf"], "predict_proba") else None

        rep = classification_report(y_te, y_pred, output_dict=True)
        test_metrics[name] = {
            "accuracy": round(float(rep["accuracy"]), 4),
            "precision": round(float(rep["weighted avg"]["precision"]), 4),
            "recall": round(float(rep["weighted avg"]["recall"]), 4),
            "f1": round(float(rep["weighted avg"]["f1-score"]), 4),
        }

        cm = confusion_matrix(y_te, y_pred)
        cm_data[name] = cm.tolist()
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes_cm[idx],
                    xticklabels=["Class 0", "Class 1"], yticklabels=["Class 0", "Class 1"])
        axes_cm[idx].set_title(name)
        axes_cm[idx].set_xlabel("Predicted"); axes_cm[idx].set_ylabel("Actual")

        if y_proba is not None:
            fpr, tpr, _ = roc_curve(y_te, y_proba)
            roc_auc_val = auc(fpr, tpr)
            roc_data[name] = {"fpr": fpr.tolist(), "tpr": tpr.tolist(), "auc": round(float(roc_auc_val), 4)}
            ax_roc.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_val:.3f})")

        trained[name] = pipe
        print(f"    {name:15s} | Test Acc={test_metrics[name]['accuracy']:.4f} | F1={test_metrics[name]['f1']:.4f}")

    ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax_roc.set_xlabel("False Positive Rate"); ax_roc.set_ylabel("True Positive Rate")
    ax_roc.set_title("ROC Curves - 5 Models"); ax_roc.legend(loc="lower right")
    fig_roc.tight_layout()

    plot_dir = os.path.join(PLOT_DIR, ds_key)
    fig_cm.tight_layout()
    fig_cm.savefig(os.path.join(plot_dir, "03_confusion_matrices.png"), bbox_inches="tight")
    fig_roc.savefig(os.path.join(plot_dir, "04_roc_curves.png"), bbox_inches="tight")
    plt.close("all")

    model_dir = os.path.join(MODEL_DIR, ds_key)
    os.makedirs(model_dir, exist_ok=True)
    for name, pipe in trained.items():
        safe = name.replace(" ", "_")
        with open(os.path.join(model_dir, f"{safe}.pkl"), "wb") as f:
            pickle.dump(pipe, f)
    with open(os.path.join(model_dir, "feature_names.pkl"), "wb") as f:
        pickle.dump(feature_names, f)

    print(f"    -> Saved plots, models, metrics for {ds_key}")
    return cv_results, test_metrics, cm_data, roc_data, feature_names


# ──────────────────────────── SAVE SUMMARY ────────────────────────────
def save_summary(ds_key, df_stats, cv_results, test_metrics, cm_data, roc_data, feature_names, df):
    result_dir = os.path.join(RESULT_DIR, ds_key)
    os.makedirs(result_dir, exist_ok=True)

    corr_target = df.corr(numeric_only=True)["target"].drop("target").round(3).to_dict()

    summary = {
        "dataset": {
            "name": DATASETS[ds_key]["name"],
            "source": "Kaggle",
            "n_total": df_stats["n_total"],
            "n_disease": df_stats["n_disease"],
            "n_healthy": df_stats["n_healthy"],
            "ratio": df_stats["ratio"],
            "is_imbalanced": df_stats["ratio"] < 0.8,
            "n_features": len(feature_names),
            "features": feature_names,
            "feature_descriptions": DATASETS[ds_key]["feature_desc"],
        },
        "imbalance_handling": {
            "method": "SMOTE",
            "description": "Synthetic Minority Over-sampling Technique - tao mau tong hop cho lop thieu so",
            "before_smote": {"0": df_stats["n_healthy"], "1": df_stats["n_disease"]},
        },
        "cv_results": cv_results,
        "test_metrics": test_metrics,
        "confusion_matrices": cm_data,
        "roc_data": roc_data,
        "feature_target_correlation": corr_target,
    }

    with open(os.path.join(result_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"    -> Saved results/{ds_key}/summary.json")


# ──────────────────────────── MAIN ────────────────────────────
if __name__ == "__main__":
    all_summaries = {}
    for ds_key in ["diabetes", "heart", "chronic"]:
        print(f"\n{'='*60}")
        print(f"Processing: {DATASETS[ds_key]['name']}")
        print(f"{'='*60}")

        df = LOADERS[ds_key]()
        tc = DATASETS[ds_key]["target_col"]
        if tc in df.columns and "target" not in df.columns:
            df = df.rename(columns={tc: "target"})
        df_stats = run_eda(ds_key, df)
        models = build_models()
        cv_results, test_metrics, cm_data, roc_data, feature_names = evaluate(ds_key, df, models)
        save_summary(ds_key, df_stats, cv_results, test_metrics, cm_data, roc_data, feature_names, df)
        all_summaries[ds_key] = {
            "stats": df_stats,
            "cv_results": cv_results,
            "test_metrics": test_metrics,
        }

    print(f"\n{'='*60}")
    print("All 3 datasets processed! Ready for web dashboard + Word report")
    print(f"{'='*60}")