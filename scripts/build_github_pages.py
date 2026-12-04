"""
Build script for deploying HridyaVayu (ML_model_aasthma) to GitHub Pages (docs/).

Exports:
  1. docs/data/model_ensemble.json  - Exact trained StandardScaler + LogisticRegression +
                                      RandomForest (120 trees) + GradientBoosting (100x3 trees)
                                      + soft-voting weights [1, 2, 2] from results/review1_ensemble.pkl
  2. docs/data/eda_data.json        - Exact EDA summary computed from data/dataset.csv
  3. docs/data/initial_telemetry.json - Seed telemetry snapshot from asthmai.db & review1_metrics.json
  4. docs/figures/* & docs/assets/* - Referenced visual assets
  5. docs/index.html & docs/.nojekyll - Static-ready frontend with relative paths & in-browser ML engine
"""

import json
import os
import pickle
import shutil
import sqlite3
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS_DIR = os.path.join(ROOT, "docs")
DATA_OUT = os.path.join(DOCS_DIR, "data")
FIG_OUT = os.path.join(DOCS_DIR, "figures")
ASSET_OUT = os.path.join(DOCS_DIR, "assets")
JS_OUT = os.path.join(DOCS_DIR, "js")

FIGURES_NEEDED = [
    "confusion_matrices_multimodel.png",
    "feature_correlation_heatmap.png",
    "india_asthma_urban_crisis.png",
    "ml_ensemble_architecture.png",
    "model_comparison.png",
    "roc_curves.png",
    "shap_summary.png",
    "system_architecture_diagram.png",
]

ASSETS_NEEDED = [
    "india_urban_air_crisis.jpg",
    "smart_inhaler.jpg",
]


def r4(val):
    return round(float(val), 5)


def export_rf_tree(estimator):
    """Export a single DecisionTreeClassifier in compact flat-array format.
    Each node is stored in parallel arrays:
      f: feature index (-1 for leaf)
      t: threshold (0 for leaf)
      l: left child index (or leaf index into v for leaf)
      r: right child index (0 for leaf)
      v: flattened leaf class probabilities [p0, p1, p2]
    """
    tree = estimator.tree_
    n = tree.node_count
    feat = []
    thresh = []
    left = []
    right = []
    leaves = []

    for i in range(n):
        if tree.children_left[i] == -1:  # leaf
            vals = tree.value[i][0]
            total = float(np.sum(vals))
            probs = [r4(v / total) if total > 0 else 0.0 for v in vals]
            leaf_idx = len(leaves)
            leaves.append(probs)
            feat.append(-1)
            thresh.append(0)
            left.append(leaf_idx)
            right.append(0)
        else:
            feat.append(int(tree.feature[i]))
            thresh.append(r4(tree.threshold[i]))
            left.append(int(tree.children_left[i]))
            right.append(int(tree.children_right[i]))

    return {"f": feat, "t": thresh, "l": left, "r": right, "v": leaves}


def export_gb_tree(estimator):
    """Export a single DecisionTreeRegressor (scalar leaf value)."""
    tree = estimator.tree_
    n = tree.node_count
    feat = []
    thresh = []
    left = []
    right = []

    for i in range(n):
        if tree.children_left[i] == -1:  # leaf -> store scalar in t[i]
            feat.append(-1)
            thresh.append(r4(tree.value[i][0][0]))
            left.append(-1)
            right.append(-1)
        else:
            feat.append(int(tree.feature[i]))
            thresh.append(r4(tree.threshold[i]))
            left.append(int(tree.children_left[i]))
            right.append(int(tree.children_right[i]))

    return {"f": feat, "t": thresh, "l": left, "r": right}


def export_model():
    pkl_path = os.path.join(ROOT, "results", "review1_ensemble.pkl")
    with open(pkl_path, "rb") as f:
        pkg = pickle.load(f)

    scaler = pkg["scaler"]
    lr = pkg["baseline_lr"]
    rf = pkg["rf_model"]
    gb = pkg["gb_model"]
    ens = pkg["ensemble_model"]

    # Determine LR probability mode (multinomial vs ovr)
    test_x = np.zeros((1, len(pkg["feature_columns"])))
    logits = test_x @ lr.coef_.T + lr.intercept_
    exp_l = np.exp(logits - np.max(logits))
    soft_p = exp_l / np.sum(exp_l)
    actual_p = lr.predict_proba(test_x)[0]
    lr_mode = "multinomial" if np.max(np.abs(soft_p[0] - actual_p)) < 1e-6 else "ovr"

    # Determine GB init raw predictions
    init_raw = gb._raw_predict_init(test_x)[0]

    model_json = {
        "version": "1.0",
        "architecture": "HridyaVayu Multimodal Collaborative Ensemble (Baseline LR + RF + GB)",
        "categorical_cols": list(pkg["categorical_cols"]),
        "feature_columns": list(pkg["feature_columns"]),
        "reverse_map": {str(k): v for k, v in pkg["reverse_map"].items()},
        "weights": [int(w) for w in ens.weights],
        "scaler": {
            "mean": [r4(x) for x in scaler.mean_],
            "scale": [r4(x) for x in scaler.scale_],
        },
        "lr": {
            "mode": lr_mode,
            "coef": [[r4(x) for x in row] for row in lr.coef_],
            "intercept": [r4(x) for x in lr.intercept_],
        },
        "rf": {
            "trees": [export_rf_tree(est) for est in rf.estimators_],
        },
        "gb": {
            "learning_rate": float(gb.learning_rate),
            "init": [r4(x) for x in init_raw],
            "stages": [
                [export_gb_tree(gb.estimators_[s, c]) for c in range(gb.estimators_.shape[1])]
                for s in range(gb.estimators_.shape[0])
            ],
        },
    }

    out_path = os.path.join(DATA_OUT, "model_ensemble.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(model_json, f, separators=(",", ":"))

    size_kb = os.path.getsize(out_path) / 1024
    print(f"[OK] Exported model_ensemble.json ({size_kb:.1f} KB, LR mode={lr_mode})")
    return pkg, model_json


def export_eda():
    csv_path = os.path.join(ROOT, "data", "dataset.csv")
    df = pd.read_csv(csv_path)
    total_samples = len(df)
    risk_counts = {str(k): int(v) for k, v in df["Risk Class"].value_counts().to_dict().items()}

    pollutants = ["AQI", "PM2.5", "NO2 level", "SO2 level"]
    pollutant_by_risk = {}
    for p in pollutants:
        pollutant_by_risk[p] = {
            str(k): round(float(v), 2)
            for k, v in df.groupby("Risk Class")[p].mean().to_dict().items()
        }

    symptom_crosstab = {
        str(k): {str(ik): int(iv) for ik, iv in v.items()}
        for k, v in pd.crosstab(df["Asthma Symptoms Frequency"], df["Risk Class"]).to_dict().items()
    }
    night_crosstab = {
        str(k): {str(ik): int(iv) for ik, iv in v.items()}
        for k, v in pd.crosstab(df["Night Breathing Difficulty"], df["Risk Class"]).to_dict().items()
    }
    sample_records = df.head(20).to_dict(orient="records")

    eda_payload = {
        "success": True,
        "data": {
            "total_samples": total_samples,
            "features_count": len(df.columns) - 2,
            "classes": list(risk_counts.keys()),
            "risk_distribution": risk_counts,
            "pollutant_by_risk": pollutant_by_risk,
            "symptom_by_risk": symptom_crosstab,
            "night_by_risk": night_crosstab,
            "sample_records": sample_records,
        },
    }

    out_path = os.path.join(DATA_OUT, "eda_data.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(eda_payload, f, separators=(",", ":"))
    print(f"[OK] Exported eda_data.json ({total_samples} samples)")


def export_initial_telemetry():
    db_path = os.path.join(ROOT, "asthmai.db")
    metrics_path = os.path.join(ROOT, "results", "review1_metrics.json")

    review1_metrics = {
        "baseline_lr": {"accuracy": 71.33, "f1": 0.7117},
        "random_forest": {"accuracy": 72.33, "f1": 0.7058},
        "gradient_boosting": {"accuracy": 69.67, "f1": 0.6942},
        "collaborative_ensemble": {"accuracy": 73.00, "f1": 0.7234},
    }
    if os.path.exists(metrics_path):
        with open(metrics_path, "r", encoding="utf-8") as f:
            review1_metrics = json.load(f)

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    total_users = cur.execute('SELECT COUNT(*) FROM "user"').fetchone()[0]
    total_sensors = cur.execute("SELECT COUNT(*) FROM sensor_data").fetchone()[0]
    total_alerts = cur.execute("SELECT COUNT(*) FROM alert").fetchone()[0]
    total_predictions = cur.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
    avg_risk = round(float(cur.execute("SELECT AVG(score) FROM predictions").fetchone()[0] or 0.0), 3)

    recent_predictions = [
        dict(r)
        for r in cur.execute(
            """SELECT id, timestamp, patient_name, risk_level, score, aqi,
                      baseline_score, rf_score, gb_score
               FROM predictions ORDER BY id DESC LIMIT 15"""
        ).fetchall()
    ]
    conn.close()

    seed = {
        "stats": {
            "total_users": total_users,
            "total_sensors": total_sensors,
            "total_predictions": total_predictions,
            "high_risk_alerts": total_alerts,
            "avg_risk": avg_risk,
        },
        "review1_models": review1_metrics,
        "recent_predictions": recent_predictions,
    }

    out_path = os.path.join(DATA_OUT, "initial_telemetry.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(seed, f, indent=2)
    print(f"[OK] Exported initial_telemetry.json ({len(recent_predictions)} seed predictions)")


def copy_static_assets():
    for fname in FIGURES_NEEDED:
        src = os.path.join(ROOT, "figures", fname)
        dst = os.path.join(FIG_OUT, fname)
        if os.path.exists(src):
            shutil.copy2(src, dst)
        else:
            print(f"[WARN] Missing figure: {src}")

    for fname in ASSETS_NEEDED:
        src = os.path.join(ROOT, "web_ui", "assets", fname)
        dst = os.path.join(ASSET_OUT, fname)
        if os.path.exists(src):
            shutil.copy2(src, dst)
        else:
            print(f"[WARN] Missing asset: {src}")

    print(f"[OK] Copied {len(FIGURES_NEEDED)} figures and {len(ASSETS_NEEDED)} assets")


def build_index_html():
    src_html = os.path.join(ROOT, "web_ui", "index.html")
    with open(src_html, "r", encoding="utf-8") as f:
        html = f.read()

    # Convert root-absolute asset/figure paths to relative paths for GitHub Pages subpath hosting
    html = html.replace('"/figures/', '"figures/')
    html = html.replace("'/figures/", "'figures/")
    html = html.replace('"/web_ui/assets/', '"assets/')
    html = html.replace("'/web_ui/assets/", "'assets/")

    # Clean up raw LaTeX dollar-sign notation that renders literally without MathJax
    html = html.replace("($w=1$)", "(<em>w</em> = 1)")
    html = html.replace("($w=2$)", "(<em>w</em> = 2)")
    html = html.replace("$r=0.85$", "<em>r</em> = 0.85")
    html = html.replace("$r=0.82$", "<em>r</em> = 0.82")
    html = html.replace("$r=0.86$", "<em>r</em> = 0.86")

    # Inject client-side HridyaVayu ML & Telemetry Engine before the inline script
    engine_tag = '  <!-- HridyaVayu Client-Side ML Ensemble & Static Deployment Engine -->\n  <script src="js/hridyavayu-engine.js"></script>\n\n  <!-- Script Logic -->'
    if "<!-- Script Logic -->" in html:
        html = html.replace("  <!-- Script Logic -->", engine_tag, 1)
    else:
        html = html.replace("</body>", f'  <script src="js/hridyavayu-engine.js"></script>\n</body>', 1)

    out_html = os.path.join(DOCS_DIR, "index.html")
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(html)

    # Create .nojekyll so GitHub Pages serves everything cleanly
    with open(os.path.join(DOCS_DIR, ".nojekyll"), "w", encoding="utf-8") as f:
        f.write("")

    print(f"[OK] Built docs/index.html and docs/.nojekyll")


def main():
    for d in [DOCS_DIR, DATA_OUT, FIG_OUT, ASSET_OUT, JS_OUT]:
        os.makedirs(d, exist_ok=True)

    export_model()
    export_eda()
    export_initial_telemetry()
    copy_static_assets()
    build_index_html()
    print("\n=== GitHub Pages build complete in docs/ ===")


if __name__ == "__main__":
    main()
