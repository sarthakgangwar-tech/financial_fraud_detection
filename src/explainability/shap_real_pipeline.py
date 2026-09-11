"""
SHAP explainability analysis - Approach C: "Real Data Only" models.

Explains the three models trained directly on the real 46-company dataset
via an 80/20 train/test split (36 train / 10 test), no synthetic data
involved. Mirrors the training setup in train_real_data_only.py exactly:
    - RandomForest(n_estimators=300, max_depth=None, min_samples_leaf=3,
                    class_weight='balanced', random_state=42)
    - SVC(kernel='linear', C=10, class_weight='balanced',
          probability=True, random_state=42)
    - DecisionTree(max_depth=5, min_samples_leaf=5,
                    class_weight='balanced', random_state=42)
    - train_test_split(test_size=0.2, random_state=7, stratify=y)

Output (results/shap_explainability/real_data_only/<model>/):
    shap_bar.png, shap_beeswarm.png, shap_waterfall.png, shap_values.csv
"""
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = ROOT / "data" / "real" / "real_fraud_data.csv"
OUT_ROOT = ROOT / "results" / "shap_explainability" / "real_data_only"

# The real-data file's columns are generically named 0,1,2,...39,y. This
# maps them back to the actual ratio names (5 years per ratio, 8 ratios).
RATIOS = ["GPNS", "NPTA", "NPFA", "NPE", "LTDA", "TDTA", "CATA", "IATA"]
YEARS = ["Y1", "Y2", "Y3", "Y4", "Y5"]
COLUMN_NAME_MAP = {str(i): f"{r}_{y}" for i, (r, y) in enumerate((r, y) for r in RATIOS for y in YEARS)}

MODEL_KEYS = {"Random Forest": "random_forest", "Linear SVM": "linear_svm", "Decision Tree": "decision_tree"}


def get_shap_values(model_name, clf, X_train_used, X_test_used):
    if model_name in ("Random Forest", "Decision Tree"):
        explainer = shap.TreeExplainer(clf)
        sv = explainer.shap_values(X_test_used)
        base = explainer.expected_value
        if isinstance(sv, list):
            sv_fraud = sv[1]
            base = base[1] if hasattr(base, "__len__") else base
        elif sv.ndim == 3:
            sv_fraud = sv[:, :, 1]
            base = base[1] if hasattr(base, "__len__") else base
        else:
            sv_fraud = sv
        return sv_fraud, base

    try:
        explainer = shap.LinearExplainer(clf, X_train_used)
        sv_fraud = explainer.shap_values(X_test_used)
        base = explainer.expected_value
        if hasattr(base, "__len__"):
            base = base[0]
        return sv_fraud, base
    except Exception as e:
        print(f"  LinearExplainer failed ({e}); falling back to KernelExplainer (slower)...")
        background = shap.kmeans(X_train_used, min(10, len(X_train_used)))
        explainer = shap.KernelExplainer(clf.predict_proba, background)
        sv_all = explainer.shap_values(X_test_used, nsamples=200)
        sv_fraud = sv_all[1] if isinstance(sv_all, list) else sv_all[:, :, 1]
        base = explainer.expected_value
        base = base[1] if hasattr(base, "__len__") else base
        return sv_fraud, base


def main():
    df = pd.read_csv(DATA_FILE).rename(columns=COLUMN_NAME_MAP)
    feature_cols = [c for c in df.columns if c != "y"]
    feature_names = np.array(feature_cols)
    X = df[feature_cols]
    y = df["y"].values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=7, stratify=y)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=None, min_samples_leaf=3,
            class_weight="balanced", random_state=42, n_jobs=-1
        ),
        "Linear SVM": SVC(kernel="linear", C=10, class_weight="balanced", probability=True, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, min_samples_leaf=5, class_weight="balanced", random_state=42),
    }

    print("=" * 80)
    print("APPROACH C: REAL DATA ONLY (80/20 split, 36 train / 10 test)")
    print("=" * 80)

    for model_name, clf in models.items():
        print(f"\n--- {model_name} ---")

        if model_name == "Linear SVM":
            clf.fit(X_train_scaled, y_train)
            X_train_used = pd.DataFrame(X_train_scaled, columns=feature_names)
            X_test_used = pd.DataFrame(X_test_scaled, columns=feature_names)
        else:
            clf.fit(X_train, y_train)
            X_train_used = pd.DataFrame(X_train.values, columns=feature_names)
            X_test_used = pd.DataFrame(X_test.values, columns=feature_names)

        sv_fraud, base_value = get_shap_values(model_name, clf, X_train_used, X_test_used)

        out_dir = OUT_ROOT / MODEL_KEYS[model_name]
        out_dir.mkdir(parents=True, exist_ok=True)

        plt.figure()
        shap.summary_plot(sv_fraud, X_test_used, plot_type="bar", show=False)
        plt.title(f"SHAP Feature Importance - REAL - {model_name}")
        plt.tight_layout()
        plt.savefig(out_dir / "shap_bar.png", dpi=150, bbox_inches="tight")
        plt.close()

        plt.figure()
        shap.summary_plot(sv_fraud, X_test_used, show=False)
        plt.title(f"SHAP Beeswarm - REAL - {model_name}")
        plt.tight_layout()
        plt.savefig(out_dir / "shap_beeswarm.png", dpi=150, bbox_inches="tight")
        plt.close()

        fraud_idx_candidates = np.where(y_test == 1)[0]
        if len(fraud_idx_candidates) > 0:
            fraud_idx = int(fraud_idx_candidates[0])
            try:
                explanation = shap.Explanation(
                    values=sv_fraud[fraud_idx], base_values=base_value,
                    data=X_test_used.iloc[fraud_idx].values, feature_names=list(feature_names),
                )
                plt.figure()
                shap.plots.waterfall(explanation, show=False)
                plt.title(f"SHAP Waterfall - REAL - {model_name}\n(Test company #{fraud_idx}, true label = fraud)")
                plt.tight_layout()
                plt.savefig(out_dir / "shap_waterfall.png", dpi=150, bbox_inches="tight")
                plt.close()
            except Exception as e:
                print(f"  (waterfall plot skipped: {e})")

        sv_df = pd.DataFrame(sv_fraud, columns=feature_names)
        sv_df.insert(0, "true_label", y_test)
        sv_df.to_csv(out_dir / "shap_values.csv", index=False)

        print(f"  Saved to {out_dir}")

    print("\n" + "=" * 80)
    print("DONE. All REAL-pipeline SHAP plots and value tables saved.")
    print("=" * 80)


if __name__ == "__main__":
    main()
