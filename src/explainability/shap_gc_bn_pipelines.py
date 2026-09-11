"""
SHAP explainability analysis for the Random Forest / Linear SVM / Decision
Tree models trained on Gaussian Copula (GC) and Bayesian Network (BN)
synthetic data, evaluated on the real 46-firm test set.

Re-fits each model using the exact best hyperparameters found by the
GridSearchCV/RandomizedSearchCV runs in train_gaussian_copula.py and
train_bayesian_network.py (see their run_log.txt in results/model_comparison/),
so there is no need to re-run the expensive search.

Output (results/shap_explainability/<pipeline>/<model>/):
    shap_bar.png, shap_beeswarm.png, shap_waterfall.png, shap_values.csv
"""
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
ROOT = Path(__file__).resolve().parents[2]
TEST_FILE = ROOT / "data" / "real" / "real_fraud_data.csv"

DATASETS = {
    "gaussian_copula": ROOT / "data" / "synthetic" / "gaussian_copula" / "synthetic_gc_fraud_N500.csv",
    "bayesian_network": ROOT / "data" / "synthetic" / "bayesian_network" / "synthetic_bn_fraud_N500.csv",
}

# Best hyperparameters found by GridSearchCV/RandomizedSearchCV
# (see results/model_comparison/<pipeline>/run_log.txt)
BEST_PARAMS = {
    "gaussian_copula": {
        "random_forest": {"k": 30, "n_estimators": 200, "max_depth": None,
                           "min_samples_split": 2, "min_samples_leaf": 2},
        "linear_svm":     {"k": "all", "C": 10},
        "decision_tree":  {"k": 10, "max_depth": 10, "min_samples_split": 10,
                            "min_samples_leaf": 4, "criterion": "gini"},
    },
    "bayesian_network": {
        "random_forest": {"k": 10, "n_estimators": 200, "max_depth": None,
                           "min_samples_split": 5, "min_samples_leaf": 1},
        "linear_svm":     {"k": 10, "C": 0.1},
        "decision_tree":  {"k": 10, "max_depth": None, "min_samples_split": 2,
                            "min_samples_leaf": 1, "criterion": "entropy"},
    },
}

MODEL_LABELS = {"random_forest": "Random Forest", "linear_svm": "Linear SVM", "decision_tree": "Decision Tree"}


def build_pipeline(model_key, params):
    if model_key == "random_forest":
        clf = RandomForestClassifier(
            random_state=RANDOM_STATE, n_estimators=params["n_estimators"],
            max_depth=params["max_depth"], min_samples_split=params["min_samples_split"],
            min_samples_leaf=params["min_samples_leaf"],
        )
    elif model_key == "linear_svm":
        clf = LinearSVC(random_state=RANDOM_STATE, max_iter=5000, C=params["C"])
    elif model_key == "decision_tree":
        clf = DecisionTreeClassifier(
            random_state=RANDOM_STATE, max_depth=params["max_depth"],
            min_samples_split=params["min_samples_split"], min_samples_leaf=params["min_samples_leaf"],
            criterion=params["criterion"],
        )
    else:
        raise ValueError(model_key)

    return Pipeline([
        ("scaler", StandardScaler()),
        ("select", SelectKBest(score_func=f_classif, k=params["k"])),
        ("clf", clf),
    ])


def get_shap_values(model_key, clf, X_train_sel, X_test_sel):
    if model_key in ("random_forest", "decision_tree"):
        explainer = shap.TreeExplainer(clf)
        sv = explainer.shap_values(X_test_sel)
        base = explainer.expected_value
        if isinstance(sv, list):
            sv_fraud = sv[1]
            base = base[1] if hasattr(base, "__len__") else base
        elif sv.ndim == 3:
            sv_fraud = sv[:, :, 1]
            base = base[1] if hasattr(base, "__len__") else base
        else:
            sv_fraud = sv
    elif model_key == "linear_svm":
        explainer = shap.LinearExplainer(clf, X_train_sel)
        sv_fraud = explainer.shap_values(X_test_sel)
        base = explainer.expected_value
        if hasattr(base, "__len__"):
            base = base[0]
    else:
        raise ValueError(model_key)
    return sv_fraud, base


def main():
    test_df = pd.read_csv(TEST_FILE)
    X_test_full = test_df.drop(columns=["y"]).values
    y_test = test_df["y"].values

    for dataset_key, train_file in DATASETS.items():
        print("\n" + "=" * 80)
        print(f"DATASET: {dataset_key}  ({train_file.name})")
        print("=" * 80)

        train_df = pd.read_csv(train_file)
        feature_names = np.array(train_df.drop(columns=["y"]).columns.tolist())
        X_train_full = train_df.drop(columns=["y"]).values
        y_train = train_df["y"].values

        for model_key, params in BEST_PARAMS[dataset_key].items():
            model_name = MODEL_LABELS[model_key]
            print(f"\n--- {model_name} ---")

            pipe = build_pipeline(model_key, params)
            pipe.fit(X_train_full, y_train)

            scaler = pipe.named_steps["scaler"]
            selector = pipe.named_steps["select"]
            clf = pipe.named_steps["clf"]

            X_train_scaled = scaler.transform(X_train_full)
            X_test_scaled = scaler.transform(X_test_full)
            X_train_sel = selector.transform(X_train_scaled)
            X_test_sel = selector.transform(X_test_scaled)

            selected_mask = selector.get_support()
            selected_names = feature_names[selected_mask]
            X_train_sel_df = pd.DataFrame(X_train_sel, columns=selected_names)
            X_test_sel_df = pd.DataFrame(X_test_sel, columns=selected_names)

            print(f"  Features used: {len(selected_names)} -> {list(selected_names)}")

            sv_fraud, base_value = get_shap_values(model_key, clf, X_train_sel_df, X_test_sel_df)

            out_dir = ROOT / "results" / "shap_explainability" / dataset_key / model_key
            out_dir.mkdir(parents=True, exist_ok=True)

            plt.figure()
            shap.summary_plot(sv_fraud, X_test_sel_df, plot_type="bar", show=False)
            plt.title(f"SHAP Feature Importance - {dataset_key} - {model_name}")
            plt.tight_layout()
            plt.savefig(out_dir / "shap_bar.png", dpi=150, bbox_inches="tight")
            plt.close()

            plt.figure()
            shap.summary_plot(sv_fraud, X_test_sel_df, show=False)
            plt.title(f"SHAP Beeswarm - {dataset_key} - {model_name}")
            plt.tight_layout()
            plt.savefig(out_dir / "shap_beeswarm.png", dpi=150, bbox_inches="tight")
            plt.close()

            fraud_idx = int(np.where(y_test == 1)[0][0])
            try:
                explanation = shap.Explanation(
                    values=sv_fraud[fraud_idx], base_values=base_value,
                    data=X_test_sel_df.iloc[fraud_idx].values, feature_names=list(selected_names),
                )
                plt.figure()
                shap.plots.waterfall(explanation, show=False)
                plt.title(f"SHAP Waterfall - {dataset_key} - {model_name}\n(Test company #{fraud_idx}, true label = fraud)")
                plt.tight_layout()
                plt.savefig(out_dir / "shap_waterfall.png", dpi=150, bbox_inches="tight")
                plt.close()
            except Exception as e:
                print(f"  (waterfall plot skipped: {e})")

            sv_df = pd.DataFrame(sv_fraud, columns=selected_names)
            sv_df.insert(0, "true_label", y_test)
            sv_df.to_csv(out_dir / "shap_values.csv", index=False)

            print(f"  Saved to {out_dir}")

    print("\n" + "=" * 80)
    print("DONE. All SHAP plots and value tables saved.")
    print("=" * 80)


if __name__ == "__main__":
    main()
