"""
FINANCIAL FRAUD DETECTION - Approach B: Trained on Bayesian Network synthetic data
================================================================================
Trains and compares three classifiers (Random Forest, Linear SVM, Decision Tree):
    TRAIN set : data/synthetic/bayesian_network/synthetic_bn_fraud_N500.csv (500 firms)
    TEST  set : data/real/real_fraud_data.csv                              (46 firms)

Pipeline for EACH model:
    1. StandardScaler (fit on TRAIN only, applied to TRAIN + TEST)
    2. Feature Selection (SelectKBest, ANOVA F-test) -- k tuned via CV
    3. Hyperparameter tuning with Grid/RandomizedSearchCV (Stratified 5-fold CV on TRAIN)
    4. Final evaluation on the held-out TEST set

Output (results/model_comparison/bayesian_network/):
    comparison_table.csv, feature_importance.png, confusion_matrices.png,
    roc_curves.png, model_comparison_bar.png, best_model.pkl
================================================================================
"""
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import pickle

from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report, roc_curve
)

RANDOM_STATE = 42
sns.set_style("whitegrid")

ROOT = Path(__file__).resolve().parents[2]
TRAIN_FILE = ROOT / "data" / "synthetic" / "bayesian_network" / "synthetic_bn_fraud_N500.csv"
TEST_FILE = ROOT / "data" / "real" / "real_fraud_data.csv"
OUT_DIR = ROOT / "results" / "model_comparison" / "bayesian_network"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(TRAIN_FILE)
    test_df = pd.read_csv(TEST_FILE)

    print("=" * 80)
    print("DATA OVERVIEW")
    print("=" * 80)
    print(f"Training set : {train_df.shape[0]} rows x {train_df.shape[1]} cols  ({TRAIN_FILE.name})")
    print(f"Test set     : {test_df.shape[0]} rows x {test_df.shape[1]} cols  ({TEST_FILE.name})")
    print(f"\nTraining class balance:\n{train_df['y'].value_counts()}")
    print(f"\nTest class balance:\n{test_df['y'].value_counts()}")

    X_train_full = train_df.drop(columns=["y"])
    y_train = train_df["y"].values
    X_test_full = test_df.drop(columns=["y"])
    y_test = test_df["y"].values
    feature_names = X_train_full.columns.tolist()
    print(f"\nNumber of features: {len(feature_names)}")

    k_options = [10, 20, 30, "all"]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    model_configs = {
        "Random Forest": {
            "pipeline": Pipeline([
                ("scaler", StandardScaler()),
                ("select", SelectKBest(score_func=f_classif)),
                ("clf", RandomForestClassifier(random_state=RANDOM_STATE))
            ]),
            "param_grid": {
                "select__k": k_options,
                "clf__n_estimators": [100, 200],
                "clf__max_depth": [None, 5, 10],
                "clf__min_samples_split": [2, 5],
                "clf__min_samples_leaf": [1, 2],
            },
            "search": "random", "n_iter": 25,
        },
        "Linear SVM": {
            "pipeline": Pipeline([
                ("scaler", StandardScaler()),
                ("select", SelectKBest(score_func=f_classif)),
                ("clf", LinearSVC(random_state=RANDOM_STATE, max_iter=5000))
            ]),
            "param_grid": {
                "select__k": k_options,
                "clf__C": [0.001, 0.01, 0.1, 1, 10, 100],
                "clf__loss": ["squared_hinge"],
            },
            "search": "grid",
        },
        "Decision Tree": {
            "pipeline": Pipeline([
                ("scaler", StandardScaler()),
                ("select", SelectKBest(score_func=f_classif)),
                ("clf", DecisionTreeClassifier(random_state=RANDOM_STATE))
            ]),
            "param_grid": {
                "select__k": k_options,
                "clf__max_depth": [3, 5, 7, 10, None],
                "clf__min_samples_split": [2, 5, 10],
                "clf__min_samples_leaf": [1, 2, 4],
                "clf__criterion": ["gini", "entropy"],
            },
            "search": "random", "n_iter": 25,
        },
    }

    results = {}
    fitted_models = {}

    print("\n" + "=" * 80)
    print("HYPERPARAMETER TUNING (Grid/RandomizedSearchCV, 5-fold Stratified CV on TRAIN)")
    print("=" * 80)

    for name, cfg in model_configs.items():
        print(f"\n--- {name} ---")
        if cfg.get("search") == "random":
            grid = RandomizedSearchCV(
                estimator=cfg["pipeline"], param_distributions=cfg["param_grid"],
                n_iter=cfg.get("n_iter", 25), scoring="f1", cv=cv, n_jobs=1,
                random_state=RANDOM_STATE, refit=True
            )
        else:
            grid = GridSearchCV(
                estimator=cfg["pipeline"], param_grid=cfg["param_grid"],
                scoring="f1", cv=cv, n_jobs=1, refit=True
            )
        grid.fit(X_train_full, y_train)

        print(f"Best CV F1-score : {grid.best_score_:.4f}")
        print(f"Best params      : {grid.best_params_}")

        best_pipeline = grid.best_estimator_
        fitted_models[name] = best_pipeline

        y_pred = best_pipeline.predict(X_test_full)
        if hasattr(best_pipeline.named_steps["clf"], "predict_proba"):
            y_score = best_pipeline.predict_proba(X_test_full)[:, 1]
        else:
            y_score = best_pipeline.decision_function(X_test_full)

        metrics = {
            "Best CV F1": grid.best_score_,
            "Test Accuracy": accuracy_score(y_test, y_pred),
            "Test Precision": precision_score(y_test, y_pred, zero_division=0),
            "Test Recall": recall_score(y_test, y_pred, zero_division=0),
            "Test F1": f1_score(y_test, y_pred, zero_division=0),
            "Test ROC-AUC": roc_auc_score(y_test, y_score),
            "Best Params": grid.best_params_,
            "y_pred": y_pred,
            "y_score": y_score,
            "n_features_selected": best_pipeline.named_steps["select"].k
                                    if best_pipeline.named_steps["select"].k != "all"
                                    else len(feature_names),
        }
        results[name] = metrics

        print(f"\nTest set performance:")
        print(f"  Accuracy  : {metrics['Test Accuracy']:.4f}")
        print(f"  Precision : {metrics['Test Precision']:.4f}")
        print(f"  Recall    : {metrics['Test Recall']:.4f}")
        print(f"  F1-score  : {metrics['Test F1']:.4f}")
        print(f"  ROC-AUC   : {metrics['Test ROC-AUC']:.4f}")
        print(f"\n  Confusion Matrix:\n{confusion_matrix(y_test, y_pred)}")
        print(f"\n  Classification Report:\n{classification_report(y_test, y_pred, zero_division=0)}")

    print("\n" + "=" * 80)
    print("FEATURE IMPORTANCE / SELECTION SUMMARY")
    print("=" * 80)

    scaler_full = StandardScaler().fit(X_train_full)
    X_train_scaled_full = scaler_full.transform(X_train_full)
    f_scores, p_values = f_classif(X_train_scaled_full, y_train)
    fscore_df = pd.DataFrame({
        "Feature": feature_names, "F_score": f_scores, "p_value": p_values
    }).sort_values("F_score", ascending=False).reset_index(drop=True)
    print("\nTop 15 features by ANOVA F-score:")
    print(fscore_df.head(15).to_string(index=False))

    rf_pipeline = fitted_models["Random Forest"]
    rf_selector = rf_pipeline.named_steps["select"]
    rf_clf = rf_pipeline.named_steps["clf"]
    selected_mask = rf_selector.get_support()
    selected_features_rf = np.array(feature_names)[selected_mask]
    rf_importances = pd.DataFrame({
        "Feature": selected_features_rf, "Importance": rf_clf.feature_importances_
    }).sort_values("Importance", ascending=False).reset_index(drop=True)
    print(f"\nRandom Forest selected {selected_mask.sum()} features. Top 15 by importance:")
    print(rf_importances.head(15).to_string(index=False))

    for name, m in results.items():
        print(f"{name}: selected k = {m['n_features_selected']} features")

    comparison_df = pd.DataFrame({
        name: {
            "CV F1 (train)": m["Best CV F1"], "Test Accuracy": m["Test Accuracy"],
            "Test Precision": m["Test Precision"], "Test Recall": m["Test Recall"],
            "Test F1": m["Test F1"], "Test ROC-AUC": m["Test ROC-AUC"],
            "Features Used": m["n_features_selected"],
        } for name, m in results.items()
    }).T
    comparison_df = comparison_df[[
        "CV F1 (train)", "Test Accuracy", "Test Precision",
        "Test Recall", "Test F1", "Test ROC-AUC", "Features Used"
    ]]

    print("\n" + "=" * 80)
    print("FINAL MODEL COMPARISON TABLE")
    print("=" * 80)
    print(comparison_df.round(4).to_string())
    comparison_df.round(4).to_csv(OUT_DIR / "comparison_table.csv")

    best_model_name = comparison_df.sort_values(by=["Test F1", "Test ROC-AUC"], ascending=False).index[0]
    print(f"\n>>> BEST MODEL: {best_model_name} <<<")
    print(f"    Test F1 = {comparison_df.loc[best_model_name, 'Test F1']:.4f}, "
          f"Test ROC-AUC = {comparison_df.loc[best_model_name, 'Test ROC-AUC']:.4f}, "
          f"Test Accuracy = {comparison_df.loc[best_model_name, 'Test Accuracy']:.4f}")

    with open(OUT_DIR / "best_model.pkl", "wb") as f:
        pickle.dump(fitted_models[best_model_name], f)

    # ---- Visualizations ----
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    top_f = fscore_df.head(15)
    axes[0].barh(top_f["Feature"][::-1], top_f["F_score"][::-1], color="#4C72B0")
    axes[0].set_title("Top 15 Features - ANOVA F-score (all features)")
    axes[0].set_xlabel("F-score")
    top_rf = rf_importances.head(15)
    axes[1].barh(top_rf["Feature"][::-1], top_rf["Importance"][::-1], color="#55A868")
    axes[1].set_title("Top 15 Features - Random Forest Importance")
    axes[1].set_xlabel("Importance")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "feature_importance.png", dpi=150)
    plt.close()

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, (name, m) in zip(axes, results.items()):
        cm = confusion_matrix(y_test, m["y_pred"])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["Pred 0", "Pred 1"], yticklabels=["True 0", "True 1"])
        ax.set_title(f"{name}\nAcc={m['Test Accuracy']:.3f}  F1={m['Test F1']:.3f}")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "confusion_matrices.png", dpi=150)
    plt.close()

    plt.figure(figsize=(7, 6))
    for name, m in results.items():
        fpr, tpr, _ = roc_curve(y_test, m["y_score"])
        plt.plot(fpr, tpr, label=f"{name} (AUC={m['Test ROC-AUC']:.3f})", linewidth=2)
    plt.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random guess")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves - Model Comparison (Test Set)")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "roc_curves.png", dpi=150)
    plt.close()

    metrics_to_plot = ["Test Accuracy", "Test Precision", "Test Recall", "Test F1", "Test ROC-AUC"]
    plot_df = comparison_df[metrics_to_plot]
    fig, ax = plt.subplots(figsize=(11, 6))
    plot_df.plot(kind="bar", ax=ax, colormap="Set2")
    ax.set_title("Model Comparison Across Evaluation Metrics (Test Set)")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "model_comparison_bar.png", dpi=150)
    plt.close()

    print(f"\nSaved outputs to {OUT_DIR}")
    print("DONE.")


if __name__ == "__main__":
    main()
