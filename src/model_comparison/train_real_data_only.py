"""
FRAUD DETECTION - Approach C: Real Data Only (no synthetic data)
Models: Random Forest | SVM (Linear Kernel) | Decision Tree

80/20 train-test split on the real 46-firm dataset. Lightly tuned
(class_weight='balanced' handles the mild class imbalance; SVM uses a
linear kernel since the fraud signal is mostly linear/additive across
the financial ratios).
"""
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, roc_curve,
    ConfusionMatrixDisplay
)

ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = ROOT / "data" / "real" / "real_fraud_data.csv"
OUT_DIR = ROOT / "results" / "model_comparison" / "real_data_only"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 65)
    print("  FRAUD DETECTION - Random Forest | SVM (Linear) | Decision Tree")
    print("  Approach C: Real Data Only")
    print("=" * 65)

    df = pd.read_csv(DATA_FILE)
    feature_cols = [c for c in df.columns if c != 'y']

    print(f"\nStep 1: Dataset loaded - shape {df.shape}")
    print(f"   Features ({len(feature_cols)}): {feature_cols}")
    print(f"   Fraud (y=1): {df['y'].sum()}  |  Legit (y=0): {(df['y']==0).sum()}")
    print(f"   Missing values: {df.isnull().sum().sum()}")

    X = df[feature_cols]
    y = df['y']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=7, stratify=y
    )
    print(f"\nStep 2: Train-Test Split (80% / 20%)")
    print(f"   X_train: {X_train.shape}  |  X_test: {X_test.shape}")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print(f"\nStep 3: Features scaled (mean=0, std=1)")

    # ---- Model 1: Random Forest ----
    print("\n" + "=" * 65 + "\n  MODEL 1: RANDOM FOREST\n" + "=" * 65)
    rf_model = RandomForestClassifier(
        n_estimators=300, max_depth=None, min_samples_leaf=3,
        class_weight='balanced', random_state=42, n_jobs=-1
    )
    rf_model.fit(X_train, y_train)
    rf_pred = rf_model.predict(X_test)
    rf_pred_proba = rf_model.predict_proba(X_test)[:, 1]
    rf_auc = roc_auc_score(y_test, rf_pred_proba)
    rf_cm = confusion_matrix(y_test, rf_pred)
    print(classification_report(y_test, rf_pred, target_names=['Legit (0)', 'Fraud (1)']))
    print(f"ROC-AUC: {rf_auc:.4f}")

    # ---- Model 2: SVM (Linear) ----
    print("\n" + "=" * 65 + "\n  MODEL 2: SVM (Linear Kernel)\n" + "=" * 65)
    svm_model = SVC(kernel='linear', C=10, class_weight='balanced', probability=True, random_state=42)
    svm_model.fit(X_train_scaled, y_train)
    svm_pred = svm_model.predict(X_test_scaled)
    svm_pred_proba = svm_model.predict_proba(X_test_scaled)[:, 1]
    svm_auc = roc_auc_score(y_test, svm_pred_proba)
    svm_cm = confusion_matrix(y_test, svm_pred)
    print(classification_report(y_test, svm_pred, target_names=['Legit (0)', 'Fraud (1)']))
    print(f"ROC-AUC: {svm_auc:.4f}")

    # ---- Model 3: Decision Tree ----
    print("\n" + "=" * 65 + "\n  MODEL 3: DECISION TREE\n" + "=" * 65)
    dt_model = DecisionTreeClassifier(max_depth=5, min_samples_leaf=5, class_weight='balanced', random_state=42)
    dt_model.fit(X_train, y_train)
    dt_pred = dt_model.predict(X_test)
    dt_pred_proba = dt_model.predict_proba(X_test)[:, 1]
    dt_auc = roc_auc_score(y_test, dt_pred_proba)
    dt_cm = confusion_matrix(y_test, dt_pred)
    print(classification_report(y_test, dt_pred, target_names=['Legit (0)', 'Fraud (1)']))
    print(f"ROC-AUC: {dt_auc:.4f}")

    # ---- Comparison table ----
    print("\n" + "=" * 65 + "\n  MODEL COMPARISON\n" + "=" * 65)
    rf_report = classification_report(y_test, rf_pred, output_dict=True)
    svm_report = classification_report(y_test, svm_pred, output_dict=True)
    dt_report = classification_report(y_test, dt_pred, output_dict=True)

    comparison = pd.DataFrame({
        'Model': ['Random Forest', 'SVM (Linear)', 'Decision Tree'],
        'Accuracy': [rf_report['accuracy'], svm_report['accuracy'], dt_report['accuracy']],
        'Precision (Fraud)': [rf_report['1']['precision'], svm_report['1']['precision'], dt_report['1']['precision']],
        'Recall (Fraud)': [rf_report['1']['recall'], svm_report['1']['recall'], dt_report['1']['recall']],
        'F1 (Fraud)': [rf_report['1']['f1-score'], svm_report['1']['f1-score'], dt_report['1']['f1-score']],
        'ROC-AUC': [rf_auc, svm_auc, dt_auc]
    }).round(4)

    print("\n" + comparison.to_string(index=False))
    best_model = comparison.loc[comparison['Accuracy'].idxmax(), 'Model']
    print(f"\nBest model by Accuracy: {best_model}")
    comparison.to_csv(OUT_DIR / 'comparison_table.csv', index=False)

    # ---- Visualizations ----
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    fig.suptitle('Fraud Detection - Model Comparison\nRandom Forest | SVM (Linear) | Decision Tree', fontsize=13, fontweight='bold')

    models_list = ['Random Forest', 'SVM (Linear)', 'Decision Tree']
    cms = [rf_cm, svm_cm, dt_cm]
    aucs = [rf_auc, svm_auc, dt_auc]
    fpr_tprs = [roc_curve(y_test, rf_pred_proba), roc_curve(y_test, svm_pred_proba), roc_curve(y_test, dt_pred_proba)]
    colors_ = ['#1D9E75', '#7F77DD', '#BA7517']

    for i, (name, cm_i) in enumerate(zip(models_list, cms)):
        disp = ConfusionMatrixDisplay(confusion_matrix=cm_i, display_labels=['Legit', 'Fraud'])
        disp.plot(ax=axes[0, i], colorbar=False, cmap='Blues')
        axes[0, i].set_title(f'{name}\nConfusion Matrix')

    accs = [rf_report['accuracy'], svm_report['accuracy'], dt_report['accuracy']]
    bars = axes[0, 3].bar(models_list, accs, color=colors_)
    axes[0, 3].set_ylim(0, 1)
    axes[0, 3].set_title('Accuracy Comparison')
    axes[0, 3].set_ylabel('Accuracy')
    axes[0, 3].tick_params(axis='x', rotation=15)
    for bar, acc in zip(bars, accs):
        axes[0, 3].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, f'{acc:.3f}', ha='center', fontsize=9)

    for i, (name, (fpr_i, tpr_i, _), auc_i, col) in enumerate(zip(models_list, fpr_tprs, aucs, colors_)):
        axes[1, i].plot(fpr_i, tpr_i, color=col, lw=2, label=f'AUC = {auc_i:.3f}')
        axes[1, i].plot([0, 1], [0, 1], 'k--', lw=1)
        axes[1, i].set_xlabel('False Positive Rate')
        axes[1, i].set_ylabel('True Positive Rate')
        axes[1, i].set_title(f'{name}\nROC Curve')
        axes[1, i].legend(loc='lower right', fontsize=8)

    bars2 = axes[1, 3].bar(models_list, aucs, color=colors_)
    axes[1, 3].set_ylim(0, 1)
    axes[1, 3].set_title('ROC-AUC Comparison')
    axes[1, 3].set_ylabel('AUC Score')
    axes[1, 3].tick_params(axis='x', rotation=15)
    for bar, auc_i in zip(bars2, aucs):
        axes[1, 3].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, f'{auc_i:.3f}', ha='center', fontsize=9)

    plt.tight_layout()
    plt.savefig(OUT_DIR / 'model_comparison_dashboard.png', dpi=150, bbox_inches='tight')
    print(f"\nSaved: {OUT_DIR / 'model_comparison_dashboard.png'}")

    fig2, ax2 = plt.subplots(figsize=(8, 6))
    rf_imp = pd.Series(rf_model.feature_importances_, index=feature_cols).sort_values(ascending=False).head(10)
    ax2.barh(rf_imp.index[::-1], rf_imp.values[::-1], color='#1D9E75')
    ax2.set_title('Top 10 Features (Random Forest Importance)', fontweight='bold')
    ax2.set_xlabel('Importance')
    plt.tight_layout()
    plt.savefig(OUT_DIR / 'feature_importance.png', dpi=150, bbox_inches='tight')
    print(f"Saved: {OUT_DIR / 'feature_importance.png'}")

    print("\n" + "=" * 65 + "\n  DONE\n" + "=" * 65)
    print(comparison.to_string(index=False))
    print(f"\nBest Model: {best_model}")


if __name__ == "__main__":
    main()
