"""
Kolmogorov-Smirnov test + distribution/correlation comparison: real vs
Gaussian Copula synthetic data. Reads already-generated CSVs (does not
regenerate them).
"""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import ks_2samp

ROOT = Path(__file__).resolve().parents[2]
REAL_FILE = ROOT / "data" / "real" / "real_fraud_data.csv"
SYNTH_FILE = ROOT / "data" / "synthetic" / "gaussian_copula" / "synthetic_gc_fraud_N500_raw.csv"
OUT_DIR = ROOT / "results" / "synthetic_data_quality"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    real_df = pd.read_csv(REAL_FILE)
    synthetic_df = pd.read_csv(SYNTH_FILE)
    feature_cols = [col for col in real_df.columns if col != 'y']

    print("KS Test Results - Real vs Synthetic (Gaussian Copula)")
    print(f"{'Feature':<10} {'KS Statistic':>14} {'P-Value':>12} {'Result'}")
    print("-" * 55)
    for col in feature_cols:
        stat, p_value = ks_2samp(real_df[col], synthetic_df[col])
        result = "PASS" if p_value > 0.05 else "FAIL"
        print(f"{col:<10} {stat:>14.4f} {p_value:>12.4f}   {result}")

    n_cols = len(feature_cols)
    n_rows = (n_cols + 4) // 5
    fig, axes = plt.subplots(n_rows, 5, figsize=(20, n_rows * 3))
    axes = axes.flatten()
    for i, col in enumerate(feature_cols):
        axes[i].hist(real_df[col], bins=20, alpha=0.5, color='steelblue', label='Real', density=True)
        axes[i].hist(synthetic_df[col], bins=20, alpha=0.5, color='coral', label='Synthetic', density=True)
        axes[i].set_title(f"Feature {col}", fontsize=8)
        axes[i].legend(fontsize=6)
        axes[i].tick_params(labelsize=6)
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)
    plt.suptitle("Distribution Comparison - Real vs Synthetic (Gaussian Copula)", fontsize=12, fontweight='bold', y=1.01)
    plt.tight_layout()
    dist_path = OUT_DIR / "distribution_comparison_gaussian_copula.png"
    plt.savefig(dist_path, dpi=150, bbox_inches='tight')
    print(f"Distribution plot saved - {dist_path}")

    fig, axes = plt.subplots(1, 2, figsize=(22, 18))
    sns.heatmap(real_df.corr(), annot=False, cmap="coolwarm", ax=axes[0], vmin=-1, vmax=1)
    axes[0].set_title("Real Data - Correlation Matrix", fontsize=13, fontweight='bold')
    sns.heatmap(synthetic_df.corr(), annot=False, cmap="coolwarm", ax=axes[1], vmin=-1, vmax=1)
    axes[1].set_title("Synthetic Data - Correlation Matrix", fontsize=13, fontweight='bold')
    plt.tight_layout()
    heatmap_path = OUT_DIR / "correlation_heatmap_gaussian_copula.png"
    plt.savefig(heatmap_path, dpi=150, bbox_inches='tight')
    print(f"Heatmap saved - {heatmap_path}")


if __name__ == "__main__":
    main()
