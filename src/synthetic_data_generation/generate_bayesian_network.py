"""
Bayesian Network synthetic data generator.

Fits a Bayesian Network to the real financial-fraud dataset (structure
learned with Hill-Climb Search + BIC, parameters learned with a Bayesian
estimator over Dirichlet priors) and samples 500 synthetic records from it.

Continuous features are discretised into 4 quantile bins before structure
learning (pgmpy's discrete BN cannot model continuous variables directly),
and the sampled discrete bin labels are converted back to continuous
values by drawing uniformly within each bin's real-valued edges.

Input:
    data/real/real_fraud_data.csv
Output:
    data/synthetic/bayesian_network/synthetic_bn_fraud_N500_raw.csv
    results/synthetic_data_quality/correlation_heatmap_bayesian_network.png
"""
import warnings
warnings.filterwarnings('ignore')
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pgmpy.models import BayesianNetwork
from pgmpy.estimators import HillClimbSearch, BicScore, BayesianEstimator
from pgmpy.sampling import BayesianModelSampling
from sklearn.preprocessing import KBinsDiscretizer

ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = ROOT / "data" / "real" / "real_fraud_data.csv"
OUT_DATA_DIR = ROOT / "data" / "synthetic" / "bayesian_network"
OUT_RESULTS_DIR = ROOT / "results" / "synthetic_data_quality"
N_SAMPLES = 500


def main():
    OUT_DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUT_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # ── Load data ────────────────────────────────────────────────────────
    df = pd.read_csv(DATA_FILE)

    # ── Discretize all continuous columns + store bin edges ───────────────
    df_clean = df.copy()
    feature_cols = [col for col in df_clean.columns if col != 'y']
    discretizers = {}

    for col in feature_cols:
        kbd = KBinsDiscretizer(n_bins=4, encode='ordinal', strategy='quantile')
        df_clean[col] = kbd.fit_transform(df_clean[[col]]).astype(int).astype(str)
        discretizers[col] = kbd

    df_clean['y'] = df_clean['y'].astype(str)

    # ── Structure learning ──────────────────────────────────────────────
    hc = HillClimbSearch(df_clean)
    best_structure = hc.estimate(
        scoring_method=BicScore(df_clean),
        max_iter=500,
        show_progress=False
    )

    # ── Parameter learning ──────────────────────────────────────────────
    model = BayesianNetwork(best_structure.edges())
    model.fit(
        df_clean,
        estimator=BayesianEstimator,
        prior_type='dirichlet',
        pseudo_counts=10
    )

    # ── Generate synthetic data (discrete bin labels) ──────────────────
    inference = BayesianModelSampling(model)
    synthetic_df = inference.forward_sample(size=N_SAMPLES, show_progress=False)

    # ── Convert bin labels back to continuous values ────────────────────
    for col in feature_cols:
        bin_edges = discretizers[col].bin_edges_[0]

        def to_continuous(bin_label, edges=bin_edges):
            idx = int(bin_label)
            low = edges[idx]
            high = edges[idx + 1]
            return np.random.uniform(low, high)

        synthetic_df[col] = synthetic_df[col].apply(to_continuous)

    synthetic_df['y'] = synthetic_df['y'].astype(int)

    # ── Save ─────────────────────────────────────────────────────────────
    out_path = OUT_DATA_DIR / f"synthetic_bn_fraud_N{N_SAMPLES}_raw.csv"
    synthetic_df.to_csv(out_path, index=False)
    print(f"Done - {out_path.name} saved ({synthetic_df.shape})")
    print(f"\nClass distribution:\n{synthetic_df['y'].value_counts()}")
    print(f"\nSample of continuous values:\n{synthetic_df.head()}")

    # ── Correlation heatmap ─────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(22, 18))

    sns.heatmap(df.corr(), annot=False, cmap="coolwarm", ax=axes[0], vmin=-1, vmax=1)
    axes[0].set_title("Real Data - Correlation Matrix", fontsize=13, fontweight='bold')

    sns.heatmap(synthetic_df.corr(), annot=False, cmap="coolwarm", ax=axes[1], vmin=-1, vmax=1)
    axes[1].set_title("Synthetic Data - Correlation Matrix", fontsize=13, fontweight='bold')

    plt.tight_layout()
    heatmap_path = OUT_RESULTS_DIR / "correlation_heatmap_bayesian_network.png"
    plt.savefig(heatmap_path, dpi=150, bbox_inches='tight')
    print(f"Heatmap saved - {heatmap_path}")


if __name__ == "__main__":
    main()
