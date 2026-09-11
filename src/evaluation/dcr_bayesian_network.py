"""
Distance to Closest Record (DCR): a privacy check measuring, for each
synthetic row, its Euclidean distance (in standardised feature space) to
the nearest real row. Low DCR values suggest the generator may be
memorising / near-copying real records.
"""
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
REAL_FILE = ROOT / "data" / "real" / "real_fraud_data.csv"
SYNTH_FILE = ROOT / "data" / "synthetic" / "bayesian_network" / "synthetic_bn_fraud_N500_raw.csv"
OUT_DIR = ROOT / "results" / "synthetic_data_quality"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    real_df = pd.read_csv(REAL_FILE)
    synthetic_df = pd.read_csv(SYNTH_FILE)
    feature_cols = [col for col in real_df.columns if col != 'y']

    scaler = StandardScaler()
    real_scaled = scaler.fit_transform(real_df[feature_cols])
    synth_scaled = scaler.transform(synthetic_df[feature_cols])

    dcr_values = np.array([
        np.linalg.norm(real_scaled - row, axis=1).min() for row in synth_scaled
    ])

    print("DCR Results - Bayesian Network")
    print("-" * 40)
    print(f"Mean DCR   : {dcr_values.mean():.4f}")
    print(f"Median DCR : {np.median(dcr_values):.4f}")
    print(f"Min DCR    : {dcr_values.min():.4f}")
    print(f"Max DCR    : {dcr_values.max():.4f}")
    print(f"Std DCR    : {dcr_values.std():.4f}")
    print("-" * 40)
    print(f"Rows with DCR < 1.0 : {(dcr_values < 1.0).sum()} / {len(dcr_values)}")
    print(f"Rows with DCR < 0.5 : {(dcr_values < 0.5).sum()} / {len(dcr_values)}")

    plt.figure(figsize=(10, 5))
    plt.hist(dcr_values, bins=40, color='steelblue', edgecolor='white', alpha=0.85)
    plt.axvline(dcr_values.mean(), color='red', linestyle='--', linewidth=1.5, label=f'Mean = {dcr_values.mean():.3f}')
    plt.axvline(np.median(dcr_values), color='orange', linestyle='--', linewidth=1.5, label=f'Median = {np.median(dcr_values):.3f}')
    plt.xlabel('Distance to Closest Real Record', fontsize=11)
    plt.ylabel('Count of Synthetic Rows', fontsize=11)
    plt.title('DCR Distribution - Bayesian Network Synthetic Data', fontsize=13, fontweight='bold')
    plt.legend()
    plt.tight_layout()
    out_path = OUT_DIR / "dcr_bayesian_network.png"
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"DCR plot saved - {out_path}")


if __name__ == "__main__":
    main()
