# Financial Fraud Detection: Synthetic Data, Model Comparison & Explainability

An internship project on detecting financial-statement fraud from a small
real dataset (46 companies, 40 financial-ratio features across 5 years),
tackling the class-imbalance / small-N problem with synthetic data
generation, then comparing classifiers trained on each data source, and
finally explaining their predictions with SHAP.

A full narrative write-up (methodology, theory, and results discussion for
all three stages) is available as a separate report; this repo is the code
and result artifacts behind it.

## Pipeline

1. **Synthetic data generation** (`src/synthetic_data_generation/`) — two
   independent generators are fit on the real data and each produces 500
   synthetic records:
   - **Bayesian Network**: structure learned via Hill-Climb Search + BIC,
     parameters learned with a Dirichlet-prior Bayesian estimator, on
     quantile-discretised features.
   - **Gaussian Copula**: fit with the [SDV](https://sdv.dev/) library.

2. **Synthetic data quality evaluation** (`src/evaluation/`) — for each
   generator: a Kolmogorov-Smirnov test and distribution overlay per
   feature, a correlation-matrix comparison, and a Distance-to-Closest-Record
   (DCR) privacy check.

3. **Model comparison** (`src/model_comparison/`) — Random Forest, Linear
   SVM, and Decision Tree, compared across three training strategies:
   - **Approach A**: trained on Gaussian Copula synthetic data, tested on real data
   - **Approach B**: trained on Bayesian Network synthetic data, tested on real data
   - **Approach C**: trained and tested on real data only (80/20 split)

   Approaches A and B use `StandardScaler` → `SelectKBest` → tuned classifier
   pipelines with Grid/RandomizedSearchCV (5-fold stratified CV). Approach C
   uses lightly hand-tuned models (class-imbalance handled via
   `class_weight='balanced'`).

4. **Explainability** (`src/explainability/`) — SHAP applied to all nine
   trained models (3 classifiers × 3 data strategies): bar plots (global
   feature importance), beeswarm plots (direction of effect), and waterfall
   plots (a single example prediction explained).

## Repo layout

```
data/
  real/                       real_fraud_data.csv (46 firms, 40 features, target y)
  synthetic/
    bayesian_network/         BN-generated synthetic data (raw + cleaned-header versions)
    gaussian_copula/          GC-generated synthetic data (raw + cleaned-header versions)
src/
  synthetic_data_generation/  the two generators
  evaluation/                 KS test + DCR scripts for each generator
  model_comparison/           the three training pipelines (A / B / C)
  explainability/             SHAP analysis scripts
results/
  synthetic_data_quality/     correlation heatmaps, distribution plots, DCR plots
  model_comparison/           comparison tables, best_model.pkl, plots, run logs (per approach)
  shap_explainability/        SHAP bar/beeswarm/waterfall plots + raw values (per approach, per model)
```

Each `data/synthetic/<generator>/` folder has two CSVs: a `_raw` version
(straight out of the generator) and a cleaned version with the real
financial-ratio column headers (`GPNS_Y1` ... `IATA_Y5`) — the latter is
what the model-comparison and SHAP scripts train on. `data/real/` uses
generic `0..39,y` headers throughout, matching how the original dataset
was supplied.

> **Data is not included in this repo.** The underlying financial data is
> confidential, so `data/**/*.csv` is git-ignored — only the folder
> structure ships (via `.gitkeep`). See `data/README.md` for the exact
> schema expected in each location if you're supplying your own data.

## Setup

```bash
pip install -r requirements.txt
```

## Running the pipeline

Scripts use paths relative to the repo root (via `pathlib`), so run them
from anywhere — no need to `cd` into `src/`.

```bash
# 1. Generate synthetic data
python src/synthetic_data_generation/generate_bayesian_network.py
python src/synthetic_data_generation/generate_gaussian_copula.py

# 2. Evaluate synthetic data quality
python src/evaluation/ks_test_bayesian_network.py
python src/evaluation/dcr_bayesian_network.py
python src/evaluation/ks_test_gaussian_copula.py
python src/evaluation/dcr_gaussian_copula.py

# 3. Train & compare models
python src/model_comparison/train_gaussian_copula.py
python src/model_comparison/train_bayesian_network.py
python src/model_comparison/train_real_data_only.py

# 4. Explain the trained models
python src/explainability/shap_gc_bn_pipelines.py
python src/explainability/shap_real_pipeline.py
```

Note: step 1's generators write their output to `_raw` CSVs. The
`_with_headers` / cleaned CSVs already committed under `data/synthetic/`
(used by steps 3-4) were produced by manually attaching the real ratio
column names to a `_raw` output — re-running step 1 will regenerate new
`_raw` data (synthetic sampling is stochastic) but won't overwrite the
cleaned files used downstream, so results are reproducible from the
committed data even without re-running generation.

## Results at a glance

See `results/model_comparison/<approach>/comparison_table.csv` for exact
metrics. Full discussion of what the numbers mean, and the SHAP-based
explanation of *why* each pipeline's models behave the way they do, is in
the accompanying report.

## Requirements

Python 3.10+. See `requirements.txt`. `pgmpy` (Bayesian Network) and `sdv`
(Gaussian Copula) are the two synthetic-data libraries; `shap` is used for
explainability.
