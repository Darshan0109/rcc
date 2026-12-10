# CT texture vs attenuation for clear-cell RCC

Code for *"Does CT texture add value beyond attenuation for clear-cell versus non-clear-cell renal cell carcinoma? A hypothesis-driven study with bidirectional validation."*

The study asks whether CT texture features separate clear-cell renal cell carcinoma (ccRCC) from non-ccRCC better than the attenuation of the tumour volume alone, and whether class-imbalance corrections distort predicted probabilities. Feature sets are compared inside the same tuned classifier, and models are validated in both directions between a single-centre cohort and the public KiTS23 cohort.

## Contents

| File | Purpose |
|---|---|
| `RCC_pipeline.ipynb` | Full analysis: loading and label checks, feature filters, classifier benchmark, hypotheses H1 to H4, validation MPUH → KiTS23 and KiTS23 → MPUH, sensitivity analyses |

## Data

- **MPUH** (132 patients): PyRadiomics feature files, one CSV per patient. Not public; held by Muljibhai Patel Urological Hospital, Nadiad.
- **KiTS23** (361 patients): public, <https://github.com/neheller/kits23>. Features are extracted with the same PyRadiomics settings as MPUH.

No patient data are included in this repository.

## Running

1. Open `RCC_pipeline.ipynb` in Google Colab.
2. Set `DATA_DIR` (MPUH feature CSVs) and `KITS_CSV` (KiTS23 feature table) in the configuration cell.
3. *Runtime → Run all.* Tables, figures and `versions.json` are written to `results/`.

## Reproducibility

- Fixed seeds (`SEED = 42`) for cross-validation, bootstrap and models.
- Inner cross-validation scores are rounded to 4 decimals before the one-SE rule, so machine-level rounding cannot change the selected model.
- Library versions are saved to `results/versions.json`.
- Settings and KiTS23 predictions of the frozen MPUH models are saved to `results/`.

Tested with Python 3.13, scikit-learn 1.6.1, imbalanced-learn 0.14.2, XGBoost 3.4.1, LightGBM 4.6.0 and PyRadiomics 3.1.0a2.
