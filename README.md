# CT texture vs attenuation for clear-cell RCC

Code for *"Does CT texture add value beyond attenuation for clear-cell versus non-clear-cell renal cell carcinoma? A hypothesis-driven study with bidirectional validation."*

The study asks whether CT texture features separate clear-cell renal cell carcinoma (ccRCC) from non-ccRCC better than the attenuation of the tumour volume alone, and whether class-imbalance corrections distort predicted probabilities. Feature sets are compared inside the same tuned classifier, and models are validated in both directions between a single-centre cohort (MPUH) and the public KiTS23 cohort.

## Repository layout

```
rcc/
  config.py          settings and analysis constants
  data.py            loading the PyRadiomics exports, labels, shared-scan audit
  features.py        feature filters fitted inside training folds, feature sets
  models.py          classifiers and penalty tuning (one-SE rule)
  cv.py              cross-validation and out-of-fold predictions
  statistics.py      calibration, DeLong and likelihood-ratio tests, bootstrap intervals
  plots.py           figures
  state.py           variables shared between steps during a run
  pipeline.py        runs every step in order
  steps/             one function per analysis, in the order of the paper
    setup.py  cohort.py  benchmark.py  hypotheses.py  kits23.py  reverse.py  sensitivity.py
scripts/
  extract_m45_features.py   re-extraction for the cortex-normalisation and resampling analyses
notebooks/
  RCC_pipeline.ipynb        runs the steps with the narrative of the paper
tools/
  compare_results.py        compares two results folders table by table
```

## Data

- **MPUH** (132 patients): PyRadiomics feature files, one CSV per patient. Not public; held by Muljibhai Patel Urological Hospital, Nadiad.
- **KiTS23** (361 patients): public, <https://github.com/neheller/kits23>. Features are extracted with the same PyRadiomics settings as MPUH.

No patient data are included in this repository.

## Running

**Colab.** Open `notebooks/RCC_pipeline.ipynb` in Google Colab and choose *Runtime → Run all*. The first cell clones this repository and installs the pinned requirements.

**Locally.**

```bash
pip install -r requirements.txt
python -m rcc.pipeline                # every step, in order
```

Set paths in `rcc/config.py` (`DATA_DIR`, `KITS_CSV`) or before running, e.g. `cfg.KITS_CSV = "..."`. Tables, figures and `versions.json` are written to `results/`.

## Reproducibility

- Fixed seeds (`SEED = 42`) for cross-validation, bootstrap and models.
- Inner cross-validation scores are rounded to 4 decimals before the one-SE rule, so machine-level rounding cannot change the selected model.
- scikit-learn, imbalanced-learn, XGBoost and LightGBM are pinned in `requirements.txt`; the versions used are saved to `results/versions.json`.
- Settings and KiTS23 predictions of the frozen MPUH models are saved to `results/`.

To confirm that a change leaves the results unchanged:

```bash
python tools/compare_results.py path/to/old_results results
```
