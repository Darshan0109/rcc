"""Settings and analysis constants.

Paths and switches can be changed before running, e.g. `cfg.DATA_DIR = "..."`.
The analysis constants define the study and should not be changed.
"""
from pathlib import Path

import numpy as np

DATA_DIR   = "/content/rcc study csv updated"
KITS_CSV   = "/content/drive/MyDrive/kits_out/kits23_features_with_phase.csv"
OUTPUT_DIR = "results"
META_CSV   = None

SEED       = 42
THRESHOLD  = 0.50
N_FOLDS    = 5
N_REPEATS  = 10

DROP_FILES = []
DUP_POLICY = "drop"
EXPECT_TOTAL, EXPECT_CC, EXPECT_NCC = 135, 103, 32

PRIMARY_SMOTE = False
PRIMARY_CW    = False
USE_CV_FILTER = False
H1_REPEATS_LR = 10
H1_REPEATS_RF = 3
H1_BOOT       = 2000

REF_BY = "pooled"

ARMS = {
    "SMOTE + class weights": dict(use_smote=True,  use_class_weight=True),
    "class weights only":    dict(use_smote=False, use_class_weight=True),
    "SMOTE only":            dict(use_smote=True,  use_class_weight=False),
    "neither":               dict(use_smote=False, use_class_weight=False),
}

SKIP_MPUH_ANALYSES       = False
SKIP_PENALTY_SENSITIVITY = False
SKIP_PROVENANCE          = False
SKIP_PREDICTION_EXPORT   = False

PALETTE = ["#2C6FAC", "#E05C2A", "#3A9A6E", "#9B3FA0",
           "#D4A017", "#1D7A8C", "#C0392B", "#27AE60", "#884EA0"]

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False; print("[WARN] xgboost missing")
try:
    from lightgbm import LGBMClassifier
    HAS_LGB = True
except ImportError:
    HAS_LGB = False; print("[WARN] lightgbm missing")
try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False; print("[WARN] shap missing")


ROOTS = ["/content", "/content/drive/MyDrive"]
NCC_TOKENS = ["ncrcc", "nccrcc", "non-ccrcc", "non_ccrcc", "nonccrcc",
              "prcc", "papillary", "chrcc", "chromophobe", "oncocytoma",
              "translocation", "tfe3", "tubulocystic", "sarcomatoid",
              "unclassified", "wilms", "nephroblastoma", "mcrn", "acd"]

VAR_THRESH, CV_THRESH, CORR_THRESH = 0.01, 1.0, 0.95
MIN_FEATURES = 5
NZV_FREQ_CUT, NZV_UNIQUE_CUT = 19.0, 10.0

CAL_BOOT = 1000
N_BOOT = 2000

RUN_NESTED    = True
N_ITER        = 15
NESTED_MODELS = None
GRIDS = {
    "Logistic Regression": {"clf__C": np.logspace(-3, 2, 12),
                            "clf__l1_ratio": [0.0, 0.25, 0.5, 0.75, 1.0]},
    "SVM": {"clf__estimator__C": np.logspace(-2, 3, 10),
            "clf__estimator__gamma": ["scale", "auto", 0.001, 0.01, 0.1]},
    "Random Forest": {"clf__n_estimators": [300, 500, 800],
                      "clf__max_depth": [None, 3, 5, 8],
                      "clf__min_samples_leaf": [1, 2, 4, 8],
                      "clf__max_features": ["sqrt", "log2", 0.3, 0.5]},
    "Gradient Boosting": {"clf__n_estimators": [100, 300, 500],
                          "clf__learning_rate": [0.01, 0.05, 0.1],
                          "clf__max_depth": [2, 3, 4],
                          "clf__subsample": [0.6, 0.8, 1.0]},
    "AdaBoost": {"clf__n_estimators": [100, 200, 400],
                 "clf__learning_rate": [0.05, 0.1, 0.5, 1.0]},
    "KNN": {"clf__n_neighbors": [3, 5, 7, 9, 11, 15],
            "clf__weights": ["uniform", "distance"],
            "clf__metric": ["euclidean", "manhattan"]},
    "MLP": {"clf__hidden_layer_sizes": [(32,), (64,), (64, 32), (128, 64, 32)],
            "clf__alpha": [1e-4, 1e-3, 1e-2, 1e-1],
            "clf__learning_rate_init": [1e-3, 5e-3, 1e-2]},
    "XGBoost": {"clf__n_estimators": [200, 300, 500],
                "clf__max_depth": [2, 3, 4, 6],
                "clf__learning_rate": [0.01, 0.05, 0.1],
                "clf__subsample": [0.6, 0.8, 1.0],
                "clf__colsample_bytree": [0.6, 0.8, 1.0],
                "clf__reg_lambda": [0.1, 1.0, 10.0]},
    "LightGBM": {"clf__n_estimators": [200, 300, 500],
                 "clf__num_leaves": [7, 15, 31],
                 "clf__learning_rate": [0.01, 0.05, 0.1],
                 "clf__min_child_samples": [5, 10, 20],
                 "clf__subsample": [0.6, 0.8, 1.0]},
}
N_PERM = 200
MATCHED_MODELS  = ["Logistic Regression", "Random Forest"]
TREE_MODELS = ["Random Forest", "Gradient Boosting", "XGBoost", "LightGBM", "AdaBoost"]
ABLATION_REPEATS = 3
PHASE_REPEATS = 5

SET_ORDER = ["Attenuation", "Texture only", "Attenuation + texture",
             "Attenuation + shape", "Radiomic set"]
LR_C = np.logspace(-3, 3, 13)
RF_GRID = {"clf__min_samples_leaf": [1, 3, 5], "clf__max_features": ["sqrt", 0.5]}
RF_TREES = 300
KITS_CV_REPEATS = 3

M45_DIR         = Path("/content/drive/MyDrive/rcc_m45")
MPUH_MANIFEST   = "/content/drive/MyDrive/rcc_m45/mpuh_manifest.csv"
MPUH_TUMOUR_LABEL = 1
MPUH_IMAGE_DIR  = "/content/drive/MyDrive/mpuh_images"
ISO_MM          = 1.0
KITS_KIDNEY     = "label"
RUN_EXTRACTION  = True
CORTEX_NORM     = "difference"
EXTRACT_PY = (Path(__file__).resolve().parents[1] / "scripts" / "extract_m45_features.py").read_text()
KO_DIR      = Path("/content/drive/MyDrive/rcc_m45")
KO_REPEATS  = 3
KO_NORM     = "difference"
