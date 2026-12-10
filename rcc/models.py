"""Classifiers, SMOTE that adapts to the minority count, and penalty tuning with the one-SE rule."""
from collections import Counter

import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVC

try:
    from lightgbm import LGBMClassifier
except ImportError:
    pass
try:
    from xgboost import XGBClassifier
except ImportError:
    pass

from rcc import config as cfg
from rcc.state import S


class SafeSMOTE(SMOTE):
    """SMOTE that never asks for more neighbours than the minority class has."""
    def fit_resample(self, X, y):
        n_min = min(Counter(y).values())
        if n_min < 2:
            return X, y                       # nothing to interpolate
        self.k_neighbors = max(1, min(5, n_min - 1))
        return super().fit_resample(X, y)


def get_models(n_cc, n_ncc, use_smote=None, use_class_weight=None, mlp_early_stopping=True):
    use_smote = cfg.PRIMARY_SMOTE if use_smote is None else use_smote
    use_class_weight = cfg.PRIMARY_CW if use_class_weight is None else use_class_weight
    cw = "balanced" if use_class_weight else None
    scale_pos = (n_ncc / max(n_cc, 1)) if use_class_weight else 1.0
    base = {
        "Logistic Regression": LogisticRegression(
            penalty="elasticnet", solver="saga", l1_ratio=0.5, C=1.0,
            max_iter=2000, class_weight=cw, random_state=cfg.SEED),
        "SVM": CalibratedClassifierCV(
            SVC(kernel="rbf", C=1.0, gamma="scale",
                class_weight=cw, random_state=cfg.SEED), cv=3),
        "Random Forest": RandomForestClassifier(
            n_estimators=500, max_features="sqrt", min_samples_leaf=2,
            class_weight=cw, n_jobs=-1, random_state=cfg.SEED),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=3,
            subsample=0.8, min_samples_leaf=4, random_state=cfg.SEED),
        "AdaBoost": AdaBoostClassifier(
            n_estimators=200, learning_rate=0.5, random_state=cfg.SEED),
        "KNN": KNeighborsClassifier(
            n_neighbors=3, metric="euclidean", weights="distance", n_jobs=-1),
        "MLP": MLPClassifier(
            hidden_layer_sizes=(128, 64, 32), activation="relu", solver="adam",
            alpha=0.001, max_iter=500, early_stopping=mlp_early_stopping,
            validation_fraction=0.1, random_state=cfg.SEED),
    }
    if cfg.HAS_XGB:
        base["XGBoost"] = XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, scale_pos_weight=scale_pos, eval_metric="logloss",
            random_state=cfg.SEED, n_jobs=-1, verbosity=0)
    if cfg.HAS_LGB:
        base["LightGBM"] = LGBMClassifier(
            n_estimators=300, learning_rate=0.05, num_leaves=31, subsample=0.8,
            colsample_bytree=0.8, class_weight=cw,
            random_state=cfg.SEED, n_jobs=-1, verbose=-1)

    steps = [("scaler", RobustScaler())]
    if use_smote:
        steps.append(("smote", SafeSMOTE(random_state=cfg.SEED)))
    return {name: ImbPipeline(steps + [("clf", clf)])
            for name, clf in base.items()}


def _one_se(cv, kind):
    """Simplest candidate whose inner log-loss is within one SE of the best.
    (AUC cannot see over-shrinkage, so it would always pick the strongest penalty.)"""
    # Scores are rounded to 4 decimals so that rounding noise between machines cannot
    # change which setting is chosen.
    mean = np.round(cv["mean_test_score"], 4); n = sum(k.startswith("split") and k.endswith("test_score") for k in cv)
    se = np.round(cv["std_test_score"] / np.sqrt(n), 4)
    ok = np.where(mean >= mean.max() - se[mean.argmax()])[0]
    P = [cv["params"][j] for j in ok]
    if kind == "LR":                      # strongest regularisation = smallest C
        return min(P, key=lambda p: p["clf__C"])
    return max(P, key=lambda p: (p["clf__min_samples_leaf"], p["clf__max_features"] == "sqrt"))


def fit_tuned(kind, Xtr, ytr, gtr, arm=None, rule="one_se"):
    arm = S.PRIMARY_ARM if arm is None else arm
    steps = [("scaler", RobustScaler())]
    if arm["use_smote"]:
        steps.append(("smote", SafeSMOTE(random_state=cfg.SEED)))
    cw = "balanced" if arm["use_class_weight"] else None
    if kind == "LR":
        est, grid, nin = LogisticRegression(C=1.0, max_iter=5000, class_weight=cw), {"clf__C": cfg.LR_C}, 5
    else:
        est = RandomForestClassifier(n_estimators=cfg.RF_TREES, class_weight=cw, n_jobs=-1, random_state=cfg.SEED)
        grid, nin = cfg.RF_GRID, 3
    pipe = ImbPipeline(steps + [("clf", est)])
    gs = GridSearchCV(pipe, grid, scoring="neg_log_loss", refit=False, n_jobs=-1,   # proper scoring rule
                      cv=StratifiedGroupKFold(nin, shuffle=True, random_state=cfg.SEED))
    gs.fit(Xtr, ytr, groups=gtr)
    cv = gs.cv_results_
    best = _one_se(cv, kind) if rule == "one_se" else cv["params"][int(np.argmax(cv["mean_test_score"]))]
    return pipe.set_params(**best).fit(Xtr, ytr), best
