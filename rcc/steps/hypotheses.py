"""Feature sets and hypotheses H1 and H2 within MPUH."""
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from rcc import config as cfg
from rcc.state import S
from rcc.cv import _impute_cols, _prob, oof_predict
from rcc.features import h1_sets
from rcc.models import fit_tuned, get_models
from rcc.statistics import (
    _logit,
    boot_auc,
    boot_delta,
    calib_ci,
    calibration_stats,
    delong_test,
    lrt_added,
)
from rcc.steps._runner import step


@step()
def define_feature_sets():
    """H1 helpers: feature sets, penalty tuning (one-SE rule) and tests."""
    S.PRIMARY_ARM = dict(use_smote=cfg.PRIMARY_SMOTE, use_class_weight=cfg.PRIMARY_CW)
    FEAT_CLASS = np.array([n.split("__")[1] for n in S.feature_names_all])
    S.TEXTURE_IDX = np.where(np.isin(FEAT_CLASS, ["glcm", "glrlm", "glszm", "gldm"]))[0]
    S.SHAPE_IDX = np.where(FEAT_CLASS == "shape")[0]
    S.ATT_IDX = np.array(S.ATTEN)
    S.ALL_IDX = np.arange(len(S.feature_names_all))


@step(skip_if="SKIP_MPUH_ANALYSES")
def h1_within_mpuh():
    """H1 within mpuh."""
    H1_PROB, H1_AUCS, H1_PARAMS = {}, defaultdict(list), defaultdict(list)
    for kind, n_rep in [("LR", cfg.H1_REPEATS_LR), ("RF", cfg.H1_REPEATS_RF)]:
        n_rep = min(n_rep, cfg.N_REPEATS)
        probs = {s: np.zeros((n_rep, len(S.y))) for s in cfg.SET_ORDER}
        for r in range(n_rep):
            for k in range(r * cfg.N_FOLDS, (r + 1) * cfg.N_FOLDS):
                tr, te = S.FOLDS[k]
                for s, cols in h1_sets(S.X_all[tr]).items():
                    Xf = _impute_cols(S.X_all, tr, list(cols))
                    m, best = fit_tuned(kind, Xf[tr], S.y[tr], S.GROUPS[tr])
                    probs[s][r, te] = _prob(m, Xf[te])
                    H1_PARAMS[(kind, s)].append(best)
            for s in cfg.SET_ORDER:
                H1_AUCS[(kind, s)].append(roc_auc_score(S.y, probs[s][r]))
            print(f"  H1 {kind}: repeat {r + 1}/{n_rep} done", flush=True)
        for s in cfg.SET_ORDER:
            H1_PROB[(kind, s)] = probs[s].mean(0)         # each patient: mean over repeats

    rows = []
    for kind in ["LR", "RF"]:
        ref = H1_PROB[(kind, "Attenuation")]
        for s in cfg.SET_ORDER:
            p = H1_PROB[(kind, s)]; lo, hi = boot_auc(S.y, p)
            row = {"Classifier": kind, "Feature set": s,
                   "AUC (95% CI)": f"{roc_auc_score(S.y, p):.3f} ({lo:.3f}, {hi:.3f})",
                   "AUC per repeat, mean ± SD": f"{np.mean(H1_AUCS[(kind, s)]):.3f} ± "
                                               f"{(np.std(H1_AUCS[(kind, s)], ddof=1) if len(H1_AUCS[(kind, s)]) > 1 else 0):.3f}"}
            if s != "Attenuation":
                dlo, dhi, se = boot_delta(S.y, p, ref)
                z, pv = delong_test(S.y, p, ref)
                row |= {"ΔAUC vs attenuation (95% CI)": f"{roc_auc_score(S.y, p) - roc_auc_score(S.y, ref):+.3f} "
                                                         f"({dlo:+.3f}, {dhi:+.3f})",
                        "DeLong p": round(pv, 4), "MDE (80% power)": round(2.80 * se, 3)}
            if kind == "LR":
                C_sel = [b["clf__C"] for b in H1_PARAMS[(kind, s)]]
                row["median C chosen"] = float(np.median(C_sel))
            rows.append(row)
    h1_internal = pd.DataFrame(rows)
    print("\n[H1 internal] penalty tuned per set by inner log-loss (nested, one-SE rule); probabilities averaged over repeats\n")
    print(h1_internal.to_string(index=False))
    h1_internal.to_csv(S.OUT / "table29_h1_internal.csv", index=False)

    # one-degree-of-freedom test: out-of-fold texture score added to the attenuation model
    lrt_rows = []
    for kind in ["LR", "RF"]:
        for s in ["Texture only", "Radiomic set"]:
            stat, pv, coef = lrt_added(S.y, S.X_all[:, S.ATT_IDX], _logit(H1_PROB[(kind, s)]))
            lrt_rows.append({"Score from": f"{kind}, {s}", "LR chi2 (1 df)": round(stat, 3),
                             "p": round(pv, 4), "standardised coefficient": round(coef, 3)})
    h1_lrt = pd.DataFrame(lrt_rows)
    print("\n[H1 internal] attenuation (4 features) + out-of-fold score, likelihood-ratio test\n")
    print(h1_lrt.to_string(index=False))
    h1_lrt.to_csv(S.OUT / "table30_h1_lrt_internal.csv", index=False)
    print("\nH1 is refuted internally if a lower CI bound of ΔAUC for 'Attenuation + texture' is above 0,")
    print("or the texture-score test is significant.")


@step(skip_if="SKIP_MPUH_ANALYSES")
def h2_within_mpuh():
    """H2: calibration shift predicted from training at a balanced prior."""
    S.pi_int = float(S.y.mean())
    H2_PRED = float(_logit(S.pi_int))
    print(f"MPUH prevalence {S.pi_int:.3f}: predicted intercept shift logit(pi) = {H2_PRED:.2f}\n")
    h2_rows = []
    for (arm, name), p in S._abl_probs.items():
        kw = cfg.ARMS[arm]
        corrected = kw["use_smote"] or (kw["use_class_weight"] and name in
                    ["Logistic Regression", "SVM", "Random Forest", "LightGBM", "XGBoost"])
        cs = calibration_stats(S.y, p)
        row = {"Model": name, "Arm": arm, "AUC": round(roc_auc_score(S.y, p), 3),
               "observed intercept": round(cs["Calib intercept"], 2),
               "predicted": round(H2_PRED if corrected else 0.0, 2),
               "slope": round(cs["Calib slope"], 2)}
        if name == "Logistic Regression":
            _, _, i_lo, i_hi = calib_ci(S.y, p)
            row["intercept 95% CI"] = f"({i_lo:.2f}, {i_hi:.2f})"
        h2_rows.append(row)
    h2 = pd.DataFrame(h2_rows)
    print("[H2] logistic regression is the formal test; other models are descriptive\n")
    print(h2[h2.Model == "Logistic Regression"].to_string(index=False))
    h2.to_csv(S.OUT / "table31_h2_predicted_shift.csv", index=False)
    print("\nXGBoost in 'SMOTE + class_weight' is corrected twice, so its predicted shift is 2 x logit(pi).")

    # MLP check: is the drop without SMOTE caused by early stopping?
    mlp_rows = []
    for es in [True, False]:
        for arm in ["SMOTE only", "neither"]:
            pipe = get_models(S.n_cc, S.n_ncc, mlp_early_stopping=es, **cfg.ARMS[arm])["MLP"]
            aucs = [roc_auc_score(S.y, oof_predict(pipe, fold_ids=[r * cfg.N_FOLDS + k for k in range(cfg.N_FOLDS)]))
                    for r in range(cfg.ABLATION_REPEATS)]
            mlp_rows.append({"early stopping": es, "arm": arm, "AUC": round(float(np.mean(aucs)), 3)})
    mlp_df = pd.DataFrame(mlp_rows)
    print("\n[MLP check] AUC with and without early stopping\n", mlp_df.to_string(index=False))
    mlp_df.to_csv(S.OUT / "table32_mlp_early_stopping.csv", index=False)
