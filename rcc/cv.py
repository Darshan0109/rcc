"""Cross-validation, out-of-fold predictions and nested cross-validation."""
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedGroupKFold

try:
    import shap
except ImportError:
    pass

from rcc import config as cfg
from rcc.state import S
from rcc.features import apply_selection, select_features
from rcc.models import fit_tuned
from rcc.statistics import compute_metrics, delong_test


def make_folds(y, groups, n_folds=cfg.N_FOLDS, n_repeats=cfg.N_REPEATS, seed=cfg.SEED):
    """Repeated stratified folds in which records sharing a source scan never
    straddle a split. With no shared scans this is exactly RepeatedStratifiedKFold."""
    Z = np.zeros(len(y))
    if len(np.unique(groups)) == len(groups):
        return list(RepeatedStratifiedKFold(n_splits=n_folds, n_repeats=n_repeats,
                                            random_state=seed).split(Z, y))
    return [f for r in range(n_repeats) for f in
            StratifiedGroupKFold(n_folds, shuffle=True, random_state=seed + r).split(Z, y, groups)]


def run_cv(X_raw, y, models, n_folds=cfg.N_FOLDS, n_repeats=cfg.N_REPEATS,
           threshold=cfg.THRESHOLD, seed=cfg.SEED):
    folds = make_folds(y, S.GROUPS, n_folds, n_repeats, seed)
    print(f"[CV] {n_folds} folds x {n_repeats} repeats = {len(folds)} paired estimates")

    # fold-wise feature selection, done once and shared by every classifier
    fold_cols, fold_imp, fold_reports = [], [], []
    for k, (tr, _) in enumerate(folds):
        rep = {}
        cols, imp = select_features(X_raw[tr], y[tr], report=rep)
        fold_cols.append(cols); fold_imp.append(imp); fold_reports.append(rep)
        if k < n_folds:                      # print the first repeat only
            print(f"  fold {k+1}: {rep['retained']} features retained "
                  f"(nan {rep['all_nan']}, var {rep['low_var']}, "
                  f"cv {rep['high_cv']}, corr {rep['high_corr']})")

    common = set(map(tuple, [fold_cols[0]]))
    inter = set(fold_cols[0].tolist())
    for c in fold_cols[1:]:
        inter &= set(c.tolist())
    print(f"  -> features common to all folds: {len(inter)}")

    results   = defaultdict(list)
    roc_store = defaultdict(list)
    pr_store  = defaultdict(list)
    cm_store, prob_store = {}, defaultdict(lambda: {"y_true": [], "y_prob": [], "y_pred": []})

    for name, pipe in models.items():
        print(f"\n  > {name}")
        oof_p = np.full(len(y), np.nan)      # indexed by PATIENT, not by fold
        for k, (tr, te) in enumerate(folds):
            cols, imp = fold_cols[k], fold_imp[k]
            nonnan = np.arange(X_raw.shape[1])[~np.all(np.isnan(X_raw[tr]), axis=0)]
            Xtr = apply_selection(X_raw[tr], cols, imp, nonnan)
            Xte = apply_selection(X_raw[te], cols, imp, nonnan)

            pipe.fit(Xtr, y[tr])
            clf = pipe.named_steps["clf"]
            if hasattr(clf, "predict_proba"):
                ypr = pipe.predict_proba(Xte)[:, 1]
            else:
                sc = pipe.decision_function(Xte)
                ypr = (sc - sc.min()) / (sc.max() - sc.min() + 1e-9)
            yp = (ypr >= threshold).astype(int)

            results[name].append(compute_metrics(y[te], yp, ypr))
            fpr, tpr, _ = roc_curve(y[te], ypr)
            roc_store[name].append((fpr, tpr, results[name][-1]["AUC-ROC"]))
            prec, rec, _ = precision_recall_curve(y[te], ypr)
            pr_store[name].append((rec, prec, results[name][-1]["AUC-PR"]))

            if k < cfg.N_FOLDS:      # one complete pass = each patient predicted once
                oof_p[te] = ypr

        d = pd.DataFrame(results[name])
        print(f"    AUC={d['AUC-ROC'].mean():.3f}+-{d['AUC-ROC'].std():.3f}  "
              f"Sens={d['Sensitivity'].mean():.3f}  Spec={d['Specificity'].mean():.3f}  "
              f"MCC={d['MCC'].mean():.3f}  Brier={d['Brier Score'].mean():.3f}")

        # built from the SAME predictions as the metrics above; patient order, so
        # prob_store[...]["y_true"] == y and any vector from oof_predict() pairs with it
        oof_yp = (oof_p >= threshold).astype(int)
        prob_store[name] = {"y_true": y.tolist(), "y_prob": oof_p.tolist(),
                            "y_pred": oof_yp.tolist()}
        cm_store[name] = confusion_matrix(y, oof_yp, labels=[0, 1])

    return results, roc_store, pr_store, cm_store, prob_store, fold_reports, sorted(inter)


def summarise(results):
    return pd.DataFrame({n: pd.DataFrame(f).mean() for n, f in results.items()}).T


def display_table(results):
    """Note: 'nccRCC Recall' == Specificity and 'nccRCC Precision' == NPV by
    definition. Both kept for convenience; report only one pair in the paper."""
    keys = ["AUC-ROC", "AUC-PR", "Accuracy", "Balanced Accuracy", "Sensitivity",
            "Specificity", "Precision (PPV)", "NPV", "F1-Score", "F2-Score",
            "MCC", "Cohen's Kappa", "Brier Score",
            "nccRCC Precision", "nccRCC Recall", "nccRCC F1"]
    rows = {}
    for n, f in results.items():
        d = pd.DataFrame(f)
        rows[n] = {m: f"{d[m].mean():.3f} \u00b1 {d[m].std():.3f}"
                   for m in keys if m in d.columns}
    return pd.DataFrame(rows).T


def check_consistency(results, cm_store, tol=0.02, n_folds=cfg.N_FOLDS):
    """Confusion matrices are pooled over the FIRST complete pass, so they are
    compared against the first n_folds fold estimates - not the repeat-averaged
    table, which is a different quantity."""
    print("\n[CHECK] pooled confusion matrix vs first-pass fold metrics")
    ok = True
    for n, cm in cm_store.items():
        tn, fp, fn, tp = cm.ravel()
        sens_cm, spec_cm = tp / (tp + fn), tn / (tn + fp)
        d = pd.DataFrame(results[n]).iloc[:n_folds]
        sens_tb, spec_tb = d["Sensitivity"].mean(), d["Specificity"].mean()
        bad = abs(sens_cm - sens_tb) > tol or abs(spec_cm - spec_tb) > tol
        ok &= not bad
        print(f"  {'!!' if bad else 'ok'} {n:<20} "
              f"sens cm={sens_cm:.3f} tbl={sens_tb:.3f} | "
              f"spec cm={spec_cm:.3f} tbl={spec_tb:.3f}")
    print("  (residual gaps are pooling vs fold-averaging; large ones are a bug)")
    return ok


def _prob(fitted, X):
    if hasattr(fitted, "predict_proba"):
        try:
            return fitted.predict_proba(X)[:, 1]
        except Exception:
            pass
    s = fitted.decision_function(X)
    return (s - s.min()) / (s.max() - s.min() + 1e-9)


def _impute_cols(X, tr, cols):
    """Median imputation fitted on the training rows only, fixed column subset."""
    med = np.nanmedian(X[np.ix_(tr, cols)], axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    out = X[:, cols].copy()
    return np.where(np.isnan(out), med, out)


def oof_predict(pipe, y_use=None, fold_ids=None, cols_override=None, verbose=False):
    """Pooled out-of-fold probabilities over one complete pass (each patient once)."""
    y_use = S.y if y_use is None else y_use
    fold_ids = S.FIRST_PASS if fold_ids is None else list(fold_ids)
    prob = np.full(len(y_use), np.nan)
    for k in fold_ids:
        tr, te = S.FOLDS[k]
        if cols_override is None:
            Xtr = apply_selection(S.X_all[tr], S.FOLD_COLS[k], S.FOLD_IMP[k], S.FOLD_NONNAN[k])
            Xte = apply_selection(S.X_all[te], S.FOLD_COLS[k], S.FOLD_IMP[k], S.FOLD_NONNAN[k])
        else:
            Xf = _impute_cols(S.X_all, tr, cols_override)
            Xtr, Xte = Xf[tr], Xf[te]
        f = clone(pipe).fit(Xtr, y_use[tr])
        prob[te] = _prob(f, Xte)
        if verbose:
            print(f"    fold {k+1} done", end="\r")
    return prob


def oof_cols(pipe, cols_fn, fold_ids=None):
    """Pooled OOF probabilities with a per-fold column list: cols_fn(k) -> indices."""
    prob = np.full(len(S.y), np.nan)
    for k in (S.FIRST_PASS if fold_ids is None else fold_ids):
        tr, te = S.FOLDS[k]
        Xf = _impute_cols(S.X_all, tr, list(cols_fn(k)))
        prob[te] = _prob(clone(pipe).fit(Xf[tr], S.y[tr]), Xf[te])
    return prob


def nested_threshold_eval(mname, inner_folds=5):
    """Pick the threshold inside each training partition (inner OOF), apply it to
    the held-out fold."""
    p_out = np.full(len(S.y), np.nan)
    thr = {"Youden J": np.full(len(S.y), np.nan), "Specificity >= 0.80": np.full(len(S.y), np.nan)}
    for k in S.FIRST_PASS:
        tr, te = S.FOLDS[k]
        Xtr = apply_selection(S.X_all[tr], S.FOLD_COLS[k], S.FOLD_IMP[k], S.FOLD_NONNAN[k])
        Xte = apply_selection(S.X_all[te], S.FOLD_COLS[k], S.FOLD_IMP[k], S.FOLD_NONNAN[k])
        p_in = np.full(len(tr), np.nan)
        for itr, ite in StratifiedGroupKFold(inner_folds, shuffle=True, random_state=cfg.SEED) \
                .split(Xtr, S.y[tr], S.GROUPS[tr]):
            p_in[ite] = _prob(clone(S.models[mname]).fit(Xtr[itr], S.y[tr][itr]), Xtr[ite])
        fpr, tpr, th = roc_curve(S.y[tr], p_in)
        thr["Youden J"][te] = min(th[int(np.argmax(tpr - fpr))], 1.0)
        ok = np.where(fpr <= 0.20)[0]
        thr["Specificity >= 0.80"][te] = min(th[ok[np.argmax(tpr[ok])]], 1.0) if len(ok) else 1.0
        p_out[te] = _prob(clone(S.models[mname]).fit(Xtr, S.y[tr]), Xte)
    rows = []
    for lab, t in thr.items():
        m = compute_metrics(S.y, (p_out >= t).astype(int), p_out)
        rows.append({"Rule (chosen in training folds)": lab,
                     "threshold range": f"{np.nanmin(t):.2f}-{np.nanmax(t):.2f}",
                     **{c: round(m[c], 3) for c in ["Sensitivity", "Specificity",
                                                    "Balanced Accuracy", "MCC"]},
                     "TP": m["TP"], "FN": m["FN"], "TN": m["TN"], "FP": m["FP"]})
    return pd.DataFrame(rows)


def oof_shap(model_name, fold_ids=None):
    fold_ids = S.FIRST_PASS if fold_ids is None else fold_ids
    if not cfg.HAS_SHAP:
        print("[SHAP] shap not installed"); return None
    acc = defaultdict(list)
    for k in fold_ids:
        tr, te = S.FOLDS[k]
        Xtr = apply_selection(S.X_all[tr], S.FOLD_COLS[k], S.FOLD_IMP[k], S.FOLD_NONNAN[k])
        Xte = apply_selection(S.X_all[te], S.FOLD_COLS[k], S.FOLD_IMP[k], S.FOLD_NONNAN[k])
        pipe = clone(S.models[model_name]).fit(Xtr, S.y[tr])
        clf = pipe.named_steps["clf"]
        Xte_s = pipe.named_steps["scaler"].transform(Xte)
        try:
            sv = shap.TreeExplainer(clf).shap_values(Xte_s)
        except Exception as e:
            print(f"[SHAP] TreeExplainer unavailable for {model_name} ({e}); "
                  "out-of-fold SHAP skipped."); return None
        sv = np.asarray(sv[1] if isinstance(sv, list) and len(sv) == 2 else sv)
        if sv.ndim == 3:
            sv = sv[..., 1]
        for j, ci in enumerate(S.FOLD_COLS[k]):
            acc[S.feature_names_all[ci]].append(np.abs(sv[:, j]).mean())
    if not acc:
        return None
    nf = len(fold_ids)
    allv = {f: v + [0.0] * (nf - len(v)) for f, v in acc.items()}   # zero where not selected
    df = (pd.DataFrame({"feature": list(acc),
                        "mean_abs_shap": [np.mean(v) for v in allv.values()],
                        "sd_across_folds": [np.std(v, ddof=1) for v in allv.values()],
                        "mean_abs_shap_present_only": [np.mean(v) for v in acc.values()],
                        "folds_present": [len(v) for v in acc.values()]})
          .sort_values("mean_abs_shap", ascending=False).reset_index(drop=True))
    return df


def subgroup_compare(idx, n_repeats=cfg.PHASE_REPEATS):
    """Attenuation vs fold-filtered radiomics, LR and RF, with CV run inside the subgroup."""
    ys, Xs, gs = S.y[idx], S.X_all[idx], S.GROUPS[idx]
    folds = make_folds(ys, gs, cfg.N_FOLDS, n_repeats)
    combos = [(m, s) for m in ["Logistic Regression", "Random Forest"]
              for s in ["Attenuation (4)", "Filtered set"]]
    aucs, first = defaultdict(list), {}
    for r in range(n_repeats):
        pr = {c: np.full(len(ys), np.nan) for c in combos}
        for k in range(r * cfg.N_FOLDS, (r + 1) * cfg.N_FOLDS):
            tr, te = folds[k]
            sel, _ = select_features(Xs[tr])
            for m, s in combos:
                cols = list(S.ATTEN) if s.startswith("Atten") else sel.tolist()
                Xf = _impute_cols(Xs, tr, cols)
                pr[(m, s)][te] = _prob(clone(S.models[m]).fit(Xf[tr], ys[tr]), Xf[te])
        for c in combos:
            aucs[c].append(roc_auc_score(ys, pr[c]))
            first.setdefault(c, pr[c])
    rows = []
    for m in ["Logistic Regression", "Random Forest"]:
        z, p = delong_test(ys, first[(m, "Filtered set")], first[(m, "Attenuation (4)")])
        for s in ["Attenuation (4)", "Filtered set"]:
            rows.append({"Classifier": m, "Feature set": s,
                         f"AUC over {n_repeats} repeats": f"{np.mean(aucs[(m, s)]):.3f} ± "
                                                         f"{np.std(aucs[(m, s)]):.3f}",
                         "DeLong Z (filtered vs atten.)": round(z, 3) if s == "Filtered set" else "—",
                         "p": round(p, 4) if s == "Filtered set" else "—"})
    return pd.DataFrame(rows)


def nested_lr(sets_fn, arm, rule, n_rep=cfg.H1_REPEATS_LR):
    """Nested CV for tuned LR. sets_fn(Xtr) -> {set: cols}. Returns mean probs, chosen C."""
    n_rep = min(n_rep, cfg.N_REPEATS); probs, Cs = defaultdict(lambda: np.zeros(len(S.y))), defaultdict(list)
    for k in range(n_rep * cfg.N_FOLDS):
        tr, te = S.FOLDS[k]
        for s, cols in sets_fn(S.X_all[tr]).items():
            Xf = _impute_cols(S.X_all, tr, list(cols))
            m, best = fit_tuned("LR", Xf[tr], S.y[tr], S.GROUPS[tr], arm=arm, rule=rule)
            probs[s][te] += _prob(m, Xf[te]) / n_rep
            Cs[s].append(best["clf__C"])
    return dict(probs), dict(Cs)
