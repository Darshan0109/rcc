"""Benchmark of nine classifiers on the MPUH cohort and its supporting analyses."""
import json
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import mannwhitneyu
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    matthews_corrcoef,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import learning_curve, RandomizedSearchCV, StratifiedGroupKFold
from sklearn.utils.class_weight import compute_class_weight

from rcc import config as cfg
from rcc.state import S
from rcc.cv import (
    _impute_cols,
    _prob,
    check_consistency,
    display_table,
    make_folds,
    nested_threshold_eval,
    oof_cols,
    oof_predict,
    oof_shap,
    run_cv,
    subgroup_compare,
    summarise,
)
from rcc.data import _feat, _med_iqr
from rcc.features import apply_selection, cols_named, nzv_mask, select_features
from rcc.models import get_models
from rcc.plots import (
    _save,
    fig_boxplots,
    fig_calibration,
    fig_cms,
    fig_corr,
    fig_dca,
    fig_distributions,
    fig_importance,
    fig_missing,
    fig_pr,
    fig_reduction,
    fig_roc,
    fig_shap,
    fig_tsne,
)
from rcc.statistics import (
    boot_ci,
    boot_table,
    calibration_stats,
    calibration_verdict,
    delong_auc_ci,
    delong_test,
    mean_jaccard,
    metrics_at,
    net_benefit,
    nogueira_stability,
    run_stats,
)
from rcc.steps._runner import step


@step()
def near_zero_variance_audit():
    """Near zero variance audit."""
    _Xi = SimpleImputer(strategy="median").fit_transform(S.X_all)
    _old = np.nanvar(_Xi, axis=0) <= cfg.VAR_THRESH
    _new = nzv_mask(_Xi)
    nzv_audit = pd.DataFrame({
        "feature": S.feature_names_all,
        "class": [n.split("__")[1] for n in S.feature_names_all],
        "min": _Xi.min(0).round(4), "max": _Xi.max(0).round(4),
        "raw variance": _Xi.var(0), "removed by raw variance <= 0.01": _old,
        "removed by near-zero-variance rule": _new})
    nzv_audit = nzv_audit[_old | _new].sort_values(["class", "feature"])
    print(f"raw variance <= 0.01 removes {_old.sum()} features, near-zero-variance rule removes {_new.sum()}")
    print(nzv_audit.groupby("class")[["removed by raw variance <= 0.01",
                                      "removed by near-zero-variance rule"]].sum().to_string())
    nzv_audit.to_csv(S.OUT / "table28_nzv_audit.csv", index=False)


@step(skip_if="SKIP_MPUH_ANALYSES")
def run_benchmark():
    """Run benchmark."""
    S.models = get_models(S.n_cc, S.n_ncc)
    print(f"[MODELS] {len(S.models)}: " + ", ".join(S.models))

    print("\n[CV] fold-wise feature selection + evaluation")
    S.results, S.roc_store, S.pr_store, S.cm_store, S.prob_store, S.fold_reports, S.common_feats = \
        run_cv(S.X_all, S.y, S.models)

    S.display_df = display_table(S.results)
    S.summary    = summarise(S.results)
    pd.set_option("display.max_columns", None); pd.set_option("display.width", 300)
    print("\n" + "="*70)
    print("PERFORMANCE SUMMARY (mean \u00b1 SD, 5-fold CV, threshold "
          f"{cfg.THRESHOLD})")
    print("="*70)
    print(S.display_df.to_string())

    S.consistent = check_consistency(S.results, S.cm_store)

    S.wc_df, S.dl_df, S.cal_df, p_friedman, S.best_model = run_stats(S.results, S.prob_store)
    print("\n[DeLONG vs reference - PRIMARY pairwise test]\n", S.dl_df.to_string(index=False))
    print("\n[WILCOXON on paired fold estimates, Bonferroni]  — report the Nadeau-Bengio "
          "columns (NB t / NB p_Bonf):\n  the 50 folds share patients, so raw Wilcoxon p is "
          "anti-conservative\n", S.wc_df.to_string(index=False))
    print("\n[CALIBRATION - lower Brier/ECE better; slope ~1, intercept ~0 ideal]")
    print(S.cal_df.to_string(index=False))


@step(skip_if="SKIP_MPUH_ANALYSES")
def benchmark_figures():
    """Benchmark figures."""
    print("[FIGURES] generating...")
    fig_reduction(S.full_report)
    fig_missing(S.master_df)
    fig_corr(S.X_desc)
    fig_distributions(S.X_desc, S.y, S.names_desc)
    fig_roc(S.roc_store)
    fig_pr(S.pr_store, S.y)
    fig_cms(S.cm_store)
    fig_boxplots(S.results)
    fig_calibration(S.prob_store)
    fig_dca(S.prob_store, S.y)
    fig_importance(S.X_desc, S.y, S.names_desc)
    fig_shap(S.X_desc, S.y, S.names_desc)
    fig_tsne(S.X_desc, S.y)

    S.display_df.to_csv(S.OUT / "table1_performance.csv")
    S.wc_df.to_csv(S.OUT / "table2_wilcoxon.csv", index=False)
    S.dl_df.to_csv(S.OUT / "table3_delong.csv", index=False)
    S.cal_df.to_csv(S.OUT / "table4_calibration.csv", index=False)
    S.summary[["TP", "TN", "FP", "FN"]].round(1).to_csv(S.OUT / "table5_confusion_counts.csv")
    pd.DataFrame(S.fold_reports).to_csv(S.OUT / "table6_foldwise_selection.csv", index=False)
    pd.DataFrame({"feature": [S.feature_names_all[i] for i in S.common_feats]}).to_csv(
        S.OUT / "table7_features_common_to_all_folds.csv", index=False)

    print(f"\nDone -> {S.OUT.resolve()}")
    print(f"  cohort            : {S.n_tot} ({S.n_cc} ccRCC / {S.n_ncc} non-ccRCC)")
    print(f"  features/fold     : {[r['retained'] for r in S.fold_reports]}")
    print(f"  common to all folds: {len(S.common_feats)}")
    print(f"  best mean AUC     : {S.best_model}")
    print(f"  cm/metrics agree  : {S.consistent}")


@step()
def cache_folds():
    """Shared fold cache and helpers used by the analyses below."""
    S.FOLDS = make_folds(S.y, S.GROUPS)                 # identical to run_cv's splits
    S.FOLD_COLS, S.FOLD_IMP, S.FOLD_NONNAN, S.FOLD_REP = [], [], [], []
    for _tr, _ in S.FOLDS:
        _rep = {}
        _c, _i = select_features(S.X_all[_tr], S.y[_tr], report=_rep)
        S.FOLD_COLS.append(_c); S.FOLD_IMP.append(_i); S.FOLD_REP.append(_rep)
        S.FOLD_NONNAN.append(np.arange(S.X_all.shape[1])[~np.all(np.isnan(S.X_all[_tr]), axis=0)])
    S.FIRST_PASS = list(range(cfg.N_FOLDS))          # one complete pass = each patient predicted once
    print(f"[FOLDS] {len(S.FOLDS)} folds cached "
          f"({cfg.N_FOLDS} x {cfg.N_REPEATS}); identical splits to run_cv (same seed)")

    # reference model for every downstream analysis
    S.REF = getattr(S, "best_model", "Random Forest")
    print(f"[REF] reference classifier for CI / SHAP / DCA / threshold work: {S.REF}")


@step(skip_if="SKIP_MPUH_ANALYSES")
def selection_stability():
    """Feature-selection stability across folds."""
    Z_sel = np.zeros((len(S.FOLDS), S.X_all.shape[1]), int)
    for k, c in enumerate(S.FOLD_COLS):
        Z_sel[k, np.asarray(c)] = 1

    S.sel_sets = [set(np.asarray(c).tolist()) for c in S.FOLD_COLS]
    sel_freq = Z_sel.mean(0)
    ever = np.where(Z_sel.sum(0) > 0)[0]
    always = np.where(Z_sel.sum(0) == len(S.FOLDS))[0]

    stability_df = (pd.DataFrame({
        "feature": [S.feature_names_all[i] for i in ever],
        "selected_in_folds": Z_sel.sum(0)[ever],
        "selection_frequency": np.round(sel_freq[ever], 3)})
        .sort_values("selection_frequency", ascending=False).reset_index(drop=True))

    retained_per_fold = np.array([len(c) for c in S.FOLD_COLS])
    S.STABILITY = {
        "folds": len(S.FOLDS),
        "retained_median": int(np.median(retained_per_fold)),
        "retained_min": int(retained_per_fold.min()),
        "retained_max": int(retained_per_fold.max()),
        "selected_at_least_once": int(len(ever)),
        "selected_in_every_fold": int(len(always)),
        "mean_pairwise_jaccard": round(mean_jaccard(S.sel_sets), 3),
        "nogueira_stability": round(float(nogueira_stability(Z_sel)), 3),
    }
    print("[STABILITY]", json.dumps(S.STABILITY, indent=2))
    print(f"\nRetained per fold: median {S.STABILITY['retained_median']} "
          f"(range {S.STABILITY['retained_min']}-{S.STABILITY['retained_max']})")
    print("\nTop 15 by selection frequency:")
    print(stability_df.head(15).to_string(index=False))

    _cascade = pd.DataFrame(S.FOLD_REP)
    cascade_df = pd.DataFrame({
        "step": ["all-NaN", "near-zero variance", "high CV (unstable)", "high correlation"],
        "median_removed": [int(_cascade[c].median()) for c in
                           ["all_nan", "low_var", "high_cv", "high_corr"]],
        "min_removed": [int(_cascade[c].min()) for c in
                        ["all_nan", "low_var", "high_cv", "high_corr"]],
        "max_removed": [int(_cascade[c].max()) for c in
                        ["all_nan", "low_var", "high_cv", "high_corr"]]})
    print("\n[CASCADE across folds]")
    print(cascade_df.to_string(index=False))

    stability_df.to_csv(S.OUT / "table8_selection_stability.csv", index=False)
    cascade_df.to_csv(S.OUT / "table9_feature_cascade_foldwise.csv", index=False)


@step(skip_if="SKIP_MPUH_ANALYSES")
def confidence_intervals():
    """Bootstrap confidence intervals on pooled out-of-fold predictions."""
    _M = {
        "AUC-ROC":           lambda t, p: roc_auc_score(t, p),
        "AUC-PR":            lambda t, p: average_precision_score(t, p),
        "Balanced Accuracy": lambda t, p: balanced_accuracy_score(t, (p >= cfg.THRESHOLD).astype(int)),
        "Sensitivity":       lambda t, p: recall_score(t, (p >= cfg.THRESHOLD).astype(int), zero_division=0),
        "Specificity":       lambda t, p: recall_score(t, (p >= cfg.THRESHOLD).astype(int), pos_label=0, zero_division=0),
        "F1-Score":          lambda t, p: f1_score(t, (p >= cfg.THRESHOLD).astype(int), zero_division=0),
        "MCC":               lambda t, p: matthews_corrcoef(t, (p >= cfg.THRESHOLD).astype(int)),
        "Brier Score":       lambda t, p: brier_score_loss(t, p),
    }

    ci_rows = []
    for name in S.results:
        yt = np.array(S.prob_store[name]["y_true"]); yp = np.array(S.prob_store[name]["y_prob"])
        ci_rows.append({"Model": name, **boot_table(yt, yp, _M)})

    ci_df = pd.DataFrame(ci_rows).set_index("Model")
    print(f"[CI] pooled out-of-fold, stratified bootstrap, {cfg.N_BOOT} resamples\n")
    print(ci_df.to_string())
    ci_df.to_csv(S.OUT / "table10_performance_with_CI.csv")


@step(skip_if="SKIP_MPUH_ANALYSES")
def nested_cv():
    """Nested cross-validation with an inner hyperparameter search (20 to 40 min on one CPU core)."""
    NESTED_FOLDS  = S.FIRST_PASS          # one complete outer pass; extend for tighter SDs
    INNER_CV      = StratifiedGroupKFold(3, shuffle=True, random_state=cfg.SEED)

    nested_rows, nested_params, nested_prob = [], {}, {}
    if cfg.RUN_NESTED:
        print(f"[NESTED] {len(NESTED_FOLDS)} outer folds x {cfg.N_ITER} candidates x 3 inner folds")
        for name, pipe in S.models.items():
            grid = cfg.GRIDS.get(name)
            if grid is None or (cfg.NESTED_MODELS and name not in cfg.NESTED_MODELS):
                continue
            base = clone(pipe)
            try:                                    # avoid nested thread oversubscription
                base.set_params(clf__n_jobs=1)
            except ValueError:
                pass
            aucs, chosen, prob = [], [], np.full(len(S.y), np.nan)
            for k in NESTED_FOLDS:
                tr, te = S.FOLDS[k]
                Xtr = apply_selection(S.X_all[tr], S.FOLD_COLS[k], S.FOLD_IMP[k], S.FOLD_NONNAN[k])
                Xte = apply_selection(S.X_all[te], S.FOLD_COLS[k], S.FOLD_IMP[k], S.FOLD_NONNAN[k])
                rs = RandomizedSearchCV(clone(base), grid, n_iter=cfg.N_ITER, scoring="roc_auc",
                                        cv=INNER_CV, n_jobs=-1, random_state=cfg.SEED,
                                        refit=True, error_score=np.nan)
                rs.fit(Xtr, S.y[tr], groups=S.GROUPS[tr])
                p = _prob(rs.best_estimator_, Xte)
                aucs.append(roc_auc_score(S.y[te], p)); chosen.append(rs.best_params_)
                if k in S.FIRST_PASS:
                    prob[te] = p
            default_auc = pd.DataFrame(S.results[name])["AUC-ROC"].iloc[:len(NESTED_FOLDS)]
            nested_rows.append({"Model": name,
                                "AUC default": f"{default_auc.mean():.3f} ± {default_auc.std():.3f}",
                                "AUC tuned": f"{np.mean(aucs):.3f} ± {np.std(aucs, ddof=1):.3f}",
                                "Δ": round(np.mean(aucs) - default_auc.mean(), 3)})
            nested_params[name] = chosen
            nested_prob[name] = prob
            print(f"  {name:<20} default {default_auc.mean():.3f} -> tuned {np.mean(aucs):.3f}")

        nested_df = pd.DataFrame(nested_rows).sort_values("AUC tuned", ascending=False)
        print("\n[NESTED CV — tuned vs untuned, matched outer folds]")
        print(nested_df.to_string(index=False))
        nested_df.to_csv(S.OUT / "table11_nested_cv.csv", index=False)

        mode_rows = []
        for name, plist in nested_params.items():
            modal = {}
            for key in plist[0]:
                vals = [str(p[key]) for p in plist]
                modal[key] = Counter(vals).most_common(1)[0][0]
            mode_rows.append({"Model": name, **modal})
        pd.DataFrame(mode_rows).to_csv(S.OUT / "table12_nested_modal_params.csv", index=False)
        print("\nModal hyperparameters per model -> table12_nested_modal_params.csv")
        print("Report these as 'most frequently selected', NOT as a single tuned model:")
        print("the outer-fold estimate is only unbiased because no single configuration")
        print("was fixed in advance.")


@step(skip_if="SKIP_MPUH_ANALYSES")
def permutation_test():
    """Label-permutation test."""
    rng_perm = np.random.default_rng(cfg.SEED)

    S.obs_prob = np.array(S.prob_store[S.REF]["y_prob"])
    S.obs_true = np.array(S.prob_store[S.REF]["y_true"])
    obs_auc = roc_auc_score(S.obs_true, S.obs_prob)

    perm_aucs = []
    print(f"[PERM] {cfg.N_PERM} label shuffles x {cfg.N_FOLDS} folds for {S.REF} ...")
    for b in range(cfg.N_PERM):
        y_sh = rng_perm.permutation(S.y)
        p = oof_predict(S.models[S.REF], y_use=y_sh)          # filters are label-independent
        perm_aucs.append(roc_auc_score(y_sh, p))
        if (b + 1) % 25 == 0:
            print(f"  {b+1}/{cfg.N_PERM}", end="\r")
    perm_aucs = np.array(perm_aucs)
    p_perm = (1 + int((perm_aucs >= obs_auc).sum())) / (cfg.N_PERM + 1)

    PERM = {"model": S.REF, "observed_auc": round(float(obs_auc), 3),
            "null_mean_auc": round(float(perm_aucs.mean()), 3),
            "null_95th_pct": round(float(np.percentile(perm_aucs, 95)), 3),
            "n_permutations": cfg.N_PERM, "p_permutation": round(p_perm, 4)}
    PERM["p_floor"] = round(1 / (cfg.N_PERM + 1), 5)
    print("\n[PERM]", json.dumps(PERM, indent=2))
    if int((perm_aucs >= obs_auc).sum()) == 0:
        print(f"  No shuffle reached the observed AUC, so p is at its floor: "
              f"1/({cfg.N_PERM}+1) = {1/(cfg.N_PERM+1):.5f}.")
        print(f"  Report this as 'p < {1/(cfg.N_PERM+1):.3f} ({cfg.N_PERM} permutations)', not as "
              f"an exact p-value.")

    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.hist(perm_aucs, bins=25, color="#B8C4CE", edgecolor="white")
    ax.axvline(obs_auc, color=cfg.PALETTE[1], lw=2,
               label=f"observed {obs_auc:.3f} (p = {p_perm:.4f})")
    ax.axvline(0.5, color="grey", ls=":", lw=1, label="chance")
    ax.set_xlabel("AUC-ROC under permuted labels"); ax.set_ylabel("count")
    ax.set_title(f"Permutation null — {S.REF}"); ax.legend()
    _save(fig, "fig_permutation_null")
    pd.DataFrame({"perm_auc": perm_aucs}).to_csv(S.OUT / "table13_permutation_null.csv", index=False)


@step()
def define_baselines():
    """Baselines: tumour size and attenuation alone."""
    S.SIZE = cols_named([("shape", "MeshVolume"), ("shape", "VoxelVolume"),
                       ("shape", "SurfaceArea"), ("shape", "MajorAxisLength"),
                       ("shape", "Maximum3DDiameter")])
    S.ATTEN = cols_named([("firstorder", "Mean"), ("firstorder", "Median"),
                        ("firstorder", "90Percentile"), ("firstorder", "10Percentile")])


@step(skip_if="SKIP_MPUH_ANALYSES")
def baselines():
    """Baselines."""
    baseline_clf = clone(S.models["Logistic Regression"])

    BASELINES = {}
    if S.SIZE:
        BASELINES["Size only (LR)"] = S.SIZE
    if S.SIZE and S.ATTEN:
        BASELINES["Size + attenuation (LR)"] = S.SIZE + S.ATTEN
    if S.ATTEN:
        BASELINES["Attenuation only (LR)"] = S.ATTEN

    base_rows = []
    for label, cols in BASELINES.items():
        p = oof_predict(baseline_clf, cols_override=cols)
        m = metrics_at(S.y, p)
        lo, hi = boot_ci(S.y, p, lambda t, q: roc_auc_score(t, q), n_boot=1000)
        z, pv = delong_test(S.y, S.obs_prob, p)
        base_rows.append({"Model": label, "n features": len(cols),
                          "AUC-ROC": f"{m['AUC-ROC']:.3f} ({lo:.3f}-{hi:.3f})",
                          "AUC-PR": round(m["AUC-PR"], 3),
                          "Balanced Acc.": round(m["Balanced Accuracy"], 3),
                          f"DeLong Z vs {S.REF}": round(z, 3),
                          "p": round(pv, 4)})

    _m = metrics_at(S.obs_true, S.obs_prob)
    _lo, _hi = boot_ci(S.obs_true, S.obs_prob, lambda t, q: roc_auc_score(t, q), n_boot=1000)
    base_rows.append({"Model": f"Full radiomics — {S.REF}",
                      "n features": S.STABILITY["retained_median"],
                      "AUC-ROC": f"{_m['AUC-ROC']:.3f} ({_lo:.3f}-{_hi:.3f})",
                      "AUC-PR": round(_m["AUC-PR"], 3),
                      "Balanced Acc.": round(_m["Balanced Accuracy"], 3),
                      f"DeLong Z vs {S.REF}": "—", "p": "—"})

    baseline_df = pd.DataFrame(base_rows)
    print("[BASELINE] incremental value of the full radiomic signature\n")
    print(baseline_df.to_string(index=False))
    baseline_df.to_csv(S.OUT / "table14_baseline_comparison.csv", index=False)
    print("\nIf the size/attenuation baseline is not clearly beaten, the honest claim is")
    print("that texture adds little beyond conventional measurements in this cohort.")


@step(skip_if="SKIP_MPUH_ANALYSES")
def matched_classifier():
    """Same classifier, different feature sets."""
    MATCHED_REPEATS = cfg.N_REPEATS          # AUC mean +- SD over repeats; DeLong on the first pass

    FOLD_COLS_NOCV = [select_features(S.X_all[tr], use_cv_filter=not cfg.USE_CV_FILTER)[0] for tr, _ in S.FOLDS]
    _att = list(S.ATTEN)
    FEATURE_SETS = {                     # first entry is the reference for DeLong
        "Attenuation (4)":            lambda k: _att,
        "Filtered set (as reported)": lambda k: S.FOLD_COLS[k],
        "Attenuation + filtered set": lambda k: sorted(set(_att) | set(S.FOLD_COLS[k].tolist())),
        ("With dispersion filter" if not cfg.USE_CV_FILTER else "No dispersion filter"):
                                      lambda k: FOLD_COLS_NOCV[k],
        ("Attenuation + dispersion-filtered set" if not cfg.USE_CV_FILTER else "Attenuation + unfiltered set"):
                                      lambda k: sorted(set(_att) | set(FOLD_COLS_NOCV[k].tolist())),
    }

    match_rows = []
    for mname in cfg.MATCHED_MODELS:
        ref_p = None
        for sname, fn in FEATURE_SETS.items():
            rep_auc, p0 = [], None
            for r in range(MATCHED_REPEATS):
                p = oof_cols(S.models[mname], fn, range(r * cfg.N_FOLDS, (r + 1) * cfg.N_FOLDS))
                rep_auc.append(roc_auc_score(S.y, p))
                p0 = p if p0 is None else p0
            ref_p = p0 if ref_p is None else ref_p
            a, lo, hi = delong_auc_ci(S.y, p0)
            z, pv = (np.nan, np.nan) if p0 is ref_p else delong_test(S.y, p0, ref_p)
            match_rows.append({
                "Classifier": mname, "Feature set": sname,
                "median n": int(np.median([len(fn(k)) for k in S.FIRST_PASS])),
                "AUC first pass (95% CI)": f"{a:.3f} ({lo:.3f}-{hi:.3f})",
                f"AUC over {MATCHED_REPEATS} repeats": f"{np.mean(rep_auc):.3f} ± "
                                                       f"{(np.std(rep_auc, ddof=1) if len(rep_auc) > 1 else 0):.3f}",
                "dAUC vs attenuation": round(a - roc_auc_score(S.y, ref_p), 3),
                "DeLong Z": "—" if np.isnan(z) else round(z, 3),
                "p": "—" if np.isnan(pv) else round(pv, 4)})
            if sname == "Filtered set (as reported)":
                _main = roc_auc_score(S.y, np.array(S.prob_store[mname]["y_prob"]))
                assert abs(a - _main) < 1e-9, f"{mname}: {a:.4f} != main pipeline {_main:.4f}"

    match_df = pd.DataFrame(match_rows)
    print("[MATCHED] same classifier, different feature sets (DeLong vs attenuation, same classifier)\n")
    print(match_df.to_string(index=False))
    match_df.to_csv(S.OUT / "table20_matched_classifier.csv", index=False)
    print("\nRead within a classifier: 'Attenuation + filtered set' vs 'Attenuation (4)' is the")
    print("increment of texture over attenuation; 'No CV filter' vs 'Filtered set' is the effect of")
    print("the dispersion filter. A non-significant DeLong is not evidence of equivalence.")


@step(skip_if="SKIP_MPUH_ANALYSES")
def operating_points():
    """Operating points across decision thresholds."""
    fpr_r, tpr_r, thr_r = roc_curve(S.obs_true, S.obs_prob)
    youden = thr_r[int(np.argmax(tpr_r - fpr_r))]

    grid = np.linspace(0.05, 0.95, 91)
    sweep = pd.DataFrame([{**{"threshold": round(t, 3)},
                           **{k: metrics_at(S.obs_true, S.obs_prob, t)[k]
                              for k in ["Sensitivity", "Specificity", "Balanced Accuracy",
                                        "F1-Score", "MCC", "Precision (PPV)", "NPV"]}}
                          for t in grid])
    f1_thr = float(sweep.loc[sweep["F1-Score"].idxmax(), "threshold"])
    mcc_thr = float(sweep.loc[sweep["MCC"].idxmax(), "threshold"])
    spec80 = sweep[sweep["Specificity"] >= 0.80]
    spec80_thr = float(spec80["threshold"].min()) if len(spec80) else np.nan

    points = {"0.50 (as reported)": cfg.THRESHOLD, "Youden J": float(youden),
              "max F1": f1_thr, "max MCC": mcc_thr}
    if np.isfinite(spec80_thr):
        points["specificity >= 0.80"] = spec80_thr

    op_rows = []
    for label, t in points.items():
        m = metrics_at(S.obs_true, S.obs_prob, t)
        op_rows.append({"Operating point": label, "threshold": round(t, 3),
                        **{k: round(m[k], 3) for k in
                           ["Sensitivity", "Specificity", "Balanced Accuracy", "F1-Score",
                            "MCC", "Precision (PPV)", "NPV"]},
                        "TP": m["TP"], "FN": m["FN"], "TN": m["TN"], "FP": m["FP"]})
    op_df = pd.DataFrame(op_rows)
    print(f"[OPERATING POINTS] {S.REF}, pooled out-of-fold\n")
    print(op_df.to_string(index=False))
    op_df.to_csv(S.OUT / "table15_operating_points.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 4))
    for col, c in zip(["Sensitivity", "Specificity", "Balanced Accuracy", "MCC"], cfg.PALETTE):
        ax.plot(sweep["threshold"], sweep[col], label=col, color=c, lw=1.8)
    ax.axvline(cfg.THRESHOLD, color="grey", ls="--", lw=1, label="reported 0.50")
    ax.axvline(youden, color="k", ls=":", lw=1, label=f"Youden {youden:.2f}")
    ax.set_xlabel("decision threshold"); ax.set_ylabel("value")
    ax.set_title(f"Threshold sensitivity — {S.REF}"); ax.legend(ncol=2, fontsize=8)
    _save(fig, "fig_threshold_sweep")
    sweep.to_csv(S.OUT / "table16_threshold_sweep.csv", index=False)


@step(skip_if="SKIP_MPUH_ANALYSES")
def decision_curves():
    """Decision-curve net benefit and thresholds chosen inside training folds."""
    prev = float(S.y.mean())
    DCA_T = [0.30, 0.50, 0.60, 0.70, round(prev, 3), 0.80, 0.90]

    dca_rows = [{"Strategy": "Treat all (all as ccRCC)",
                 **{f"t={t}": round(prev - (1 - prev) * t / (1 - t), 3) for t in DCA_T}}]
    for n in S.results:
        p = np.array(S.prob_store[n]["y_prob"])
        dca_rows.append({"Strategy": n, **{f"t={t}": round(net_benefit(S.y, p, t), 3) for t in DCA_T}})
    dca_df = pd.DataFrame(dca_rows)
    print(f"[DCA] net benefit; treat-all crosses zero at t = prevalence = {prev:.3f}\n")
    print(dca_df.to_string(index=False))
    dca_df.to_csv(S.OUT / "table21_dca_net_benefit.csv", index=False)

    thr_df = nested_threshold_eval(S.REF)
    print(f"\n[THRESHOLDS] {S.REF}, chosen inside each training partition\n")
    print(thr_df.to_string(index=False))
    thr_df.to_csv(S.OUT / "table22_nested_thresholds.csv", index=False)


@step(skip_if="SKIP_MPUH_ANALYSES")
def shap_and_learning_curve():
    """Out-of-fold SHAP and learning curve."""
    _auc_mean = {n: pd.DataFrame(S.results[n])["AUC-ROC"].mean() for n in S.results}
    SHAP_MODEL = S.REF if S.REF in cfg.TREE_MODELS else max(
        [n for n in cfg.TREE_MODELS if n in S.models], key=lambda n: _auc_mean[n], default=None)
    if SHAP_MODEL != S.REF:
        print(f"[SHAP] {S.REF} has no tree structure to explain; using the best "
              f"tree-based classifier instead: {SHAP_MODEL}")

    shap_oof = oof_shap(SHAP_MODEL) if SHAP_MODEL else None
    if shap_oof is not None:
        print(f"[SHAP] out-of-fold mean |SHAP|, {SHAP_MODEL}\n")
        print(shap_oof.head(20).to_string(index=False))
        shap_oof.to_csv(S.OUT / "table17_oof_shap.csv", index=False)
        top = shap_oof.head(15).iloc[::-1]
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.barh([t.split("__")[-1] for t in top.feature], top.mean_abs_shap,
                xerr=top.sd_across_folds, color=cfg.PALETTE[0])
        ax.set_xlabel("mean |SHAP| (held-out folds)")
        ax.set_title(f"Out-of-fold feature attribution — {SHAP_MODEL}")
        _save(fig, "fig_shap_out_of_fold")

    # learning curve: is 135 patients near the plateau?
    common_idx = np.array(sorted(set.intersection(*S.sel_sets))) if S.sel_sets else np.array([])
    if len(common_idx) >= 3:
        Xc = _impute_cols(S.X_all, np.arange(len(S.y)), common_idx.tolist())
        sizes, tr_sc, te_sc = learning_curve(
            clone(S.models[S.REF]), Xc, S.y,
            train_sizes=np.linspace(0.3, 1.0, 8), scoring="roc_auc",
            cv=StratifiedGroupKFold(cfg.N_FOLDS, shuffle=True, random_state=cfg.SEED),
            groups=S.GROUPS, n_jobs=-1)
        fig, ax = plt.subplots(figsize=(6.5, 4))
        ax.plot(sizes, tr_sc.mean(1), "o-", color=cfg.PALETTE[0], label="training")
        ax.fill_between(sizes, tr_sc.mean(1) - tr_sc.std(1), tr_sc.mean(1) + tr_sc.std(1),
                        alpha=.15, color=cfg.PALETTE[0])
        ax.plot(sizes, te_sc.mean(1), "s-", color=cfg.PALETTE[1], label="validation")
        ax.fill_between(sizes, te_sc.mean(1) - te_sc.std(1), te_sc.mean(1) + te_sc.std(1),
                        alpha=.15, color=cfg.PALETTE[1])
        ax.set_xlabel("training set size"); ax.set_ylabel("AUC-ROC")
        ax.set_title(f"Learning curve — {S.REF}"); ax.legend()
        _save(fig, "fig_learning_curve")
        lc_df = pd.DataFrame({"train_size": sizes,
                              "train_auc": tr_sc.mean(1), "val_auc": te_sc.mean(1)})
        lc_df.to_csv(S.OUT / "table18_learning_curve.csv", index=False)
        print("\n[LEARNING CURVE]\n", lc_df.round(3).to_string(index=False))
        print("\nNote: the common feature set was chosen using all patients, so this")
        print("curve is descriptive of sample-size adequacy, not an unbiased estimate.")


@step(skip_if="SKIP_MPUH_ANALYSES")
def imbalance_arms():
    """Imbalance correction: four arms."""
    _abl_folds = list(range(cfg.N_FOLDS))     # one complete pass per repeat
    _abl_rows, S._abl_probs = [], {}
    for arm, kw in cfg.ARMS.items():
        arm_models = get_models(S.n_cc, S.n_ncc, **kw)
        for name, pipe in arm_models.items():
            aucs, probs = [], None
            for rep in range(cfg.ABLATION_REPEATS):
                ids = [rep * cfg.N_FOLDS + k for k in range(cfg.N_FOLDS)]
                p = oof_predict(pipe, fold_ids=ids)
                aucs.append(roc_auc_score(S.y, p))
                probs = p if probs is None else probs + p
            probs /= cfg.ABLATION_REPEATS
            S._abl_probs[(arm, name)] = probs
            cs = calibration_stats(S.y, probs)
            _abl_rows.append({"Arm": arm, "Model": name,
                              "AUC-ROC": round(float(np.mean(aucs)), 3),
                              "Brier": round(cs["Brier"], 3),
                              "Calib slope": round(cs["Calib slope"], 3),
                              "Calib intercept": round(cs["Calib intercept"], 3),
                              "ECE": round(cs["ECE"], 3),
                              "Verdict": calibration_verdict(cs)})
        print(f"  [{arm}] mean AUC across models: "
              f"{np.mean([r['AUC-ROC'] for r in _abl_rows if r['Arm'] == arm]):.3f}")

    abl_long = pd.DataFrame(_abl_rows)
    S.abl_auc  = abl_long.pivot(index="Model", columns="Arm", values="AUC-ROC")
    abl_icpt = abl_long.pivot(index="Model", columns="Arm", values="Calib intercept")

    print("\nAUC-ROC by arm — discrimination barely moves\n")
    print(S.abl_auc.to_string())
    print("\nCALIBRATION-IN-THE-LARGE by arm — this is where the difference lives\n")
    print(abl_icpt.to_string())
    print("\n  Intercept 0 = the model predicts ccRCC at the rate it actually occurs.")
    print("  A large positive intercept means systematic under-prediction, which is")
    print("  what training at 50/50 and testing at 76/24 produces.")

    abl_long.to_csv(S.OUT / "table19_imbalance_ablation.csv", index=False)
    S.abl_auc.to_csv(S.OUT / "table19a_imbalance_auc.csv")
    abl_icpt.to_csv(S.OUT / "table19b_imbalance_calibration.csv")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, tbl, lbl, ideal in [(axes[0], S.abl_auc, "AUC-ROC", None),
                                (axes[1], abl_icpt, "Calibration intercept", 0.0)]:
        yy = np.arange(len(tbl))
        for j, arm in enumerate(tbl.columns):
            ax.scatter(tbl[arm], yy, s=52, color=cfg.PALETTE[j % len(cfg.PALETTE)],
                       label=arm, zorder=3)
        if ideal is not None:
            ax.axvline(ideal, color="k", ls="--", lw=1.2, zorder=1)
        ax.set_yticks(yy); ax.set_yticklabels(tbl.index, fontsize=9)
        ax.set_xlabel(lbl); ax.xaxis.grid(True, alpha=.35)
    axes[1].legend(fontsize=8, loc="best")
    fig.suptitle("Imbalance handling: discrimination is unchanged, calibration is not",
                 fontsize=13)
    plt.tight_layout()
    _save(fig, "fig_imbalance_ablation")


@step(skip_if="SKIP_MPUH_ANALYSES")
def imbalance_audit():
    """What each imbalance arm did to the training data."""
    _tr0, _ = S.FOLDS[0]
    _Xtr0 = apply_selection(S.X_all[_tr0], S.FOLD_COLS[0], S.FOLD_IMP[0], S.FOLD_NONNAN[0])
    audit_rows = []
    for arm, kw in cfg.ARMS.items():
        for name, pipe in get_models(S.n_cc, S.n_ncc, **kw).items():
            ys = S.y[_tr0]
            Xs = pipe.named_steps["scaler"].fit_transform(_Xtr0)
            if "smote" in pipe.named_steps:
                Xs, ys = clone(pipe.named_steps["smote"]).fit_resample(Xs, ys)
            prm = pipe.named_steps["clf"].get_params()
            cw = next((prm[k] for k in prm if k.endswith("class_weight")), "n/a")
            if cw == "balanced":
                w0, w1 = compute_class_weight("balanced", classes=np.array([0, 1]), y=ys)
                wtxt = f"non-ccRCC {w0:.2f}, ccRCC {w1:.2f}" + (" (no-op)" if np.allclose([w0, w1], 1) else "")
            elif "scale_pos_weight" in prm:
                wtxt = (f"scale_pos_weight {prm['scale_pos_weight']:.2f} (from pre-SMOTE counts)"
                        if kw["use_class_weight"] else "none")
            else:
                wtxt = "none" if cw is None else "estimator has no class weighting"
            audit_rows.append({"Arm": arm, "Model": name, "train ccRCC": int((ys == 1).sum()),
                               "train non-ccRCC": int((ys == 0).sum()),
                               "effective class weights": wtxt})
    audit_df = pd.DataFrame(audit_rows)
    print("[IMBALANCE AUDIT] first training partition\n")
    print(audit_df.to_string(index=False))
    audit_df.to_csv(S.OUT / "table23_imbalance_effective_weights.csv", index=False)

    # arms that produced numerically identical predictions are one intervention, not two
    dup_rows = []
    for name in S.abl_auc.index:
        arms = [a for a in cfg.ARMS if (a, name) in S._abl_probs]
        same = [f"{a} = {b}" for i, a in enumerate(arms) for b in arms[i + 1:]
                if np.allclose(S._abl_probs[(a, name)], S._abl_probs[(b, name)], atol=1e-10)]
        distinct = len(arms) - len({b for i, a in enumerate(arms) for b in arms[i + 1:]
                                    if np.allclose(S._abl_probs[(a, name)], S._abl_probs[(b, name)],
                                                   atol=1e-10)})
        dup_rows.append({"Model": name, "distinct arms": distinct,
                         "identical arms": "; ".join(same) or "none"})
    dup_df = pd.DataFrame(dup_rows)
    print("\n[ABLATION] arms with identical out-of-fold predictions\n")
    print(dup_df.to_string(index=False))
    dup_df.to_csv(S.OUT / "table24_ablation_identical_arms.csv", index=False)
    print("\nSVM can differ slightly between 'SMOTE + class_weight' and 'SMOTE only': its")
    print("internal 3-fold Platt calibration recomputes 'balanced' on slightly unequal splits.")
    print("Random Forest can differ too: recent scikit-learn routes ANY sample_weight, even all")
    print("ones, through a different bootstrap path, so a no-op weight still changes the trees.")
    print("XGBoost in 'SMOTE + class_weight' is genuinely double-corrected: scale_pos_weight is")
    print("set from pre-SMOTE counts and then applied to data SMOTE has already balanced.")


@step(skip_if="SKIP_MPUH_ANALYSES")
def cohort_description():
    """Cohort description."""
    lab = np.where(S.y == 1, "ccRCC", "non-ccRCC")

    desc = {"Tumour volume, mL": None if _feat("shape", "VoxelVolume") is None
                                 else _feat("shape", "VoxelVolume") / 1000.0,
            "Maximum 3D diameter, mm": _feat("shape", "Maximum3DDiameter"),
            "Mean attenuation, HU": _feat("firstorder", "Mean")}
    coh = [{"Variable": "n", "ccRCC": int((S.y == 1).sum()), "non-ccRCC": int((S.y == 0).sum()), "p": ""}]
    for k, v in desc.items():
        if v is None:
            continue
        coh.append({"Variable": k + ", median (IQR)", "ccRCC": _med_iqr(v[S.y == 1]),
                    "non-ccRCC": _med_iqr(v[S.y == 0]),
                    "p": f"{mannwhitneyu(v[S.y == 1], v[S.y == 0]).pvalue:.3g}"})

    meta = None
    if cfg.META_CSV:
        meta = pd.read_csv(cfg.META_CSV).set_index("file").reindex(S.patient_ids)
        miss = int(meta.isna().all(axis=1).sum())
        if miss:
            print(f"[META] {miss} records have no metadata row — check the 'file' column")
        if "age" in meta:
            a = pd.to_numeric(meta["age"], errors="coerce").values
            coh.append({"Variable": "Age, median (IQR)", "ccRCC": _med_iqr(a[S.y == 1]),
                        "non-ccRCC": _med_iqr(a[S.y == 0]), "p": ""})
        if "sex" in meta:
            for s in sorted(meta["sex"].dropna().astype(str).unique()):
                m = meta["sex"].astype(str).values == s
                coh.append({"Variable": f"Sex {s}, n", "ccRCC": int((m & (S.y == 1)).sum()),
                            "non-ccRCC": int((m & (S.y == 0)).sum()), "p": ""})
        if "subtype" in meta:
            print("[META] histological subtype\n", meta["subtype"].value_counts(dropna=False).to_string())

    cohort_df = pd.DataFrame(coh)
    print("\n[COHORT TABLE]\n", cohort_df.to_string(index=False))
    cohort_df.to_csv(S.OUT / "table25_cohort.csv", index=False)

    if meta is None or "phase" not in meta:
        print("\n[PHASE] No phase column. Ask MPUH for the phase used per case (CM / NG) and set")
        print("        META_CSV. The phase cannot be recovered from the PyRadiomics export.")
    else:
        ph = meta["phase"].astype(str).str.upper().str.strip().values
        tab = pd.crosstab(pd.Series(ph, name="phase"), pd.Series(lab, name="class"))
        print("\n[PHASE] phase used x class\n", tab.to_string())
        tab.to_csv(S.OUT / "table26_phase_by_class.csv")
        if "subtype" in meta:
            print("\n[PHASE] phase x subtype\n",
                  pd.crosstab(pd.Series(ph, name="phase"), meta["subtype"].values).to_string())
        if tab.shape == (2, 2):
            odds, p = stats.fisher_exact(tab.values)
            print(f"\n  Fisher exact: OR = {odds:.2f}, p = {p:.4g}")
            top = tab["ccRCC"].idxmax()
            print(f"  phase alone as a ccRCC predictor ('{top}' -> ccRCC): "
                  f"AUC = {roc_auc_score(S.y, (ph == top).astype(int)):.3f}")
        att = desc["Mean attenuation, HU"]
        if att is not None:
            print("\n  mean attenuation (HU) by phase and class:")
            print(pd.DataFrame({"phase": ph, "class": lab, "HU": att})
                  .groupby(["phase", "class"])["HU"].median().unstack().round(1).to_string())
        for pv in tab.index:
            idx = np.where(ph == pv)[0]
            n_min = int(min((S.y[idx] == 1).sum(), (S.y[idx] == 0).sum()))
            if n_min < 2 * cfg.N_FOLDS:
                print(f"\n  [{pv}] only {n_min} cases in the smaller class — too few for {cfg.N_FOLDS}-fold CV")
                continue
            sub = subgroup_compare(idx)
            print(f"\n[PHASE {pv}] n = {len(idx)} ({int((S.y[idx]==1).sum())} ccRCC / "
                  f"{int((S.y[idx]==0).sum())} non-ccRCC)\n", sub.to_string(index=False))
            sub.to_csv(S.OUT / f"table27_within_phase_{pv}.csv", index=False)
