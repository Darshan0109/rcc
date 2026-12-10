"""Validation on KiTS23: frozen MPUH models, cross-validation inside KiTS23, phase."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from rcc import config as cfg
from rcc.state import S
from rcc.cv import _impute_cols, _prob, nested_lr
from rcc.features import h1_sets, impute_ext, select_within
from rcc.models import fit_tuned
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
def validate_on_kits23():
    """Validation on KiTS23: H1, H3 and H4 with frozen MPUH models."""
    if not cfg.KITS_CSV or not Path(cfg.KITS_CSV).exists():
        print(f"[EXTERNAL] KITS_CSV not found ({cfg.KITS_CSV}); external validation skipped.")
        S.KITS = None
    else:
        S.KITS = pd.read_csv(cfg.KITS_CSV)
        ren = {c: "original__{}__{}".format(*c.split("_", 2)[1:]) for c in S.KITS if c.startswith("original_")}
        S.KITS = S.KITS.rename(columns=ren)
        miss = [f for f in S.feature_names_all if f not in S.KITS]
        assert not miss, f"KiTS table lacks {len(miss)} MPUH features, e.g. {miss[:3]}"
        S.Xk = S.KITS[S.feature_names_all].values.astype(float)
        S.yk = S.KITS["label"].values.astype(int)
        S.phase_k = S.KITS["phase_est"].astype(str).values if "phase_est" in S.KITS else np.array(["unknown"] * len(S.yk))
        pi_ext, S.pi_int = float(S.yk.mean()), float(S.y.mean())

        # cohort description
        vol = S.KITS["original__shape__VoxelVolume"] / 1000.0
        # KiTS NIfTI files store the slice axis first, so the larger spacing is the slice thickness
        S.KITS["slice_mm"] = S.KITS[["spacing_x", "spacing_z"]].max(axis=1) if "spacing_x" in S.KITS else S.KITS.get("spacing_z")
        S.KITS["pixel_mm"] = S.KITS[["spacing_x", "spacing_z"]].min(axis=1) if "spacing_x" in S.KITS else np.nan
        desc = pd.DataFrame({
            "": ["n", "ccRCC", "non-ccRCC", "age, median (IQR)", "male", "corticomedullary (est.)",
                 "nephrographic (est.)", "tumour volume mL, median (IQR)", "tumour mean HU, median (IQR)",
                 "slice thickness mm, median (range)", "pixel size mm, median (range)"],
            "KiTS23": [len(S.yk), int(S.yk.sum()), int((S.yk == 0).sum()),
                       f"{S.KITS.age.median():.0f} ({S.KITS.age.quantile(.25):.0f}, {S.KITS.age.quantile(.75):.0f})" if "age" in S.KITS else "",
                       int((S.KITS.sex.astype(str).str.lower() == "male").sum()) if "sex" in S.KITS else "",
                       int((S.phase_k == "CM").sum()), int((S.phase_k == "NG").sum()),
                       f"{vol.median():.1f} ({vol.quantile(.25):.1f}, {vol.quantile(.75):.1f})",
                       f"{S.KITS['original__firstorder__Mean'].median():.1f} ({S.KITS['original__firstorder__Mean'].quantile(.25):.1f}, "
                       f"{S.KITS['original__firstorder__Mean'].quantile(.75):.1f})",
                       f"{S.KITS.slice_mm.median():.2f} ({S.KITS.slice_mm.min():.2f} to {S.KITS.slice_mm.max():.2f})",
                       f"{S.KITS.pixel_mm.median():.2f} ({S.KITS.pixel_mm.min():.2f} to {S.KITS.pixel_mm.max():.2f})"]})
        print("[EXTERNAL] KiTS23 cohort\n", desc.to_string(index=False))
        desc.to_csv(S.OUT / "table33_kits_cohort.csv", index=False)

        # freeze models trained on all MPUH patients
        S.ALL_TR = np.arange(len(S.y))
        S.SETS_ALL = h1_sets(S.X_all)
        S.EXT_P, EXT_PARAMS = {}, {}
        for kind in ["LR", "RF"]:
            for s, cols in S.SETS_ALL.items():
                m, best = fit_tuned(kind, _impute_cols(S.X_all, S.ALL_TR, list(cols)), S.y, S.GROUPS)
                S.EXT_P[(kind, s, "none")] = _prob(m, impute_ext(list(cols)))
                EXT_PARAMS[(kind, s)] = best
        for arm in ["SMOTE only", "class weights only"]:       # H2 at a new prevalence
            m, _ = fit_tuned("LR", _impute_cols(S.X_all, S.ALL_TR, list(S.ATT_IDX)), S.y, S.GROUPS, arm=cfg.ARMS[arm])
            S.EXT_P[("LR", "Attenuation", arm)] = _prob(m, impute_ext(list(S.ATT_IDX)))

        # H1 external: discrimination and increment
        rows = []
        for kind in ["LR", "RF"]:
            ref = S.EXT_P[(kind, "Attenuation", "none")]
            for s in cfg.SET_ORDER:
                p = S.EXT_P[(kind, s, "none")]; lo, hi = boot_auc(S.yk, p)
                row = {"Classifier": kind, "Feature set": s,
                       "external AUC (95% CI)": f"{roc_auc_score(S.yk, p):.3f} ({lo:.3f}, {hi:.3f})"}
                if s != "Attenuation":
                    dlo, dhi, se = boot_delta(S.yk, p, ref)
                    row |= {"ΔAUC vs attenuation (95% CI)": f"{roc_auc_score(S.yk, p) - roc_auc_score(S.yk, ref):+.3f} "
                                                             f"({dlo:+.3f}, {dhi:+.3f})",
                            "DeLong p": round(delong_test(S.yk, p, ref)[1], 4), "MDE (80% power)": round(2.80 * se, 3)}
                rows.append(row)
        h1_ext = pd.DataFrame(rows)
        print("\n[H1 external] frozen MPUH models on KiTS23\n", h1_ext.to_string(index=False))
        h1_ext.to_csv(S.OUT / "table34_h1_external.csv", index=False)
        lrt_ext = []
        for kind in ["LR", "RF"]:
            for s in ["Texture only", "Radiomic set"]:
                stat, pv, coef = lrt_added(S.yk, _logit(S.EXT_P[(kind, "Attenuation", "none")]),
                                           _logit(S.EXT_P[(kind, s, "none")]))
                lrt_ext.append({"Score from": f"{kind}, {s}", "LR chi2 (1 df)": round(stat, 3),
                                "p": round(pv, 4), "standardised coefficient": round(coef, 3)})
        lrt_ext = pd.DataFrame(lrt_ext)
        print("\n[H1 external] attenuation score + texture score, likelihood-ratio test\n", lrt_ext.to_string(index=False))
        lrt_ext.to_csv(S.OUT / "table35_h1_lrt_external.csv", index=False)
        # saved so every number can be traced and recomputed without refitting
        pd.DataFrame([{"classifier": k[0], "set": k[1], **v} for k, v in EXT_PARAMS.items()]).to_csv(
            S.OUT / "frozen_mpuh_models_settings.csv", index=False)
        pd.DataFrame({f"{k[0]} | {k[1]} | {k[2]}": v for k, v in S.EXT_P.items()}, index=S.KITS["case_id"]).to_csv(
            S.OUT / "frozen_mpuh_models_kits_predictions.csv")
        print("[EXTERNAL] chosen settings:", {f"{k[0]}, {k[1]}": v for k, v in EXT_PARAMS.items()})

        # H3: calibration at a different prevalence
        shift = float(_logit(pi_ext) - _logit(S.pi_int))
        rows = []
        for key, p in S.EXT_P.items():
            kind, s, arm = key
            if arm == "none" and s not in ["Attenuation", "Radiomic set"]:
                continue
            cs = calibration_stats(S.yk, p); s_lo, s_hi, i_lo, i_hi = calib_ci(S.yk, p)
            pred = shift if arm == "none" else float(_logit(pi_ext))
            rows.append({"Classifier": kind, "Feature set": s, "Imbalance correction": arm,
                         "slope (95% CI)": f"{cs['Calib slope']:.2f} ({s_lo:.2f}, {s_hi:.2f})",
                         "intercept (95% CI)": f"{cs['Calib intercept']:.2f} ({i_lo:.2f}, {i_hi:.2f})",
                         "predicted intercept": round(pred, 2)})
        h3 = pd.DataFrame(rows)
        print(f"\n[H3] prevalence MPUH {S.pi_int:.3f}, KiTS {pi_ext:.3f}: predicted shift for the uncorrected "
              f"model {shift:+.2f}; for a model trained at 50/50 {float(_logit(pi_ext)):+.2f}\n")
        print(h3.to_string(index=False))
        h3.to_csv(S.OUT / "table36_h3_external_calibration.csv", index=False)

        # H4: phase
        if (S.phase_k != "unknown").any():
            known = S.phase_k != "unknown"
            tab = pd.crosstab(pd.Series(S.phase_k[known], name="phase"),
                              pd.Series(np.where(S.yk[known] == 1, "ccRCC", "non-ccRCC"), name="class"))
            print("\n[H4] estimated phase by class (KiTS)\n", tab.to_string())
            if tab.shape == (2, 2):
                print(f"  Fisher p = {fisher_exact(tab.values)[1]:.4f}")
            tab.to_csv(S.OUT / "table37_kits_phase_by_class.csv")
            rows = []
            for ph in ["CM", "NG"]:
                idx = np.where(S.phase_k == ph)[0]
                if len(idx) < 20 or len(set(S.yk[idx])) < 2:
                    continue
                for kind in ["LR", "RF"]:
                    for s in ["Attenuation", "Attenuation + texture", "Radiomic set"]:
                        p = S.EXT_P[(kind, s, "none")][idx]; lo, hi = boot_auc(S.yk[idx], p)
                        rows.append({"phase": ph, "n": len(idx), "non-ccRCC": int((S.yk[idx] == 0).sum()),
                                     "Classifier": kind, "Feature set": s,
                                     "AUC (95% CI)": f"{roc_auc_score(S.yk[idx], p):.3f} ({lo:.3f}, {hi:.3f})"})
            h4_frozen = pd.DataFrame(rows)
            print("\n[H4] frozen MPUH models within each KiTS phase\n", h4_frozen.to_string(index=False))
            h4_frozen.to_csv(S.OUT / "table38_h4_within_phase_frozen.csv", index=False)
            print("\n  tumour mean HU by phase and class (KiTS):")
            print(pd.DataFrame({"phase": S.phase_k, "class": S.yk, "HU": S.KITS["original__firstorder__Mean"]})
                  .groupby(["phase", "class"]).HU.median().unstack().round(1).to_string())


@step(skip_if="SKIP_MPUH_ANALYSES")
def kits23_cross_validation():
    """H1 and H4 inside KiTS23 by cross-validation."""
    if S.KITS is not None and (S.phase_k != "unknown").any():
        keep = S.phase_k != "unknown"
        Xk2, yk2, ph2 = S.Xk[keep], S.yk[keep], S.phase_k[keep]
        phase_col = (ph2 == "CM").astype(float).reshape(-1, 1)

        def kits_cv(idx, with_phase):
            """Repeated stratified 5-fold CV of tuned LR inside KiTS (rows idx)."""
            out = {s: np.zeros((cfg.KITS_CV_REPEATS, len(idx))) for s in ["Attenuation", "Attenuation + texture"]}
            g = np.arange(len(idx))
            for r in range(cfg.KITS_CV_REPEATS):
                for tr, te in StratifiedKFold(5, shuffle=True, random_state=cfg.SEED + r).split(idx, yk2[idx]):
                    Xtr_all = Xk2[idx][tr]
                    tex = select_within(Xtr_all, S.TEXTURE_IDX)
                    for s, cols in {"Attenuation": S.ATT_IDX, "Attenuation + texture": np.r_[S.ATT_IDX, tex]}.items():
                        Xs = Xk2[idx][:, cols]
                        if with_phase:
                            Xs = np.c_[Xs, phase_col[idx]]
                        med = np.nanmedian(Xs[tr], 0); Xs = np.where(np.isnan(Xs), med, Xs)
                        m, _ = fit_tuned("LR", Xs[tr], yk2[idx][tr], g[tr])
                        out[s][r, te] = _prob(m, Xs[te])
            return {s: v.mean(0) for s, v in out.items()}

        rows = []
        analyses = [("all KiTS, phase as covariate", np.arange(len(yk2)), True),
                    ("all KiTS, no phase", np.arange(len(yk2)), False)]
        analyses += [(f"{ph} only", np.where(ph2 == ph)[0], False) for ph in ["CM", "NG"]]
        for label, idx, wp in analyses:
            if len(idx) < 40 or min((yk2[idx] == 0).sum(), (yk2[idx] == 1).sum()) < 10:
                print(f"  [{label}] too few cases for 5-fold CV, skipped"); continue
            P = kits_cv(idx, wp); yy = yk2[idx]
            a_lo, a_hi = boot_auc(yy, P["Attenuation"])
            d_lo, d_hi, _ = boot_delta(yy, P["Attenuation + texture"], P["Attenuation"])
            rows.append({"analysis": label, "n": len(idx), "non-ccRCC": int((yy == 0).sum()),
                         "attenuation AUC (95% CI)": f"{roc_auc_score(yy, P['Attenuation']):.3f} ({a_lo:.3f}, {a_hi:.3f})",
                         "attenuation + texture AUC": round(roc_auc_score(yy, P["Attenuation + texture"]), 3),
                         "ΔAUC (95% CI)": f"{roc_auc_score(yy, P['Attenuation + texture']) - roc_auc_score(yy, P['Attenuation']):+.3f} "
                                          f"({d_lo:+.3f}, {d_hi:+.3f})"})
        kcv = pd.DataFrame(rows)
        print("\n[H1/H4 inside KiTS] tuned logistic regression, repeated 5-fold CV\n", kcv.to_string(index=False))
        kcv.to_csv(S.OUT / "table39_kits_cv_phase.csv", index=False)


@step(skip_if="SKIP_PENALTY_SENSITIVITY")
def penalty_rule_sensitivity():
    """H2 with the tuned attenuation model, and penalty-rule sensitivity."""
    # H2 internal
    S.pi_int = float(S.y.mean()); h2_pred = float(_logit(S.pi_int))
    att_only = lambda Xtr: {"Attenuation": S.ATT_IDX}
    H2_P = {arm: nested_lr(att_only, cfg.ARMS[arm], "one_se")[0]["Attenuation"]
            for arm in ["neither", "SMOTE only", "class weights only"]}
    rng = np.random.default_rng(cfg.SEED); pos, neg = np.where(S.y == 1)[0], np.where(S.y == 0)[0]
    B = [np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))] for _ in range(cfg.CAL_BOOT)]
    icpt = lambda p, i: calibration_stats(S.y[i], p[i])["Calib intercept"]
    base = H2_P["neither"]; rows = []
    for arm, p in H2_P.items():
        cs = calibration_stats(S.y, p); s_lo, s_hi, i_lo, i_hi = calib_ci(S.y, p)
        row = {"Arm": arm, "AUC": round(roc_auc_score(S.y, p), 3),
               "slope (95% CI)": f"{cs['Calib slope']:.2f} ({s_lo:.2f}, {s_hi:.2f})",
               "intercept (95% CI)": f"{cs['Calib intercept']:.2f} ({i_lo:.2f}, {i_hi:.2f})"}
        if arm != "neither":
            d = [icpt(p, i) - icpt(base, i) for i in B]
            row |= {"shift vs uncorrected (95% CI)": f"{cs['Calib intercept'] - calibration_stats(S.y, base)['Calib intercept']:.2f} "
                                                     f"({np.nanpercentile(d, 2.5):.2f}, {np.nanpercentile(d, 97.5):.2f})",
                    "predicted shift": round(h2_pred, 2)}
        rows.append(row)
    h2b = pd.DataFrame(rows)
    print(f"[H2 internal] tuned 4-feature attenuation LR; predicted shift logit({S.pi_int:.3f}) = {h2_pred:.2f}\n")
    print(h2b.to_string(index=False))
    h2b.to_csv(S.OUT / "table40_h2_internal_tuned.csv", index=False)

    # penalty-rule sensitivity (internal)
    lo_C, hi_C = cfg.LR_C.min(), cfg.LR_C.max(); rows = []
    for rule in ["one_se", "min_logloss"]:
        P, Cs = nested_lr(h1_sets, S.PRIMARY_ARM, rule)
        ref = P["Attenuation"]
        for s in cfg.SET_ORDER:
            p = P[s]; c = np.array(Cs[s]); lo, hi = boot_auc(S.y, p)
            row = {"C rule": rule, "Feature set": s,
                   "AUC (95% CI)": f"{roc_auc_score(S.y, p):.3f} ({lo:.3f}, {hi:.3f})",
                   "median C": float(np.median(c)),
                   "% folds at grid edge": round(100 * np.mean((c == lo_C) | (c == hi_C)), 0)}
            if s != "Attenuation":
                dlo, dhi, _ = boot_delta(S.y, p, ref)
                row |= {"ΔAUC vs attenuation (95% CI)": f"{roc_auc_score(S.y, p) - roc_auc_score(S.y, ref):+.3f} "
                                                         f"({dlo:+.3f}, {dhi:+.3f})",
                        "DeLong p": round(delong_test(S.y, p, ref)[1], 4)}
            rows.append(row)
    c_sens = pd.DataFrame(rows)
    print("\n[C rule, internal] logistic regression, one-SE vs lowest inner log-loss\n")
    print(c_sens.to_string(index=False))
    c_sens.to_csv(S.OUT / "table41_lr_penalty_rule_internal.csv", index=False)

    # penalty-rule sensitivity (KiTS, frozen models)
    if S.KITS is not None:
        rows = []
        for rule in ["one_se", "min_logloss"]:
            Pk = {}
            for s, cols in S.SETS_ALL.items():
                m, best = fit_tuned("LR", _impute_cols(S.X_all, S.ALL_TR, list(cols)), S.y, S.GROUPS, rule=rule)
                Pk[s] = (_prob(m, impute_ext(list(cols))), best["clf__C"])
            ref = Pk["Attenuation"][0]
            for s in cfg.SET_ORDER:
                p, c = Pk[s]; lo, hi = boot_auc(S.yk, p); cs = calibration_stats(S.yk, p)
                row = {"C rule": rule, "Feature set": s, "C": c,
                       "external AUC (95% CI)": f"{roc_auc_score(S.yk, p):.3f} ({lo:.3f}, {hi:.3f})",
                       "slope": round(cs["Calib slope"], 2), "intercept": round(cs["Calib intercept"], 2)}
                if s != "Attenuation":
                    dlo, dhi, _ = boot_delta(S.yk, p, ref)
                    row["ΔAUC vs attenuation (95% CI)"] = (f"{roc_auc_score(S.yk, p) - roc_auc_score(S.yk, ref):+.3f} "
                                                           f"({dlo:+.3f}, {dhi:+.3f})")
                rows.append(row)
        c_ext = pd.DataFrame(rows)
        print("\n[C rule, KiTS] frozen logistic regression\n", c_ext.to_string(index=False))
        c_ext.to_csv(S.OUT / "table42_lr_penalty_rule_external.csv", index=False)


@step(skip_if="SKIP_PROVENANCE")
def phase_from_provenance():
    """KiTS23 phase from case provenance."""
    if S.KITS is None:
        print("[provenance] KiTS table not loaded; skipped")
    else:
        cid = S.KITS["case_id"].astype(str).str.extract(r"(\d+)")[0].astype(int).values
        block = np.where(cid < 300, "KiTS19 block (CM by design)", "newer KiTS23 cases (mixed)")
        old = cid < 300

        # 1. does the estimator agree with provenance?
        tab = pd.crosstab(pd.Series(block, name="provenance"), pd.Series(S.phase_k, name="estimated phase"), margins=True)
        print("[provenance] estimated phase against provenance\n", tab.to_string())
        known_old = old & (S.phase_k != "unknown")
        agree = float((S.phase_k[known_old] == "CM").mean())
        print(f"\n  KiTS19-block scans (all corticomedullary) labelled CM by the estimator: "
              f"{(S.phase_k[known_old] == 'CM').sum()}/{known_old.sum()} ({100 * agree:.0f}%)")
        tab.to_csv(S.OUT / "table43_phase_estimator_vs_provenance.csv")
        cls = pd.crosstab(pd.Series(block, name="provenance"),
                          pd.Series(np.where(S.yk == 1, "ccRCC", "non-ccRCC"), name="class"))
        print("\n  subtype by provenance block\n", cls.to_string(), f"\n  Fisher p = {fisher_exact(cls.values)[1]:.3f}")
        cls.to_csv(S.OUT / "table44_class_by_provenance.csv")
        print("\n  tumour mean HU by block and class:")
        print(pd.DataFrame({"block": block, "class": S.yk, "HU": S.KITS["original__firstorder__Mean"]})
              .groupby(["block", "class"]).HU.median().unstack().round(1).to_string())

        # 2. H4 and H1 with frozen MPUH models, by provenance block
        rows = []
        for name, idx in [("KiTS19 block (CM by design)", np.where(old)[0]),
                          ("newer KiTS23 cases (mixed)", np.where(~old)[0]),
                          ("newer cases, estimated NG", np.where(~old & (S.phase_k == "NG"))[0]),
                          ("all KiTS23", np.arange(len(S.yk)))]:
            yy = S.yk[idx]
            if len(idx) < 20 or min((yy == 0).sum(), (yy == 1).sum()) < 5:
                print(f"  [{name}] too few cases, skipped"); continue
            for kind in ["LR", "RF"]:
                ref = S.EXT_P[(kind, "Attenuation", "none")][idx]; lo, hi = boot_auc(yy, ref)
                row = {"subset": name, "n": len(idx), "non-ccRCC": int((yy == 0).sum()), "Classifier": kind,
                       "attenuation AUC (95% CI)": f"{roc_auc_score(yy, ref):.3f} ({lo:.3f}, {hi:.3f})"}
                for s in ["Attenuation + texture", "Radiomic set"]:
                    p = S.EXT_P[(kind, s, "none")][idx]; dlo, dhi, _ = boot_delta(yy, p, ref)
                    row[f"Δ {s} (95% CI)"] = f"{roc_auc_score(yy, p) - roc_auc_score(yy, ref):+.3f} ({dlo:+.3f}, {dhi:+.3f})"
                stat, pv, _ = lrt_added(yy, _logit(ref), _logit(S.EXT_P[(kind, "Texture only", "none")][idx]))
                row["LRT p, texture score"] = round(pv, 4)
                cs = calibration_stats(yy, ref)
                row |= {"slope": round(cs["Calib slope"], 2), "intercept": round(cs["Calib intercept"], 2)}
                rows.append(row)
        h4p = pd.DataFrame(rows)
        print("\n[provenance] frozen MPUH models by provenance block\n", h4p.to_string(index=False))
        h4p.to_csv(S.OUT / "table45_h1_h4_by_provenance_frozen.csv", index=False)

        # 3. tuned LR refitted inside KiTS23, block as covariate and within the KiTS19 block
        REPS = 3
        def kits_cv(idx, cov=None):
            out = {s: np.zeros((REPS, len(idx))) for s in ["Attenuation", "Attenuation + texture"]}
            yy, g = S.yk[idx], np.arange(len(idx))
            for r in range(REPS):
                for tr, te in StratifiedKFold(5, shuffle=True, random_state=cfg.SEED + r).split(idx, yy):
                    tex = select_within(S.Xk[idx][tr], S.TEXTURE_IDX)
                    for s, cols in {"Attenuation": S.ATT_IDX, "Attenuation + texture": np.r_[S.ATT_IDX, tex]}.items():
                        Xs = S.Xk[idx][:, cols]
                        if cov is not None:
                            Xs = np.c_[Xs, cov[idx]]
                        Xs = np.where(np.isnan(Xs), np.nanmedian(Xs[tr], 0), Xs)
                        m, _ = fit_tuned("LR", Xs[tr], yy[tr], g[tr])
                        out[s][r, te] = _prob(m, Xs[te])
            return {s: v.mean(0) for s, v in out.items()}, yy
        rows = []
        for name, idx, cov in [("all KiTS23, no phase", np.arange(len(S.yk)), None),
                               ("all KiTS23, block as covariate", np.arange(len(S.yk)), old.astype(float)),
                               ("KiTS19 block only (CM by design)", np.where(old)[0], None),
                               ("newer cases only", np.where(~old)[0], None)]:
            if min((S.yk[idx] == 0).sum(), (S.yk[idx] == 1).sum()) < 10:
                print(f"  [{name}] too few cases for 5-fold CV, skipped"); continue
            P, yy = kits_cv(idx, cov)
            a_lo, a_hi = boot_auc(yy, P["Attenuation"]); d_lo, d_hi, _ = boot_delta(yy, P["Attenuation + texture"], P["Attenuation"])
            rows.append({"analysis": name, "n": len(idx), "non-ccRCC": int((yy == 0).sum()),
                         "attenuation AUC (95% CI)": f"{roc_auc_score(yy, P['Attenuation']):.3f} ({a_lo:.3f}, {a_hi:.3f})",
                         "attenuation + texture AUC": round(roc_auc_score(yy, P["Attenuation + texture"]), 3),
                         "ΔAUC (95% CI)": f"{roc_auc_score(yy, P['Attenuation + texture']) - roc_auc_score(yy, P['Attenuation']):+.3f} "
                                          f"({d_lo:+.3f}, {d_hi:+.3f})"})
        kcv2 = pd.DataFrame(rows)
        print("\n[provenance] tuned LR refitted inside KiTS23\n", kcv2.to_string(index=False))
        kcv2.to_csv(S.OUT / "table46_kits_cv_by_provenance.csv", index=False)


@step(skip_if="SKIP_PREDICTION_EXPORT")
def export_kits23_predictions():
    """Per-patient KiTS23 predictions of the frozen MPUH models."""
    if S.KITS is None:
        print("[predictions] KiTS table not loaded; skipped")
    else:
        pred = pd.DataFrame({
            "case_id": S.KITS["case_id"].astype(str).values,
            "subtype": S.KITS["subtype"].values if "subtype" in S.KITS else np.where(S.yk == 1, "clear_cell_rcc", "non_ccrcc"),
            "ccRCC": S.yk,
            "block": np.where(S.KITS["case_id"].astype(str).str.extract(r"(\d+)")[0].astype(int).values < 300, "CM", "newer"),
            "mean_HU": S.KITS["original__firstorder__Mean"].values,
        })
        for kind in ["LR", "RF"]:
            for s, tag in [("Attenuation", "att"), ("Attenuation + texture", "att_tex"), ("Radiomic set", "radiomic")]:
                pred[f"p_{kind}_{tag}"] = S.EXT_P[(kind, s, "none")]
        pred.to_csv(S.OUT / "kits23_predictions.csv", index=False)
        try:
            import shutil as _sh
            _sh.copy(S.OUT / "kits23_predictions.csv", "/content/drive/MyDrive/kits_out/kits23_predictions.csv")
            print("[predictions] copied to MyDrive/kits_out/kits23_predictions.csv")
        except Exception as e:
            print("[predictions] could not copy to Drive:", e)
        print(pred.head().to_string(index=False))
        print(f"[predictions] saved {len(pred)} patients")
