"""Sensitivity analyses: likelihood-ratio comparator, cortex-normalized attenuation, isotropic resampling."""
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from rcc import config as cfg
from rcc.state import S
from rcc.cv import _impute_cols, _prob
from rcc.features import impute_from, select_within
from rcc.models import fit_tuned
from rcc.statistics import _logit, boot_auc, boot_delta, delong_test, lrt_added
from rcc.steps._runner import step


@step()
def comparator_and_reextraction():
    """Sensitivity analyses: likelihood-ratio comparator, cortex-normalised attenuation, isotropic resampling."""
    M45_LR_REPEATS  = cfg.H1_REPEATS_LR
    M45_RF_REPEATS  = cfg.H1_REPEATS_RF

    cfg.M45_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 78 + "\nLikelihood-ratio test against the logistic-regression attenuation score\n" + "=" * 78)
    # Each random-forest texture score added to the logistic-regression attenuation score
    m2_rows = []
    def _m2(tested, trained, idx, yv, P_lr_att, P_rf_att, P_rf_score, score_name, X_test):
        comps = {"LR attenuation score": _logit(P_lr_att[idx])}
        for cname, base in comps.items():
            stat, pv, coef = lrt_added(yv[idx], base, _logit(P_rf_score[idx]))
            m2_rows.append({"tested on": tested, "trained on": trained, "n": len(idx),
                            "added score": f"RF, {score_name}", "comparator": cname,
                            "LR chi2 (1 df)": round(stat, 2), "p": round(pv, 4),
                            "standardised coefficient": round(coef, 2)})

    cid = S.KITS["case_id"].astype(str).str.extract(r"(\d+)")[0].astype(int).values
    old = cid < 300
    for s in ["Texture only", "Radiomic set"]:
        for name, idx in [("KiTS23, all", np.arange(len(S.yk))), ("KiTS23, corticomedullary block", np.where(old)[0])]:
            _m2(name, "MPUH", idx, S.yk, S.EXT_P[("LR", "Attenuation", "none")], S.EXT_P[("RF", "Attenuation", "none")],
                S.EXT_P[("RF", s, "none")], s, S.Xk)
        for train_name in ["KiTS23, all cases (mixed phase)", "KiTS23, corticomedullary block (single phase)"]:
            _m2("MPUH", train_name, np.arange(len(S.y)), S.y, S.REV_P[(train_name, "LR")]["Attenuation"],
                S.REV_P[(train_name, "RF")]["Attenuation"], S.REV_P[(train_name, "RF")][s], s, S.X_all)
    m2 = pd.DataFrame(m2_rows)
    print("[M2] RF texture score added to the LR attenuation score\n")
    print(m2.to_string(index=False))
    m2.to_csv(S.OUT / "table51_m2_lrt_comparators.csv", index=False)

    # MPUH manifest
    def build_mpuh_manifest(root, out_csv):
        """Match each MPUH patient (the CSV stems in patient_ids) to a CT and a tumour mask
    under `root`, by the patient number in the file or folder name. A mask is a file
    whose name contains seg, label or mask; the CT is any other volume (NRRD/NIfTI)
    or a folder of DICOM files. Writes the manifest and lists what it could not match."""
        root = Path(root); vol_ext = (".nrrd", ".nii", ".nii.gz", ".mha", ".mhd")
        files = [p for p in root.rglob("*") if p.is_file() and p.name.lower().endswith(vol_ext)]
        dicom_dirs = sorted({p.parent for p in root.rglob("*") if p.is_file() and
                             (p.suffix.lower() == ".dcm" or (p.suffix == "" and p.stat().st_size > 50000))})
        is_mask = lambda p: any(t in p.name.lower() for t in ("seg", "label", "mask"))
        def num_in(path):          # numbers in the path below root, as whole tokens
            return set(int(n) for n in re.findall(r"(?<!\d)(\d{1,4})(?!\d)", str(path.relative_to(root))))
        rows, missing = [], []
        for pid in S.patient_ids:
            n = int(re.search(r"\d+", pid).group())
            masks = [p for p in files if is_mask(p) and n in num_in(p)]
            imgs = [p for p in files if not is_mask(p) and n in num_in(p)] + [d for d in dicom_dirs if n in num_in(d)]
            if len(masks) >= 1 and len(imgs) >= 1:
                rows.append({"file": pid, "image": str(sorted(imgs, key=lambda p: len(str(p)))[0]),
                             "mask": str(sorted(masks, key=lambda p: len(str(p)))[0]),
                             "n_candidates": f"{len(imgs)} CT, {len(masks)} mask"})
            else:
                missing.append(f"{pid} ({len(imgs)} CT, {len(masks)} mask found)")
        man = pd.DataFrame(rows); man.to_csv(out_csv, index=False)
        print(f"[manifest] {len(rows)} of {len(S.patient_ids)} MPUH patients matched -> {out_csv}")
        amb = man[man.n_candidates != "1 CT, 1 mask"] if len(man) else man
        if len(amb):
            print(f"[manifest] {len(amb)} patients had several candidates; the shortest path was taken. Check them:")
            print(amb.to_string(index=False))
        if missing:
            print(f"[manifest] not matched ({len(missing)}): fill these rows in by hand, then rerun")
            print("  " + "\n  ".join(missing[:40]))
        return man

    if cfg.RUN_EXTRACTION and not Path(cfg.MPUH_MANIFEST).exists():
        if Path(cfg.MPUH_IMAGE_DIR).exists():
            build_mpuh_manifest(cfg.MPUH_IMAGE_DIR, cfg.MPUH_MANIFEST)
        else:
            print(f"[manifest] neither {cfg.MPUH_MANIFEST} nor {cfg.MPUH_IMAGE_DIR} exists. Upload the MPUH CTs and "
                  "Slicer segmentations to MPUH_IMAGE_DIR, or write the manifest by hand.")

    if cfg.RUN_EXTRACTION:
        print("=" * 78 + "\nRe-extraction for M4/M5\n" + "=" * 78)
        subprocess.run([sys.executable, "-m", "pip", "-q", "install",
                        "git+https://github.com/AIM-Harvard/pyradiomics.git@146e3bd", "SimpleITK", "TotalSegmentator"], check=True)
        Path("/content/extract_m45.py").write_text(cfg.EXTRACT_PY)
        jobs = [("KiTS23", True)]
        if Path(cfg.MPUH_MANIFEST).exists():
            jobs.append(("MPUH", True))
        else:
            print(f"[M4/M5] {cfg.MPUH_MANIFEST} not found: MPUH extraction skipped, so M4/M5 cannot run yet")
        for cohort, _ in jobs:
            p = subprocess.Popen([sys.executable, "-u", "/content/extract_m45.py", cohort, str(cfg.M45_DIR), str(cfg.ISO_MM),
                                  "/content/m45_work", cfg.KITS_CSV, cfg.KITS_KIDNEY, cfg.MPUH_MANIFEST, str(cfg.MPUH_TUMOUR_LABEL)],
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in p.stdout:
                if "Warning" not in line:
                    print(line, end="", flush=True)
            p.wait()

    if not ((cfg.M45_DIR / "MPUH_m45.csv").exists() and (cfg.M45_DIR / "KiTS23_m45.csv").exists()):
        print("[M4/M5] extraction tables not complete yet; M2 results are saved, rerun this cell later")
    else:
        print("=" * 78 + "\nM4/M5\n" + "=" * 78)

        def _load_m45(path):
            d = pd.read_csv(path)
            d = d.rename(columns={c: "original__{}__{}".format(*c.split("_", 2)[1:]) for c in d if c.startswith("original_")})
            return d.drop_duplicates("case_id", keep="last").set_index(d.drop_duplicates("case_id", keep="last").case_id.astype(str))

        mp45 = _load_m45(cfg.M45_DIR / "MPUH_m45.csv")
        kt45 = _load_m45(cfg.M45_DIR / "KiTS23_m45.csv")
        k_ids = S.KITS["case_id"].astype(str).values
        miss_m = [p for p in S.patient_ids if p not in mp45.index]
        miss_k = [c for c in k_ids if c not in kt45.index]
        assert not miss_m, f"{len(miss_m)} MPUH patients missing from MPUH_m45.csv, e.g. {miss_m[:5]}"
        assert not miss_k, f"{len(miss_k)} KiTS23 cases missing from KiTS23_m45.csv, e.g. {miss_k[:5]}"
        mp45, kt45 = mp45.loc[S.patient_ids], kt45.loc[k_ids]

        # Pairing check: the re-extracted tumour must be the tumour in the original features.
        # Resampling moves the mean by a few HU at most; a large gap means a wrong image or mask.
        for name, X0, d in [("MPUH", S.X_all, mp45), ("KiTS23", S.Xk, kt45)]:
            j = S.feature_names_all.index("original__firstorder__Mean")
            v0 = S.feature_names_all.index("original__shape__VoxelVolume")
            gap = np.abs(X0[:, j] - d["original__firstorder__Mean"].values)
            vr = d["original__shape__VoxelVolume"].values / X0[:, v0]
            bad = np.where((gap > 10) | (vr < 0.8) | (vr > 1.25))[0]
            print(f"[pairing] {name}: mean HU r = {np.corrcoef(X0[:, j], d['original__firstorder__Mean'])[0, 1]:.3f}, "
                  f"median |gap| {np.median(gap):.1f} HU; {len(bad)} cases with gap > 10 HU or volume off by > 20%")
            if len(bad):
                print("   check these before trusting M4/M5:", list(d.index[bad][:20]))

        # Reference tissue: missing values get the cohort median, and the count is reported
        def _ref(d, col):
            v = d[col].astype(float).values
            print(f"   {col}: {np.isnan(v).sum()} missing of {len(v)}, median {np.nanmedian(v):.0f} HU")
            return np.where(np.isnan(v), np.nanmedian(v), v)
        print("[reference] MPUH"); cort_m = _ref(mp45, "cortex_hu")
        print("[reference] KiTS23"); cort_k = _ref(kt45, "cortex_hu")

        def _norm(X, cort):
            A = X[:, S.ATT_IDX]
            return A - cort[:, None] if cfg.CORTEX_NORM == "difference" else A / np.clip(cort, 30, None)[:, None]

        NF = len(S.feature_names_all)
        NORM_IDX = np.arange(NF, NF + len(S.ATT_IDX))
        Xm_norm = np.c_[S.X_all, _norm(S.X_all, cort_m)]      # texture columns unchanged; 4 normalised attenuation columns appended
        Xk_norm = np.c_[S.Xk, _norm(S.Xk, cort_k)]
        Xm_iso = mp45[S.feature_names_all].values.astype(float)
        Xk_iso = kt45[S.feature_names_all].values.astype(float)

        def h1_variant(label, Xm, Xkk, att):
            """Attenuation vs attenuation + texture inside the same tuned classifier:
        within MPUH (nested CV, same folds), MPUH -> KiTS23 (frozen), KiTS23 -> MPUH (frozen, post hoc)."""
            rows, lrt = [], []
            def sets(Xtr):
                tex = select_within(Xtr, S.TEXTURE_IDX)
                return {"Attenuation": np.asarray(att), "Texture only": tex, "Attenuation + texture": np.r_[att, tex]}

            def report(direction, yv, P, Xatt):
                for kind in ["LR", "RF"]:
                    ref = P[(kind, "Attenuation")]; lo, hi = boot_auc(yv, ref)
                    rows.append({"features": label, "direction": direction, "Classifier": kind, "Feature set": "Attenuation",
                                 "AUC (95% CI)": f"{roc_auc_score(yv, ref):.3f} ({lo:.3f}, {hi:.3f})"})
                    p = P[(kind, "Attenuation + texture")]; lo, hi = boot_auc(yv, p); dlo, dhi, se = boot_delta(yv, p, ref)
                    rows.append({"features": label, "direction": direction, "Classifier": kind, "Feature set": "Attenuation + texture",
                                 "AUC (95% CI)": f"{roc_auc_score(yv, p):.3f} ({lo:.3f}, {hi:.3f})",
                                 "ΔAUC (95% CI)": f"{roc_auc_score(yv, p) - roc_auc_score(yv, ref):+.3f} ({dlo:+.3f}, {dhi:+.3f})",
                                 "DeLong p": round(delong_test(yv, p, ref)[1], 4), "MDE": round(2.80 * se, 3)})
                    for cname, base in [("as in the paper", Xatt if direction == "within MPUH" else _logit(ref)),
                                        ("LR attenuation score", _logit(P[("LR", "Attenuation")]))]:
                        if kind == "LR" and cname == "LR attenuation score" and direction != "within MPUH":
                            continue
                        stat, pv, _ = lrt_added(yv, base, _logit(P[(kind, "Texture only")]))
                        lrt.append({"features": label, "direction": direction, "score": f"{kind}, texture",
                                    "comparator": cname, "chi2": round(stat, 2), "p": round(pv, 4)})

            def att_matrix(X, cols):
                A = X[:, cols].astype(float).copy(); med = np.nanmedian(A, axis=0); bad = np.isnan(A)
                A[bad] = np.take(med, np.where(bad)[1]); return A

            # within MPUH: nested CV on the same folds as the main H1 analysis
            P = {}
            for kind, n_rep in [("LR", M45_LR_REPEATS), ("RF", M45_RF_REPEATS)]:
                acc = defaultdict(lambda: np.zeros((n_rep, len(S.y))))
                for r in range(n_rep):
                    for k in range(r * cfg.N_FOLDS, (r + 1) * cfg.N_FOLDS):
                        tr, te = S.FOLDS[k]
                        for s, cols in sets(Xm[tr]).items():
                            Xf = _impute_cols(Xm, tr, list(cols))
                            m, _ = fit_tuned(kind, Xf[tr], S.y[tr], S.GROUPS[tr])
                            acc[s][r, te] = _prob(m, Xf[te])
                for s, v in acc.items():
                    P[(kind, s)] = v.mean(0)
                print(f"  [{label}] within MPUH, {kind} done", flush=True)
            report("within MPUH", S.y, P, att_matrix(Xm, att))

            # MPUH -> KiTS23, frozen
            P, ALL = {}, np.arange(len(S.y))
            for kind in ["LR", "RF"]:
                for s, cols in sets(Xm).items():
                    A, B = impute_from(Xm, ALL, Xkk, list(cols))
                    m, _ = fit_tuned(kind, A, S.y, S.GROUPS); P[(kind, s)] = _prob(m, B)
            report("MPUH -> KiTS23", S.yk, P, att_matrix(Xkk, att))

            # KiTS23 -> MPUH, frozen (post hoc)
            P, ALLK = {}, np.arange(len(S.yk))
            for kind in ["LR", "RF"]:
                for s, cols in sets(Xkk).items():
                    A, B = impute_from(Xkk, ALLK, Xm, list(cols))
                    m, _ = fit_tuned(kind, A, S.yk, ALLK); P[(kind, s)] = _prob(m, B)
            report("KiTS23 -> MPUH (post hoc)", S.y, P, att_matrix(Xm, att))
            print(f"  [{label}] done", flush=True)
            return rows, lrt

        all_rows, all_lrt = [], []
        for label, Xm, Xkk, att in [
                ("original features (native spacing, absolute HU)", S.X_all, S.Xk, S.ATT_IDX),
                (f"M4: cortex-normalised attenuation ({cfg.CORTEX_NORM})", Xm_norm, Xk_norm, NORM_IDX),
                ("M5: isotropic resampling, absolute HU", Xm_iso, Xk_iso, S.ATT_IDX)]:
            r, l = h1_variant(label, Xm, Xkk, att); all_rows += r; all_lrt += l

        m45 = pd.DataFrame(all_rows); m45_lrt = pd.DataFrame(all_lrt)
        pd.set_option("display.width", 250)
        print("\n[M4/M5] attenuation vs attenuation + texture under each feature definition\n")
        print(m45.to_string(index=False))
        print("\n[M4/M5] likelihood-ratio test, texture score added to each comparator\n")
        print(m45_lrt.to_string(index=False))
        m45.to_csv(S.OUT / "table52_m4_m5_h1.csv", index=False)
        m45_lrt.to_csv(S.OUT / "table53_m4_m5_lrt.csv", index=False)
        print("\nThe first block reruns the published analysis with the same code; it should match")
        print("Tables 3 to 5 to within Monte Carlo error. If it does not, stop and check before reading M4/M5.")


@step()
def kits23_feature_variants():
    """Cortex-normalised and isotropic features inside KiTS23 (cross-validation)."""
    kt = pd.read_csv(cfg.KO_DIR / "KiTS23_m45.csv")
    kt = kt.rename(columns={c: "original__{}__{}".format(*c.split("_", 2)[1:]) for c in kt if c.startswith("original_")})
    kt = kt.drop_duplicates("case_id", keep="last")
    kt.index = kt.case_id.astype(str)
    k_ids = S.KITS["case_id"].astype(str).values
    miss = [c for c in k_ids if c not in kt.index]
    assert not miss, f"{len(miss)} KiTS23 cases missing from KiTS23_m45.csv, e.g. {miss[:5]}; rerun the extraction"
    kt = kt.loc[k_ids]

    # pairing check against the original features
    j = S.feature_names_all.index("original__firstorder__Mean"); v = S.feature_names_all.index("original__shape__VoxelVolume")
    gap = np.abs(S.Xk[:, j] - kt["original__firstorder__Mean"].values)
    vr = kt["original__shape__VoxelVolume"].values / S.Xk[:, v]
    bad = np.where((gap > 10) | (vr < 0.8) | (vr > 1.25))[0]
    print(f"[pairing] KiTS23: median |mean HU gap| {np.median(gap):.1f}; {len(bad)} cases off by > 10 HU or > 20% volume"
          + (f": {list(kt.index[bad][:20])}" if len(bad) else ""))

    cort = kt["cortex_hu"].astype(float).values
    print(f"[reference] cortex_hu missing in {np.isnan(cort).sum()} of {len(cort)} (given the median), "
          f"median {np.nanmedian(cort):.0f} HU")
    cort = np.where(np.isnan(cort), np.nanmedian(cort), cort)
    A = S.Xk[:, S.ATT_IDX]
    A_norm = A - cort[:, None] if cfg.KO_NORM == "difference" else A / np.clip(cort, 30, None)[:, None]
    NORM_COLS = np.arange(S.Xk.shape[1], S.Xk.shape[1] + len(S.ATT_IDX))
    VARIANTS = [("original features (native spacing, absolute HU)", S.Xk, S.ATT_IDX),
                (f"M4: cortex-normalised attenuation ({cfg.KO_NORM})", np.c_[S.Xk, A_norm], NORM_COLS),
                ("M5: 1 mm isotropic, absolute HU", kt[S.feature_names_all].values.astype(float), S.ATT_IDX)]

    cid = S.KITS["case_id"].astype(str).str.extract(r"(\d+)")[0].astype(int).values
    BLOCKS = [("all KiTS23", np.arange(len(S.yk))), ("corticomedullary block", np.where(cid < 300)[0]),
              ("newer cases", np.where(cid >= 300)[0])]
    GK = np.arange(len(S.yk))

    ko_rows, ko_lrt = [], []
    for label, X, att in VARIANTS:
        P = {(k, s): np.zeros((cfg.KO_REPEATS, len(S.yk))) for k in ["LR", "RF"]
             for s in ["Attenuation", "Texture only", "Attenuation + texture"]}
        for r in range(cfg.KO_REPEATS):
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=cfg.SEED + r).split(X, S.yk):
                tex = select_within(X[tr], S.TEXTURE_IDX)
                sets = {"Attenuation": np.asarray(att), "Texture only": tex, "Attenuation + texture": np.r_[att, tex]}
                for kind in ["LR", "RF"]:
                    for s, cols in sets.items():
                        Atr, Bte = impute_from(X, tr, X[te], list(cols))
                        m, _ = fit_tuned(kind, Atr, S.yk[tr], GK[tr])
                        P[(kind, s)][r, te] = _prob(m, Bte)
            print(f"  [{label}] repeat {r + 1}/{cfg.KO_REPEATS} done", flush=True)
        P = {k: v.mean(0) for k, v in P.items()}
        for block, idx in BLOCKS:
            yy = S.yk[idx]
            if len(idx) < 20 or min((yy == 0).sum(), (yy == 1).sum()) < 5:
                print(f"  [{block}] too few cases, skipped"); continue
            for kind in ["LR", "RF"]:
                a, t = P[(kind, "Attenuation")][idx], P[(kind, "Attenuation + texture")][idx]
                lo, hi = boot_auc(yy, a); dlo, dhi, se = boot_delta(yy, t, a)
                ko_rows.append({"features": label, "scored in": block, "n": len(idx), "Classifier": kind,
                                "attenuation AUC (95% CI)": f"{roc_auc_score(yy, a):.3f} ({lo:.3f}, {hi:.3f})",
                                "+ texture AUC": f"{roc_auc_score(yy, t):.3f}",
                                "ΔAUC (95% CI)": f"{roc_auc_score(yy, t) - roc_auc_score(yy, a):+.3f} ({dlo:+.3f}, {dhi:+.3f})",
                                "DeLong p": round(delong_test(yy, t, a)[1], 4), "MDE": round(2.80 * se, 3)})
                for cname, base in [("same-classifier attenuation score", _logit(a)),
                                    ("LR attenuation score", _logit(P[("LR", "Attenuation")][idx]))]:
                    if kind == "LR" and cname == "LR attenuation score":
                        continue
                    stat, pv, _ = lrt_added(yy, base, _logit(P[(kind, "Texture only")][idx]))
                    ko_lrt.append({"features": label, "scored in": block, "score": f"{kind}, texture",
                                   "comparator": cname, "chi2": round(stat, 2), "p": round(pv, 4)})

    ko = pd.DataFrame(ko_rows); ko_l = pd.DataFrame(ko_lrt)
    pd.set_option("display.width", 250)
    print("\n[M4/M5, KiTS23 only] attenuation vs attenuation + texture, held-out predictions\n")
    print(ko.to_string(index=False))
    print("\n[M4/M5, KiTS23 only] likelihood-ratio test, texture score added to each comparator\n")
    print(ko_l.to_string(index=False))
    ko.to_csv(S.OUT / "table54_m4_m5_kits_cv.csv", index=False)
    ko_l.to_csv(S.OUT / "table55_m4_m5_kits_cv_lrt.csv", index=False)
    print("\nCheck first: the original-feature LR rows should reproduce the refitted KiTS23 analysis: attenuation 0.673,")
    print("delta AUC +0.070 overall, +0.045 in the corticomedullary block and +0.128 in the newer cases.")
