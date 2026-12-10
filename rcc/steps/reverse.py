"""Reverse direction: models trained on KiTS23 and applied to MPUH."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from rcc import config as cfg
from rcc.state import S
from rcc.cv import _prob
from rcc.features import h1_sets, impute_from, select_within
from rcc.models import fit_tuned
from rcc.statistics import _logit, boot_auc, boot_delta, calibration_stats, delong_test, lrt_added
from rcc.steps._runner import step


@step()
def reverse_direction():
    """Reverse direction: train on KiTS23, test on MPUH."""
    if S.KITS is None:
        print("[reverse] KiTS table not loaded; skipped")
    else:
        cid = S.KITS["case_id"].astype(str).str.extract(r"(\d+)")[0].astype(int).values
        old = cid < 300
        GK = np.arange(len(S.yk))

        rows, lrt_rows, S.REV_P = [], [], {}
        for train_name, tr in [("KiTS23, all cases (mixed phase)", np.arange(len(S.yk))),
                               ("KiTS23, corticomedullary block (single phase)", np.where(old)[0])]:
            sets = h1_sets(S.Xk[tr])
            pi_tr = float(S.yk[tr].mean())
            for kind in ["LR", "RF"]:
                P = {}
                for s, cols in sets.items():
                    A, B = impute_from(S.Xk, tr, S.X_all, list(cols))
                    m, _ = fit_tuned(kind, A, S.yk[tr], GK[tr])
                    P[s] = _prob(m, B)
                S.REV_P[(train_name, kind)] = P
                ref = P["Attenuation"]
                for s in cfg.SET_ORDER:
                    p = P[s]; lo, hi = boot_auc(S.y, p)
                    row = {"trained on": train_name, "n train": len(tr), "Classifier": kind, "Feature set": s,
                           "MPUH AUC (95% CI)": f"{roc_auc_score(S.y, p):.3f} ({lo:.3f}, {hi:.3f})"}
                    if s == "Attenuation":
                        cs = calibration_stats(S.y, p)
                        row |= {"slope": round(cs["Calib slope"], 2), "intercept": round(cs["Calib intercept"], 2),
                                "predicted intercept": round(float(_logit(S.pi_int) - _logit(pi_tr)), 2)}
                    else:
                        dlo, dhi, se = boot_delta(S.y, p, ref)
                        row |= {"ΔAUC vs attenuation (95% CI)": f"{roc_auc_score(S.y, p) - roc_auc_score(S.y, ref):+.3f} "
                                                                 f"({dlo:+.3f}, {dhi:+.3f})",
                                "DeLong p": round(delong_test(S.y, p, ref)[1], 4), "MDE (80% power)": round(2.80 * se, 3)}
                    rows.append(row)
                for s in ["Texture only", "Radiomic set"]:
                    stat, pv, coef = lrt_added(S.y, _logit(ref), _logit(P[s]))
                    lrt_rows.append({"trained on": train_name, "Score from": f"{kind}, {s}",
                                     "LR chi2 (1 df)": round(stat, 3), "p": round(pv, 4)})
        rev = pd.DataFrame(rows); rev_lrt = pd.DataFrame(lrt_rows)
        print("[reverse] trained on KiTS23, tested on MPUH\n", rev.to_string(index=False))
        print("\n[reverse] likelihood-ratio test, texture score added to the attenuation score (MPUH)\n", rev_lrt.to_string(index=False))
        rev.to_csv(S.OUT / "table47_reverse_kits_to_mpuh.csv", index=False)
        rev_lrt.to_csv(S.OUT / "table48_reverse_lrt.csv", index=False)

        # pooled KiTS23 CV (no block term), held-out predictions scored within each block
        REPS = 3
        Pp = {s: np.zeros((REPS, len(S.yk))) for s in ["Attenuation", "Attenuation + texture"]}
        for r in range(REPS):
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=cfg.SEED + r).split(S.Xk, S.yk):
                tex = select_within(S.Xk[tr], S.TEXTURE_IDX)
                for s, cols in {"Attenuation": S.ATT_IDX, "Attenuation + texture": np.r_[S.ATT_IDX, tex]}.items():
                    A, B = impute_from(S.Xk, tr, S.Xk[te], list(cols))
                    m, _ = fit_tuned("LR", A, S.yk[tr], GK[tr])
                    Pp[s][r, te] = _prob(m, B)
        Pp = {s: v.mean(0) for s, v in Pp.items()}
        rows = []
        for name, idx in [("all KiTS23", np.arange(len(S.yk))), ("corticomedullary block", np.where(old)[0]),
                          ("newer cases", np.where(~old)[0])]:
            yy, a, t = S.yk[idx], Pp["Attenuation"][idx], Pp["Attenuation + texture"][idx]
            if len(idx) < 20 or min((yy == 0).sum(), (yy == 1).sum()) < 5:
                print(f"  [{name}] too few cases, skipped"); continue
            lo, hi = boot_auc(yy, a); dlo, dhi, _ = boot_delta(yy, t, a)
            rows.append({"scored in": name, "n": len(idx), "non-ccRCC": int((yy == 0).sum()),
                         "attenuation AUC (95% CI)": f"{roc_auc_score(yy, a):.3f} ({lo:.3f}, {hi:.3f})",
                         "ΔAUC, + texture (95% CI)": f"{roc_auc_score(yy, t) - roc_auc_score(yy, a):+.3f} ({dlo:+.3f}, {dhi:+.3f})"})
        pooled_by_block = pd.DataFrame(rows)
        print("\n[reverse] pooled KiTS23 model, held-out predictions scored within each block\n", pooled_by_block.to_string(index=False))
        pooled_by_block.to_csv(S.OUT / "table49_pooled_kits_cv_by_block.csv", index=False)


@step()
def by_subtype():
    """ccRCC against each non-ccRCC subtype in KiTS23 (frozen MPUH models)."""
    if S.KITS is None or "subtype" not in S.KITS:
        print("[subtypes] KiTS table or subtype column missing; skipped")
    else:
        sub = S.KITS["subtype"].astype(str).values
        cid = S.KITS["case_id"].astype(str).str.extract(r"(\d+)")[0].astype(int).values
        names = {"papillary_rcc": "papillary", "chromophobe_rcc": "chromophobe", "rcc_unclassified": "unclassified"}
        hu = S.KITS["original__firstorder__Mean"].values

        print("[subtypes] tumour mean HU by subtype, median (IQR)")
        for s in ["clear_cell_rcc", *names]:
            v = hu[sub == s]
            if len(v) == 0:
                continue
            print(f"  {s:18s} n={len(v):3d}  {np.median(v):.1f} ({np.percentile(v, 25):.1f}, {np.percentile(v, 75):.1f})")

        rows = []
        for block_name, in_block in [("all KiTS23", np.ones(len(S.yk), bool)), ("corticomedullary block", cid < 300)]:
            for s, short in names.items():
                idx = np.where(in_block & ((sub == "clear_cell_rcc") | (sub == s)))[0]
                n_other = int((sub[idx] == s).sum())
                row = {"cases": block_name, "ccRCC vs": short, "n ccRCC": int((sub[idx] == "clear_cell_rcc").sum()),
                       "n subtype": n_other}
                if n_other < 10:
                    row["note"] = "too few for an AUC"
                    rows.append(row); continue
                yy = S.yk[idx]
                for kind in ["LR", "RF"]:
                    a = S.EXT_P[(kind, "Attenuation", "none")][idx]
                    t = S.EXT_P[(kind, "Attenuation + texture", "none")][idx]
                    lo, hi = boot_auc(yy, a); dlo, dhi, _ = boot_delta(yy, t, a)
                    row[f"{kind} attenuation AUC (95% CI)"] = f"{roc_auc_score(yy, a):.3f} ({lo:.3f}, {hi:.3f})"
                    row[f"{kind} ΔAUC + texture (95% CI)"] = (f"{roc_auc_score(yy, t) - roc_auc_score(yy, a):+.3f} "
                                                             f"({dlo:+.3f}, {dhi:+.3f})")
                rows.append(row)
        by_sub = pd.DataFrame(rows)
        print("\n[subtypes] frozen MPUH models, ccRCC against each non-ccRCC subtype\n", by_sub.to_string(index=False))
        by_sub.to_csv(S.OUT / "table50_kits_by_subtype.csv", index=False)
