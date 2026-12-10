"""Discrimination, calibration, DeLong and likelihood-ratio tests, bootstrap intervals."""
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import brentq
from scipy.stats import chi2 as _chi2, friedmanchisquare, norm, wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

from rcc import config as cfg


def compute_metrics(y_true, y_pred, y_prob):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Balanced Accuracy": balanced_accuracy_score(y_true, y_pred),
        "AUC-ROC": roc_auc_score(y_true, y_prob),
        "AUC-PR": average_precision_score(y_true, y_prob),
        "F1-Score": f1_score(y_true, y_pred, zero_division=0),
        "F2-Score": fbeta_score(y_true, y_pred, beta=2, zero_division=0),
        "Precision (PPV)": precision_score(y_true, y_pred, zero_division=0),
        "Sensitivity": recall_score(y_true, y_pred, zero_division=0),
        "Specificity": tn / (tn + fp) if (tn + fp) else np.nan,
        "NPV": tn / (tn + fn) if (tn + fn) else np.nan,
        "MCC": matthews_corrcoef(y_true, y_pred),
        "Cohen's Kappa": cohen_kappa_score(y_true, y_pred),
        "Brier Score": brier_score_loss(y_true, y_prob),
        "nccRCC Precision": precision_score(y_true, y_pred, pos_label=0, zero_division=0),
        "nccRCC Recall": recall_score(y_true, y_pred, pos_label=0, zero_division=0),
        "nccRCC F1": f1_score(y_true, y_pred, pos_label=0, zero_division=0),
        "TP": tp, "TN": tn, "FP": fp, "FN": fn,
    }


def calibration_stats(y_true, y_prob, n_bins=10):
    """Brier, calibration slope, calibration-in-the-large, ECE, MCE.

    slope     : coefficient of logit(p) in a logistic recalibration model.
                1 = correct spread, <1 = overconfident, >1 = underconfident.
    intercept : the offset a solving mean(sigmoid(logit(p) + a)) = mean(y).
                0 = correct on average; >0 = the model under-predicts the event.
    """
    y = np.asarray(y_true, float)
    p = np.clip(np.asarray(y_prob, float), 1e-6, 1 - 1e-6)
    logit = np.log(p / (1 - p))

    try:
        slope = float(LogisticRegression(penalty=None, solver="lbfgs", max_iter=1000)
                      .fit(logit.reshape(-1, 1), y).coef_[0][0])
    except Exception:
        slope = np.nan

    def _gap(a):
        return float(np.mean(1.0 / (1.0 + np.exp(-(logit + a)))) - y.mean())
    try:
        icpt = float(brentq(_gap, -20, 20)) if _gap(-20) * _gap(20) < 0 else np.nan
    except Exception:
        icpt = np.nan

    edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, max(len(edges) - 2, 0))
    ece, mce = 0.0, 0.0
    for b in np.unique(idx):
        sel = idx == b
        gap = abs(y[sel].mean() - p[sel].mean())
        ece += sel.mean() * gap
        mce = max(mce, gap)

    return {"Brier": float(brier_score_loss(y, p)), "Calib slope": slope,
            "Calib intercept": icpt, "ECE": float(ece), "MCE": float(mce)}


def calib_ci(y_true, y_prob, n_boot=cfg.CAL_BOOT, seed=cfg.SEED):
    """Stratified bootstrap CIs for calibration slope and calibration-in-the-large."""
    rng = np.random.default_rng(seed)
    y_true, y_prob = np.asarray(y_true), np.asarray(y_prob)
    pos, neg = np.where(y_true == 1)[0], np.where(y_true == 0)[0]
    s, a = [], []
    for _ in range(n_boot):
        i = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        c = calibration_stats(y_true[i], y_prob[i])
        s.append(c["Calib slope"]); a.append(c["Calib intercept"])
    return (*np.nanpercentile(s, [2.5, 97.5]), *np.nanpercentile(a, [2.5, 97.5]))


def calibration_verdict(row):
    """Slope and intercept answer different questions, so say both.
    Positive class = ccRCC; intercept > 0 means predicted P(ccRCC) is too LOW."""
    s, i = row["Calib slope"], row["Calib intercept"]
    if not np.isfinite(s):
        return "not estimable"
    if 0.8 <= s <= 1.25 and abs(i) <= 0.25 and row["ECE"] <= 0.10:
        return "well calibrated"
    spread = ("spread ok" if 0.8 <= s <= 1.25 else
              "too extreme (slope < 0.8)" if s < 0.8 else "too compressed (slope > 1.25)")
    large = ("no bias in the large" if abs(i) <= 0.25 else
             "under-predicts ccRCC" if i > 0 else "over-predicts ccRCC")
    return f"{spread}; {large}"


def hosmer_lemeshow(y_true, y_prob, g=5):
    """Supplementary only. Returns NaN when the chi-square approximation is
    invalid — which at 76% prevalence is most of the time. NaN means the test
    does not apply, NOT that the model is well calibrated."""
    df = pd.DataFrame({"y": y_true, "p": y_prob})
    try:
        df["bin"] = pd.qcut(df["p"], g, duplicates="drop", labels=False)
    except ValueError:
        return np.nan, np.nan
    nbins = df["bin"].nunique()
    if nbins < 3:
        return np.nan, np.nan
    t = df.groupby("bin").agg(op=("y", "sum"), on=("y", lambda x: (1 - x).sum()),
                              ep=("p", "sum"), en=("p", lambda x: (1 - x).sum()))
    if (t.ep < 1).any() or (t.en < 1).any():
        return np.nan, np.nan          # expected counts too small for chi-square
    chi2 = (((t.op - t.ep) ** 2 / t.ep) + ((t.on - t.en) ** 2 / t.en)).sum()
    return chi2, 1 - stats.chi2.cdf(chi2, df=nbins - 2)


# paired DeLong (Sun & Xu fast midrank)
def _midrank(x):
    J = np.argsort(x); Z = x[J]; N = len(x)
    T = np.zeros(N, float); i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    T2 = np.empty(N, float); T2[J] = T
    return T2


def _delong_cov(preds_sorted, m):
    """preds_sorted: (k models, N patients), the m positives first."""
    k, N = preds_sorted.shape
    n = N - m
    pos, neg = preds_sorted[:, :m], preds_sorted[:, m:]
    tx = np.empty((k, m)); ty = np.empty((k, n)); tz = np.empty((k, N))
    for r in range(k):
        tx[r] = _midrank(pos[r]); ty[r] = _midrank(neg[r]); tz[r] = _midrank(preds_sorted[r])
    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.cov(v01, ddof=1).reshape(k, k)
    sy = np.cov(v10, ddof=1).reshape(k, k)
    return aucs, sx / m + sy / n


def delong_test(y_true, pa, pb):
    """Paired DeLong for two correlated ROC curves. Returns (z, p).
    """
    y_true = np.asarray(y_true)
    order = np.argsort(-y_true, kind="mergesort")          # positives first, stable
    m = int(y_true.sum())
    preds = np.vstack([np.asarray(pa, float)[order], np.asarray(pb, float)[order]])
    aucs, cov = _delong_cov(preds, m)
    var_diff = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    se = float(np.sqrt(max(var_diff, 0.0)))
    z = (aucs[0] - aucs[1]) / (se + 1e-12)
    return float(z), float(2 * (1 - norm.cdf(abs(z))))


def delong_auc_ci(y_true, prob, alpha=0.05):
    """Analytic DeLong 95% CI for a single AUC."""
    y_true = np.asarray(y_true)
    order = np.argsort(-y_true, kind="mergesort")
    m = int(y_true.sum())
    auc, cov = _delong_cov(np.asarray(prob, float)[order].reshape(1, -1), m)
    se = float(np.sqrt(max(cov[0, 0], 0.0)))
    z = norm.ppf(1 - alpha / 2)
    return float(auc[0]), max(0., float(auc[0] - z * se)), min(1., float(auc[0] + z * se))


def nadeau_bengio_t(diffs, n_test, n_train):
    """Corrected resampled t-test. Repeated-CV folds share training data, so the
    naive variance of the fold differences is too small and the plain Wilcoxon /
    t-test on 50 overlapping folds is anti-conservative."""
    d = np.asarray(diffs, float); n = len(d)
    var = d.var(ddof=1)
    if var <= 0:
        return (np.inf if d.mean() > 0 else -np.inf if d.mean() < 0 else 0.0), 0.0
    t = d.mean() / np.sqrt(var * (1.0 / n + n_test / n_train))
    return float(t), float(2 * (1 - stats.t.cdf(abs(t), df=n - 1)))


def run_stats(results, prob_store, ref_by=cfg.REF_BY):
    names = list(results.keys())
    auc = np.array([[m["AUC-ROC"] for m in results[n]] for n in names])
    n_obs = auc.shape[1]

    chi2_f, p_f = friedmanchisquare(*auc)
    print(f"[STATS] Friedman chi2={chi2_f:.3f}  p={p_f:.4g} (unadjusted omnibus, "
          f"{n_obs} folds x {len(names)} models)")
    print("        NOTE: the 50 estimates come from 10 repeats of the same 135 "
          "patients and are NOT independent.\n"
          "        Treat this p-value as a screening result, not as evidence of "
          "effect size. The Nadeau-Bengio\n"
          "        column in the Wilcoxon table is the dependence-corrected view.")

    yt = np.array(prob_store[names[0]]["y_true"])
    pooled = {n: roc_auc_score(yt, np.array(prob_store[n]["y_prob"])) for n in names}
    best_fold   = names[int(np.argmax(auc.mean(axis=1)))]
    best_pooled = max(pooled, key=pooled.get)
    best = best_pooled if ref_by == "pooled" else best_fold

    print(f"\n[STATS] highest mean fold AUC : {best_fold} ({auc.mean(axis=1).max():.3f})")
    print(f"[STATS] highest pooled OOF AUC: {best_pooled} ({pooled[best_pooled]:.3f})")
    if best_fold != best_pooled:
        print("        These disagree. That is itself a result: the top model is not "
              "stable to how you\n        aggregate. Report the reference model and "
              "the aggregation together, never a bare 'best'.")
    print(f"[STATS] reference classifier (REF_BY='{ref_by}'): {best}")

    k = len(names) - 1
    n_test = len(yt) / cfg.N_FOLDS
    n_train = len(yt) - n_test

    # DeLong, PRIMARY, Bonferroni-adjusted over the k comparisons
    dl = []
    for n in names:
        if n == best:
            continue
        z, p = delong_test(yt, np.array(prob_store[best]["y_prob"]),
                           np.array(prob_store[n]["y_prob"]))
        pb = min(p * k, 1.0)
        dl.append({"Comparison": f"{best} vs {n}",
                   "AUC ref": round(pooled[best], 3), "AUC other": round(pooled[n], 3),
                   "dAUC": round(pooled[best] - pooled[n], 3),
                   "Z": round(z, 3), "p_raw": round(p, 4),
                   "p_Bonferroni": round(pb, 4),
                   "Sig": "Yes" if pb < 0.05 else "No"})
    dl_df = pd.DataFrame(dl)

    # Wilcoxon on fold estimates, plus the dependence correction
    floor = 2.0 ** -(n_obs - 1)
    rows = []
    for n in names:
        if n == best:
            continue
        d = auc[names.index(best)] - auc[names.index(n)]
        try:
            _, pw = wilcoxon(auc[names.index(best)], auc[names.index(n)],
                             alternative="two-sided", zero_method="zsplit")
        except ValueError:
            pw = 1.0
        t_nb, p_nb = nadeau_bengio_t(d, n_test, n_train)
        rows.append({"Comparison": f"{best} vs {n}",
                     "mean dAUC": round(float(d.mean()), 4),
                     "p_raw": round(pw, 4), "p_Bonferroni": round(min(pw * k, 1.0), 4),
                     "Sig": "Yes" if min(pw * k, 1.0) < 0.05 else "No",
                     "NB t": round(t_nb, 3),
                     "NB p_Bonf": round(min(p_nb * k, 1.0), 4),
                     "Sig (NB)": "Yes" if min(p_nb * k, 1.0) < 0.05 else "No"})
    wc_df = pd.DataFrame(rows)
    print(f"\n[STATS] exact Wilcoxon two-sided p floor at n={n_obs}: {floor:.4g} "
          f"(at n=5 it was {2.0**-4:.4f}, above 0.05 before any correction)")

    # calibration
    cal = []
    for n in names:
        yp = np.array(prob_store[n]["y_prob"])
        cs = calibration_stats(yt, yp)
        c, p = hosmer_lemeshow(yt, yp, g=5)
        a, lo, hi = delong_auc_ci(yt, yp)
        cs.update({"Model": n, "AUC (pooled)": round(a, 3),
                   "AUC 95% CI": f"[{lo:.3f}, {hi:.3f}]"})
        s_lo, s_hi, i_lo, i_hi = calib_ci(yt, yp)
        cs["Slope 95% CI"] = f"[{s_lo:.2f}, {s_hi:.2f}]"
        cs["Intercept 95% CI"] = f"[{i_lo:.2f}, {i_hi:.2f}]"
        cs["Verdict"] = calibration_verdict(cs)
        if (i_hi - i_lo) > 3 or (s_hi - s_lo) > 3:
            cs["Verdict"] += "; CI unstable (near-separation in bootstrap)"
        cs["HL chi2 (suppl.)"] = "NA" if np.isnan(c) else round(c, 3)
        cs["HL p (suppl.)"] = "NA" if np.isnan(p) else round(p, 4)
        cal.append(cs)
    cal_df = (pd.DataFrame(cal)[["Model", "AUC (pooled)", "AUC 95% CI", "Brier",
                                 "Calib slope", "Slope 95% CI", "Calib intercept",
                                 "Intercept 95% CI", "ECE", "MCE",
                                 "Verdict", "HL chi2 (suppl.)", "HL p (suppl.)"]]
              .round(4).sort_values("Brier").reset_index(drop=True))
    n_bad = int((cal_df["HL chi2 (suppl.)"] == "NA").sum())
    print(f"[STATS] Hosmer-Lemeshow inapplicable for {n_bad}/{len(names)} models "
          f"— report calibration slope/intercept/ECE instead.")
    return wc_df, dl_df, cal_df, p_f, best


def metrics_at(y_true, y_prob, thr=cfg.THRESHOLD):
    yp = (np.asarray(y_prob) >= thr).astype(int)
    return compute_metrics(np.asarray(y_true), yp, np.asarray(y_prob))


def boot_ci(y_true, y_prob, fn, n_boot=2000, seed=cfg.SEED, alpha=0.05):
    """Stratified percentile bootstrap over patients (resamples cases, not folds)."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true); y_prob = np.asarray(y_prob)
    pos, neg = np.where(y_true == 1)[0], np.where(y_true == 0)[0]
    vals = []
    for _ in range(n_boot):
        i = np.concatenate([rng.choice(pos, len(pos), True),
                            rng.choice(neg, len(neg), True)])
        try:
            v = fn(y_true[i], y_prob[i])
            if np.isfinite(v):
                vals.append(v)
        except Exception:
            pass
    if not vals:
        return np.nan, np.nan
    return tuple(np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)]))


def nogueira_stability(Z):
    """Z: n_folds x n_features binary selection matrix. 1 = perfectly stable."""
    Z = np.asarray(Z, float); M, d = Z.shape
    if M < 2:
        return np.nan
    pf = Z.mean(0); kbar = Z.sum(1).mean()
    den = (kbar / d) * (1 - kbar / d)
    if den <= 0:
        return np.nan
    return 1 - (M / (M - 1)) * pf.dot(1 - pf) / (d * den)


def mean_jaccard(sets):
    js = [len(a & b) / len(a | b) for i, a in enumerate(sets)
          for b in sets[i + 1:] if len(a | b)]
    return float(np.mean(js)) if js else np.nan


def boot_table(y_true, y_prob, fns, n_boot=cfg.N_BOOT, seed=cfg.SEED):
    """All metrics on the SAME resamples — cheaper and internally consistent."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true); y_prob = np.asarray(y_prob)
    pos, neg = np.where(y_true == 1)[0], np.where(y_true == 0)[0]
    draws = {m: [] for m in fns}
    for _ in range(n_boot):
        i = np.concatenate([rng.choice(pos, len(pos), True),
                            rng.choice(neg, len(neg), True)])
        for m, fn in fns.items():
            try:
                v = fn(y_true[i], y_prob[i])
                if np.isfinite(v):
                    draws[m].append(v)
            except Exception:
                pass
    out = {}
    for m, fn in fns.items():
        try:
            pt = fn(y_true, y_prob)
        except Exception:
            pt = np.nan
        lo, hi = (np.percentile(draws[m], [2.5, 97.5]) if draws[m] else (np.nan, np.nan))
        out[m] = f"{pt:.3f} ({lo:.3f}-{hi:.3f})"
    return out


def net_benefit(yt, p, t):
    pred = np.asarray(p) >= t
    return float(((pred & (yt == 1)).sum() - (pred & (yt == 0)).sum() * t / (1 - t)) / len(yt))


def boot_auc(yv, p, n=cfg.H1_BOOT, seed=cfg.SEED):
    return boot_ci(yv, p, roc_auc_score, n_boot=n, seed=seed)


def boot_delta(yv, pa, pb, n=cfg.H1_BOOT, seed=cfg.SEED):
    """Paired stratified bootstrap of AUC(pa) - AUC(pb): (lo, hi, se)."""
    rng = np.random.default_rng(seed); yv = np.asarray(yv)
    pos, neg = np.where(yv == 1)[0], np.where(yv == 0)[0]
    d = np.empty(n)
    for b in range(n):
        i = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        d[b] = roc_auc_score(yv[i], pa[i]) - roc_auc_score(yv[i], pb[i])
    return np.percentile(d, 2.5), np.percentile(d, 97.5), d.std(ddof=1)


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6); return np.log(p / (1 - p))


def lrt_added(yv, base, extra):
    """Likelihood-ratio test (1 df) for adding one covariate to an unpenalised logistic model."""
    Z0 = StandardScaler().fit_transform(np.atleast_2d(base.T).T if base.ndim == 1 else base)
    Z1 = np.c_[Z0, StandardScaler().fit_transform(extra.reshape(-1, 1))]
    ll = []
    for Z in (Z0, Z1):
        m = LogisticRegression(penalty=None, max_iter=10000).fit(Z, yv)
        ll.append(-log_loss(yv, m.predict_proba(Z)[:, 1], normalize=False))
    stat = max(0.0, 2 * (ll[1] - ll[0]))
    return stat, float(_chi2.sf(stat, 1)), float(m.coef_[0, -1])
