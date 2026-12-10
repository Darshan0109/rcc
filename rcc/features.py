"""Unsupervised feature filters, feature sets and imputation helpers."""
import numpy as np
from sklearn.impute import SimpleImputer

from rcc import config as cfg
from rcc.state import S


def _corr_filter(Xa, cols, thresh=cfg.CORR_THRESH):
    if Xa.shape[1] < 2:
        return cols, 0
    cm = np.abs(np.corrcoef(Xa.T)); cm = np.nan_to_num(cm)
    upper = np.triu(cm, k=1)
    drop = set()
    for i in range(upper.shape[0]):
        for j in range(i + 1, upper.shape[1]):
            if upper[i, j] > thresh and j not in drop:
                drop.add(j)
    keep = [c for k, c in enumerate(cols) if k not in drop]
    return keep, len(drop)


def nzv_mask(Xa, freq_cut=cfg.NZV_FREQ_CUT, unique_cut=cfg.NZV_UNIQUE_CUT):
    """True where a column is near-zero-variance by the standard rule: the most common
    value is more than freq_cut times as frequent as the second most common, and the
    distinct values are fewer than unique_cut % of samples (or the column is constant).
    Independent of the feature's units, unlike a raw-variance threshold."""
    out = np.zeros(Xa.shape[1], bool)
    for j in range(Xa.shape[1]):
        _, cnt = np.unique(np.round(Xa[:, j], 10), return_counts=True)
        if len(cnt) < 2:
            out[j] = True; continue
        cnt = np.sort(cnt)[::-1]
        out[j] = (cnt[0] / cnt[1] > freq_cut) and (100.0 * len(cnt) / len(Xa) < unique_cut)
    return out


def select_features(X_tr, y_tr=None, report=None, use_cv_filter=None):
    """Fit every filter on X_tr alone. Returns (kept_cols, imputer)."""
    if use_cv_filter is None:
        use_cv_filter = cfg.USE_CV_FILTER
    cols = np.arange(X_tr.shape[1])

    keep = ~np.all(np.isnan(X_tr), axis=0)          # all-NaN
    cols = cols[keep]; Xa = X_tr[:, cols]
    n_nan = int((~keep).sum())

    imputer = SimpleImputer(strategy="median")
    Xa = imputer.fit_transform(Xa)

    keep = ~nzv_mask(Xa)                             # near-zero variance (unit-free rule)
    cols = cols[keep]; Xa = Xa[:, keep]
    n_var = int((~keep).sum())

    means = np.abs(np.mean(Xa, axis=0)); sds = np.std(Xa, axis=0)
    cv = np.where(means > 1e-6, sds / means, sds)    # CV stability
    keep = cv <= cfg.CV_THRESH
    if not use_cv_filter:
        keep[:] = True
    if keep.sum() < cfg.MIN_FEATURES:                    # guard: filter too aggressive
        loosened = np.quantile(cv, 0.5)
        keep = cv <= max(cfg.CV_THRESH, loosened)
        if report is not None:
            report["cv_relaxed_to"] = float(max(cfg.CV_THRESH, loosened))
    cols = cols[keep]; Xa = Xa[:, keep]
    n_cv = int((~keep).sum())

    cols_list, n_corr = _corr_filter(Xa, cols.tolist())
    cols = np.array(cols_list)

    if len(cols) == 0:
        raise RuntimeError(
            "Feature selection removed every feature. Check the CV_THRESH / "
            "VAR_THRESH settings against your feature scales before trusting anything.")

    if report is not None:
        report.update({"all_nan": n_nan, "low_var": n_var,
                       "high_cv": n_cv, "high_corr": n_corr,
                       "retained": len(cols)})
    return cols, imputer


def apply_selection(X, cols, imputer, all_cols_order):
    """Impute with the TRAINING median, then take the selected columns."""
    Xi = X[:, all_cols_order]
    Xi = imputer.transform(Xi)
    idx = {c: k for k, c in enumerate(all_cols_order)}
    return Xi[:, [idx[c] for c in cols]]


def cols_named(pairs):
    want = {(a.lower(), b.lower()) for a, b in pairs}
    out = []
    for i, n in enumerate(S.feature_names_all):
        parts = n.split("__")
        if len(parts) >= 3 and (parts[-2].lower(), parts[-1].lower()) in want:
            if not np.all(np.isnan(S.X_all[:, i])):
                out.append(i)
    return out


def select_within(Xtr, subset):
    """Run the unsupervised filters on one feature group; return original indices."""
    cols, _ = select_features(Xtr[:, subset])
    return np.asarray(subset)[cols]


def h1_sets(Xtr):
    tex = select_within(Xtr, S.TEXTURE_IDX)
    shp = select_within(Xtr, S.SHAPE_IDX)
    return {"Attenuation": S.ATT_IDX, "Texture only": tex,
            "Attenuation + texture": np.r_[S.ATT_IDX, tex],
            "Attenuation + shape": np.r_[S.ATT_IDX, shp],
            "Radiomic set": select_within(Xtr, S.ALL_IDX)}


def impute_ext(cols):
    med = np.nanmedian(S.X_all[:, cols], axis=0)
    Xe = S.Xk[:, cols].copy(); bad = np.isnan(Xe)
    Xe[bad] = np.take(med, np.where(bad)[1]); return Xe


def impute_from(Xtr_full, tr, Xte, cols):
    """impute training rows and test rows with the training medians"""
    med = np.nanmedian(Xtr_full[np.ix_(tr, cols)], axis=0)
    A = Xtr_full[np.ix_(tr, cols)].copy(); B = Xte[:, cols].copy()
    for M in (A, B):
        bad = np.isnan(M); M[bad] = np.take(med, np.where(bad)[1])
    return A, B


def _fill(X, cols):
    M = X[:, cols].astype(float).copy(); med = np.nanmedian(M, axis=0); bad = np.isnan(M)
    M[bad] = np.take(med, np.where(bad)[1]); return M
