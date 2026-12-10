"""Figures."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.pipeline import Pipeline as ImbPipeline
from scipy.stats import mannwhitneyu
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.manifold import TSNE
from sklearn.preprocessing import RobustScaler

try:
    import shap
except ImportError:
    pass

from rcc import config as cfg
from rcc.state import S
from rcc.models import SafeSMOTE


def _save(fig, name):
    fig.savefig(S.OUT / f"{name}.pdf"); fig.savefig(S.OUT / f"{name}.png"); plt.close(fig)


def fig_reduction(rep):
    steps = {"All-NaN": rep["all_nan"], "Near-zero\nvariance": rep["low_var"],
             "High CV\n(unstable)": rep["high_cv"], "High\ncorrelation": rep["high_corr"]}
    fig, ax = plt.subplots(figsize=(8, 4))
    b = ax.bar(steps.keys(), steps.values(), color=cfg.PALETTE[:4], alpha=.85)
    for bar, v in zip(b, steps.values()):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + .3, str(v),
                ha="center", va="bottom", fontweight="bold")
    ax.set_ylabel("Features removed")
    ax.set_title(f"Feature reduction ({len(S.feature_names_all)} extracted "
                 f"-> {rep['retained']} retained)")
    ax.yaxis.grid(True, alpha=.3); _save(fig, "fig_reduction")


def fig_missing(df):
    miss = df.isna()
    if miss.sum().sum() == 0:
        print("[INFO] no missing values — heatmap skipped"); return
    top = miss.sum(0).sort_values(ascending=False)
    top = top[top > 0].head(50).index
    fig, ax = plt.subplots(figsize=(14, 6))
    sns.heatmap(miss[top].T, cmap="Reds", cbar=False,
                xticklabels=False, yticklabels=False, ax=ax)
    ax.set(xlabel="Patients", ylabel="Features with missing values",
           title="Missing value map")
    _save(fig, "fig_missing")


def fig_corr(X, n=25):
    n = min(n, X.shape[1])
    fig, ax = plt.subplots(figsize=(11, 9))
    c = np.corrcoef(X[:, :n].T)
    sns.heatmap(c, mask=np.triu(np.ones_like(c, bool)), cmap="coolwarm", center=0,
                vmin=-1, vmax=1, square=True, ax=ax, cbar_kws={"label": "Pearson r"},
                xticklabels=False, yticklabels=False)
    ax.set_title(f"Feature correlation matrix (first {n} retained features)")
    _save(fig, "fig_correlation")


def fig_distributions(X, y, names, top_n=12):
    st = []
    for i in range(X.shape[1]):
        try:
            u, p = mannwhitneyu(X[y == 1, i], X[y == 0, i], alternative="two-sided")
        except Exception:
            u, p = 0, 1.0
        st.append((i, p))
    st.sort(key=lambda t: t[1])                 # rank by p, not by U
    sel = st[:top_n]
    nc = 4; nr = (top_n + nc - 1)//nc
    fig, axes = plt.subplots(nr, nc, figsize=(nc*3.5, nr*3.5))
    axes = np.array(axes).flatten()
    for k, (i, p) in enumerate(sel):
        ax = axes[k]
        d = pd.DataFrame({"Value": X[:, i],
                          "Class": ["ccRCC" if v == 1 else "Non-ccRCC" for v in y]})
        sns.boxplot(data=d, x="Class", y="Value", palette=["#2C6FAC", "#E05C2A"],
                    width=.5, linewidth=1.2, ax=ax,
                    flierprops=dict(marker="o", ms=3, alpha=.5))
        ax.set_title(names[i].split("__")[-1], fontsize=9); ax.set_xlabel("")
        sig = "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else "ns"
        ax.text(.98, .95, sig, transform=ax.transAxes, ha="right", va="top", color="red")
    for k in range(len(sel), len(axes)): axes[k].axis("off")
    fig.suptitle("Top discriminative features — ccRCC vs non-ccRCC\n"
                 "(* p<0.05, ** p<0.01, *** p<0.001, Mann-Whitney U)", y=1.01)
    plt.tight_layout(); _save(fig, "fig_distributions")
    n_sig = sum(1 for _, p in st if p < .05)
    print(f"[STATS] {n_sig}/{X.shape[1]} features significant at p<0.05")


def fig_roc(roc_store):
    fig, ax = plt.subplots(figsize=(7, 6))
    for i, (n, folds) in enumerate(roc_store.items()):
        g = np.linspace(0, 1, 200)
        t = [np.interp(g, f, tp) for f, tp, _ in folds]
        a = [x for _, _, x in folds]
        m, s = np.mean(t, 0), np.std(t, 0)
        ax.plot(g, m, color=cfg.PALETTE[i % 9], lw=2,
                label=f"{n} ({np.mean(a):.3f}\u00b1{np.std(a, ddof=1):.3f})")
        ax.fill_between(g, np.clip(m-s, 0, 1), np.clip(m+s, 0, 1),
                        alpha=.10, color=cfg.PALETTE[i % 9])
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Chance")
    ax.set(xlabel="1 - Specificity (FPR)", ylabel="Sensitivity (TPR)",
           title="ROC curves, 50 partitions (5-fold CV x 10 repeats), mean \u00b1 1 SD")
    ax.legend(loc="lower right", fontsize=7.5); _save(fig, "fig_roc")


def fig_pr(pr_store, y):
    fig, ax = plt.subplots(figsize=(7, 6))
    for i, (n, folds) in enumerate(pr_store.items()):
        g = np.linspace(0, 1, 200)
        p = [np.interp(g, r[::-1], pr[::-1]) for r, pr, _ in folds]
        a = [x for _, _, x in folds]
        m, s = np.mean(p, 0), np.std(p, 0)
        ax.plot(g, m, color=cfg.PALETTE[i % 9], lw=2, label=f"{n} (AP={np.mean(a):.3f})")
        ax.fill_between(g, np.clip(m-s, 0, 1), np.clip(m+s, 0, 1),
                        alpha=.10, color=cfg.PALETTE[i % 9])
    ax.axhline(y.mean(), color="gray", ls="--", lw=1.5,
               label=f"Prevalence ({y.mean():.2f})")
    ax.set(xlabel="Recall", ylabel="Precision",
           title="Precision-recall curves — 5-fold CV")
    ax.legend(fontsize=8); _save(fig, "fig_pr")


def fig_cms(cm_store):
    n = len(cm_store); c = min(3, n); r = (n + c - 1)//c
    fig, axes = plt.subplots(r, c, figsize=(c*4, r*3.8)); axes = np.array(axes).flatten()
    for i, (name, cm) in enumerate(cm_store.items()):
        cmn = cm / cm.sum(1, keepdims=True)
        annot = np.array([[f"{cm[a,b]}\n({cmn[a,b]:.0%})" for b in range(2)]
                          for a in range(2)])
        sns.heatmap(cmn, annot=annot, fmt="", cmap="Blues", ax=axes[i], cbar=False,
                    xticklabels=["Non-ccRCC", "ccRCC"],
                    yticklabels=["Non-ccRCC", "ccRCC"],
                    linewidths=.5, linecolor="white", annot_kws={"size": 10})
        axes[i].set(title=name, xlabel="Predicted", ylabel="True")
    for i in range(len(cm_store), len(axes)): axes[i].axis("off")
    fig.suptitle(f"Confusion matrices — pooled out-of-fold, threshold {cfg.THRESHOLD}",
                 y=1.01)
    plt.tight_layout(); _save(fig, "fig_confusion")


def fig_boxplots(results):
    rows = [{"Model": n, "AUC-ROC": m["AUC-ROC"], "F1": m["F1-Score"],
             "MCC": m["MCC"], "Specificity": m["Specificity"]}
            for n, fs in results.items() for m in fs]
    d = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 4, figsize=(16, 5))
    for ax, met in zip(axes, ["AUC-ROC", "F1", "MCC", "Specificity"]):
        order = d.groupby("Model")[met].median().sort_values(ascending=False).index.tolist()
        sns.boxplot(data=d, x="Model", y=met, order=order,
                    palette=cfg.PALETTE[:len(order)], width=.5, ax=ax)
        sns.stripplot(data=d, x="Model", y=met, order=order,
                      color="black", size=4, alpha=.5, ax=ax)
        ax.set_xticklabels(order, rotation=35, ha="right", fontsize=8)
        ax.set_title(met); ax.yaxis.grid(True, alpha=.35)
    fig.suptitle("Performance distribution — 5-fold CV", y=1.02)
    plt.tight_layout(); _save(fig, "fig_boxplots")


def fig_calibration(prob_store):
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Perfect calibration")
    for i, (n, s) in enumerate(prob_store.items()):
        try:
            pt, pp = calibration_curve(np.array(s["y_true"]), np.array(s["y_prob"]),
                                       n_bins=8)
            ax.plot(pp, pt, color=cfg.PALETTE[i % 9], lw=2, marker="o", ms=4, label=n)
        except Exception:
            pass
    ax.set(xlabel="Mean predicted probability", ylabel="Fraction of positives",
           title="Calibration curves")
    ax.legend(fontsize=8); _save(fig, "fig_calibration")


def fig_dca(prob_store, y):
    th = np.linspace(.01, .99, 99); n = len(y); prev = y.mean()
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(th, [prev - (1-prev)*t/(1-t+1e-9) for t in th], "k--", lw=1.5,
            label="Treat all (manage every tumour as ccRCC)")
    ax.axhline(0, color="gray", lw=1, ls=":", label="Treat none")
    for i, (name, s) in enumerate(prob_store.items()):
        yt, yp = np.array(s["y_true"]), np.array(s["y_prob"])
        nb = []
        for t in th:
            p = (yp >= t).astype(int)
            tp = ((p == 1) & (yt == 1)).sum(); fp = ((p == 1) & (yt == 0)).sum()
            nb.append(tp/n - fp/n * (t/(1-t+1e-9)))
        ax.plot(th, nb, color=cfg.PALETTE[i % 9], lw=2, label=name)
    ax.axvline(prev, color="crimson", ls="-.", lw=1,
               label=f"Prevalence ({prev:.2f})")
    ax.set(xlabel="Threshold probability", ylabel="Net benefit",
           title="Decision curve analysis", xlim=(0, 1), ylim=(-.05, prev + .15))
    ax.legend(fontsize=8); _save(fig, "fig_dca")


def fig_importance(X, y, names, top_n=20):
    pipe = ImbPipeline([("scaler", RobustScaler()),
                        ("smote", SafeSMOTE(random_state=cfg.SEED)),
                        ("rf", RandomForestClassifier(n_estimators=500,
                               class_weight="balanced", random_state=cfg.SEED, n_jobs=-1))])
    pipe.fit(X, y)
    imp = pipe.named_steps["rf"].feature_importances_
    idx = np.argsort(imp)[::-1][:top_n]
    perm = permutation_importance(pipe, X, y, n_repeats=10, scoring="roc_auc",
                                  random_state=cfg.SEED, n_jobs=-1).importances_mean
    pidx = np.argsort(perm)[::-1][:top_n]
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    axes[0].barh(range(top_n), imp[idx][::-1], color="#2C6FAC", alpha=.8)
    axes[0].set_yticks(range(top_n))
    axes[0].set_yticklabels([names[i].split("__")[-1] for i in idx][::-1], fontsize=8)
    axes[0].set(xlabel="MDI importance", title="RF feature importance (MDI)")
    axes[1].barh(range(top_n), perm[pidx][::-1], color="#E05C2A", alpha=.8)
    axes[1].set_yticks(range(top_n))
    axes[1].set_yticklabels([names[i].split("__")[-1] for i in pidx][::-1], fontsize=8)
    axes[1].set(xlabel="AUC drop (permutation)", title="Permutation importance")
    for a in axes: a.xaxis.grid(True, alpha=.4)
    plt.tight_layout(); _save(fig, "fig_importance")


def fig_shap(X, y, names):
    if not cfg.HAS_SHAP:
        print("[SKIP] shap not installed"); return
    pipe = ImbPipeline([("scaler", RobustScaler()),
                        ("smote", SafeSMOTE(random_state=cfg.SEED)),
                        ("rf", RandomForestClassifier(n_estimators=200, max_depth=6,
                               class_weight="balanced", random_state=cfg.SEED, n_jobs=-1))])
    pipe.fit(X, y)
    Xs = pipe.named_steps["scaler"].transform(X)
    short = [n.split("__")[-1] for n in names]
    try:
        sv = shap.TreeExplainer(pipe.named_steps["rf"]).shap_values(Xs)
        for cls, lab in [(1, "ccRCC"), (0, "non-ccRCC")]:
            v = sv[cls] if isinstance(sv, list) else (
                sv[:, :, cls] if getattr(sv, "ndim", 2) == 3 else sv)
            fig, ax = plt.subplots(figsize=(9, 8)); plt.sca(ax)
            shap.summary_plot(v, Xs, feature_names=short, show=False,
                              max_display=20, plot_size=None)
            ax.set_title(f"SHAP summary — Random Forest ({lab} class)", pad=8)
            plt.tight_layout(); _save(fig, f"fig_shap_{lab}")
        print("[FIG] SHAP saved for both classes")
    except Exception as e:
        print(f"[WARN] SHAP failed: {e}")


def fig_tsne(X, y):
    Xs = RobustScaler().fit_transform(X)
    try:
        ts = TSNE(n_components=2, perplexity=min(30, max(5, len(y)//3)),
                  max_iter=1200, random_state=cfg.SEED, init="pca")
    except TypeError:
        ts = TSNE(n_components=2, perplexity=min(30, max(5, len(y)//3)),
                  n_iter=1200, random_state=cfg.SEED, init="pca")
    X2 = ts.fit_transform(Xs)
    fig, ax = plt.subplots(figsize=(6, 5))
    for lbl, col, nm in [(1, "#2C6FAC", "ccRCC"), (0, "#E05C2A", "Non-ccRCC")]:
        m = y == lbl
        ax.scatter(X2[m, 0], X2[m, 1], c=col, s=60, alpha=.75,
                   edgecolors="white", linewidths=.4, label=nm)
    ax.set(title="t-SNE — radiomic feature space", xlabel="t-SNE 1", ylabel="t-SNE 2")
    ax.legend(); _save(fig, "fig_tsne")
