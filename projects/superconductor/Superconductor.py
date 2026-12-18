"""
Superconductor.py -- Unsupervised structure in the UCI Superconductivity dataset.

Dataset: 21,263 superconductors, 81 numerical features computed from chemical
composition (UCI ML Repository, id 464). Target: critical temperature Tc.

Pipeline. The ML stages see ONLY the 81 standardized features:
  1. StandardScaler on the 81 features.
  2. PCA: variance spectrum, then a 2-component projection and loadings.
  3. K-means on the 81-dimensional standardized data for K = 2..6, scored
     with inertia and silhouette (silhouette on a random 5000-material sample).

Tc is used ONLY afterward, to evaluate the structure:
  - compare Tc across clusters,
  - ask whether materials close in feature space have similar Tc (kNN
    regression with grouped cross-validation, so duplicate feature rows never
    straddle a train/test split).
Chemical formulas (unique_m.csv) are used only to interpret clusters.

Checks added for the write-up:
  - Choice of K: cluster stability across random seeds, and how well the best
    cluster for each K recovers the cuprates (compounds with Cu and O, a label
    taken from the formulas and never given to the clustering).
  - Skewed features: the whole clustering is repeated after a Yeo-Johnson power
    transform, which removes most of the skew, and compared with the original.

Writes PNG figures to figures/ and a text report to figures/summary.txt.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import kruskal, mannwhitneyu
from sklearn.preprocessing import StandardScaler, PowerTransformer
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score, r2_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import GroupKFold

TRAIN_PATH = "data/train.csv"
FORMULA_PATH = "data/unique_m.csv"
FIG_DIR = "figures"
TARGET = "critical_temp"
K_RANGE = range(2, 7)              # spec: test K = 2..6
STABILITY_SEEDS = (1, 2, 3, 4, 5)  # extra K-means seeds for the stability check
CHOSEN_K = 3                       # see report: silhouette best at K=2, but K=3 is
                                   # the smallest K with a chemically interpretable split
RANDOM_STATE = 0
N_SCATTER = 8000                   # subsample for scatter plots
N_SILHOUETTE = 5000                # subsample for silhouette (O(n^2) otherwise)
KNN_NEIGHBORS = 20
TC_LIQUID_N2 = 77.0                # K, liquid-nitrogen boiling point

OKABE_ITO = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9",
             "#D55E00", "#F0E442", "#999999"]

sns.set_theme(style="ticks", context="paper", font_scale=1.15)
plt.rcParams.update({
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "savefig.dpi": 200,
})

REPORT = []


def log(msg=""):
    print(msg)
    REPORT.append(str(msg))


def save(fig, name):
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    log(f"  wrote {path}")


def log_tc(tc):
    """log10 of Tc with a floor so the smallest values stay finite."""
    return np.log10(np.maximum(tc, 1e-3))


def eta_squared(values, groups):
    """Fraction of variance in `values` explained by group membership."""
    values = np.asarray(values, float)
    grand = values.mean()
    ss_total = np.sum((values - grand) ** 2)
    ss_between = 0.0
    for g in np.unique(groups):
        v = values[groups == g]
        ss_between += len(v) * (v.mean() - grand) ** 2
    return ss_between / ss_total


# ----------------------------------------------------------------------------
# Stage 0: load and explore
# ----------------------------------------------------------------------------
def load():
    df = pd.read_csv(TRAIN_PATH)
    formulas = pd.read_csv(FORMULA_PATH)
    assert np.allclose(df[TARGET].values, formulas[TARGET].values), "row alignment"
    X = df.drop(columns=[TARGET])          # the 81 features ONLY
    tc = df[TARGET].values
    return df, X, tc, formulas


def explore(df, X, tc):
    log("[Data inspection]")
    log(f"  rows: {len(X)}   feature columns: {X.shape[1]}   "
        f"missing values: {int(df.isna().sum().sum())}")

    full_dup = int(df.duplicated().sum())
    feat_dup = int(X.duplicated().sum())
    log(f"  exact duplicate rows (features + Tc):   {full_dup}")
    log(f"  duplicate feature vectors (Tc ignored): {feat_dup}")

    # Feature-identical groups with conflicting Tc are a data-quality issue.
    grp = X.groupby(list(X.columns)).ngroup()
    n_conflict = int((df.groupby(grp)[TARGET].nunique() > 1).sum())
    log(f"  feature-identical groups with differing Tc: {n_conflict}")

    log(f"  Tc (K): min {tc.min():.3g}, 25% {np.percentile(tc, 25):.3g}, "
        f"median {np.median(tc):.3g}, mean {tc.mean():.3g}, "
        f"75% {np.percentile(tc, 75):.3g}, max {tc.max():.3g}")
    log(f"  Tc > 77 K (liquid N2): {np.mean(tc > TC_LIQUID_N2) * 100:.1f}%   "
        f"Tc < 1 K: {np.mean(tc < 1) * 100:.1f}%")
    log(f"  Tc below the 1e-3 K floor used for log10 Tc: {int(np.sum(tc < 1e-3))} materials")

    # Outliers: values beyond the 1.5 x IQR fences, per feature.
    q1, q3 = X.quantile(0.25), X.quantile(0.75)
    iqr = q3 - q1
    out_frac = ((X < q1 - 1.5 * iqr) | (X > q3 + 1.5 * iqr)).mean()
    log(f"  features with >5% IQR-outliers: {int(np.sum(out_frac > 0.05))} of {X.shape[1]}; "
        f"median outlier fraction {out_frac.median() * 100:.1f}%, "
        f"max {out_frac.max() * 100:.1f}% ({out_frac.idxmax()})")

    skew = X.skew()
    log(f"  features with |skew| > 2: {int(np.sum(np.abs(skew) > 2))} of {X.shape[1]}")
    summary = X.describe().T[["mean", "std", "min", "max"]]
    summary["skew"] = skew
    summary["iqr_outlier_frac"] = out_frac
    summary.to_csv(os.path.join(FIG_DIR, "feature_summary.csv"))

    # Figure 0: Tc histograms, linear and log scale.
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    sns.histplot(tc, bins=80, ax=axes[0], color=OKABE_ITO[0], edgecolor="none")
    axes[0].axvline(TC_LIQUID_N2, color=OKABE_ITO[5], ls="--", lw=1.3,
                    label="77 K (liquid $N_2$)")
    axes[0].set_xlabel(r"Critical temperature $T_c$ (K)")
    axes[0].set_ylabel("Number of materials")
    axes[0].legend(frameon=False)
    sns.histplot(log_tc(tc), bins=80, ax=axes[1], color=OKABE_ITO[0], edgecolor="none")
    axes[1].axvline(np.log10(TC_LIQUID_N2), color=OKABE_ITO[5], ls="--", lw=1.3)
    axes[1].set_xlabel(r"$\log_{10} T_c$ (K)")
    axes[1].set_ylabel("Number of materials")
    fig.suptitle(f"Critical temperature distribution (n = {len(tc):,})", y=1.02)
    fig.tight_layout()
    save(fig, "fig0_tc_histogram.png")


# ----------------------------------------------------------------------------
# Stage 1: standardize + PCA
# ----------------------------------------------------------------------------
def pca_analysis(Xs, feature_names):
    log("\n[PCA on 81 standardized features]")
    pca_full = PCA(n_components=30, svd_solver="full").fit(Xs)
    ratio = pca_full.explained_variance_ratio_
    cum = np.cumsum(ratio)
    log(f"  explained variance ratio: PC1 {ratio[0]:.4f}, PC2 {ratio[1]:.4f}, "
        f"PC3 {ratio[2]:.4f}")
    log(f"  PC1 + PC2 cumulative: {cum[1]:.4f}")
    log(f"  components needed for 90%: {int(np.searchsorted(cum, 0.90) + 1)}, "
        f"for 95%: {int(np.searchsorted(cum, 0.95) + 1)}")

    # Figure: variance spectrum with cumulative curve.
    n = np.arange(1, 21)
    fig, ax = plt.subplots(figsize=(6.6, 4.3))
    ax.bar(n, ratio[:20], color=OKABE_ITO[0], width=0.7, label="per component")
    ax.plot(n, cum[:20], "o-", color=OKABE_ITO[1], ms=4, lw=1.5, label="cumulative")
    ax.axhline(0.90, color="#999999", ls=":", lw=1)
    ax.set_xticks(n)
    ax.set_xlabel("Principal component")
    ax.set_ylabel("Explained variance ratio")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, loc="center right")
    ax.set_title("PCA explained variance (81 standardized features)")
    save(fig, "fig1_explained_variance.png")

    pca2 = PCA(n_components=2, svd_solver="full")
    Z = pca2.fit_transform(Xs)
    log(f"  2-component projection keeps {pca2.explained_variance_ratio_.sum():.4f} of variance")

    # Figure: loadings for PC1 and PC2.
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    for ax, pc in zip(axes, (0, 1)):
        load = pd.Series(pca2.components_[pc], index=feature_names)
        top = load.reindex(load.abs().sort_values(ascending=False).index[:12])
        colors = [OKABE_ITO[2] if v > 0 else OKABE_ITO[5] for v in top.values]
        ax.barh(range(len(top)), top.values, color=colors)
        ax.set_yticks(range(len(top)))
        ax.set_yticklabels(top.index, fontsize=9)
        ax.invert_yaxis()
        ax.axvline(0, color="black", lw=0.8)
        ax.set_xlabel("Loading (eigenvector component)")
        ax.set_title(f"PC{pc + 1}: top 12 features by |loading| "
                     f"({pca2.explained_variance_ratio_[pc] * 100:.1f}% variance)")
    fig.tight_layout()
    save(fig, "fig6_pc_loadings.png")

    log("  PC1 top loadings:")
    for name, v in pd.Series(pca2.components_[0], index=feature_names).loc[
            lambda s: s.abs().sort_values(ascending=False).index[:6]].items():
        log(f"    {name:32s} {v:+.3f}")
    log("  PC2 top loadings:")
    for name, v in pd.Series(pca2.components_[1], index=feature_names).loc[
            lambda s: s.abs().sort_values(ascending=False).index[:6]].items():
        log(f"    {name:32s} {v:+.3f}")
    return pca2, Z


def fig_pca_by_tc(Z, tc):
    idx = np.random.default_rng(0).choice(len(Z), size=min(N_SCATTER, len(Z)), replace=False)
    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    sc = ax.scatter(Z[idx, 0], Z[idx, 1], c=log_tc(tc[idx]), cmap="viridis",
                    s=5, alpha=0.6, linewidths=0)
    cb = fig.colorbar(sc, ax=ax)
    cb.set_label(r"$\log_{10} T_c$ (K)")
    ax.set_xlabel("PC 1")
    ax.set_ylabel("PC 2")
    ax.set_title(r"PCA of standardized features, coloured by $T_c$ (not an input)")
    save(fig, "fig2_pca_by_tc.png")


# ----------------------------------------------------------------------------
# Stage 2: K-means over K = 2..6
# ----------------------------------------------------------------------------
def kmeans_sweep(Xs, tc):
    log("\n[K-means on 81 standardized features, K = 2..6]")
    rng = np.random.default_rng(RANDOM_STATE)
    sil_idx = rng.choice(len(Xs), size=min(N_SILHOUETTE, len(Xs)), replace=False)
    results = {}
    log(f"  {'K':>3} {'inertia':>14} {'silhouette':>11}  eta^2(log10 Tc)")
    for k in K_RANGE:
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(Xs)
        sil = silhouette_score(Xs[sil_idx], km.labels_[sil_idx])
        eta2 = eta_squared(log_tc(tc), km.labels_)
        results[k] = dict(labels=km.labels_, inertia=km.inertia_, sil=sil, eta2=eta2)
        log(f"  {k:3d} {km.inertia_:14.1f} {sil:11.4f}  {eta2:.4f}")
    best = max(results, key=lambda k: results[k]["sil"])
    log(f"  best silhouette in K=2..6: K={best}  (chosen for analysis: K={CHOSEN_K})")

    ks = list(K_RANGE)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.0))
    axes[0].plot(ks, [results[k]["inertia"] for k in ks], "o-", color=OKABE_ITO[0])
    axes[0].set_ylabel("Inertia (within-cluster sum of squares)")
    axes[0].set_title("Elbow method")
    axes[1].plot(ks, [results[k]["sil"] for k in ks], "o-", color=OKABE_ITO[2])
    axes[1].axvline(CHOSEN_K, color="#999999", ls=":", lw=1.2)
    axes[1].set_ylabel("Silhouette score")
    axes[1].set_title(f"Silhouette (sample n = {len(sil_idx):,})")
    axes[2].plot(ks, [results[k]["eta2"] for k in ks], "o-", color=OKABE_ITO[1])
    axes[2].axvline(CHOSEN_K, color="#999999", ls=":", lw=1.2)
    axes[2].set_ylabel(r"$\eta^2$ of $\log_{10} T_c$ explained by cluster")
    axes[2].set_title(r"Evaluation only: cluster vs $T_c$")
    for ax in axes:
        ax.set_xlabel("K")
        ax.set_xticks(ks)
    fig.tight_layout()
    save(fig, "fig3_kmeans_evaluation.png")
    return results


def fig_clusters(Z, results):
    idx = np.random.default_rng(0).choice(len(Z), size=min(N_SCATTER, len(Z)), replace=False)
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.6), sharex=True, sharey=True)
    for ax, k in zip(axes.ravel(), K_RANGE):
        labels = results[k]["labels"]
        for c in range(k):
            sel = idx[labels[idx] == c]
            ax.scatter(Z[sel, 0], Z[sel, 1], s=4, alpha=0.6, linewidths=0,
                       color=OKABE_ITO[c], label=f"cluster {c}")
        ax.set_title(f"K-means, K = {k}")
        ax.legend(frameon=False, markerscale=2.5, fontsize=8, loc="best")
    for ax in axes.ravel()[len(K_RANGE):]:
        ax.set_visible(False)
    for ax in axes[1]:
        ax.set_xlabel("PC 1")
    for ax in axes[:, 0]:
        ax.set_ylabel("PC 2")
    fig.suptitle("K-means clusters (fit on 81 features) shown in PCA space", y=1.0)
    fig.tight_layout()
    save(fig, "fig4_clusters_in_pca_all_K.png")

    # Main figure: the chosen K.
    labels = results[CHOSEN_K]["labels"]
    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    for c in range(CHOSEN_K):
        sel = idx[labels[idx] == c]
        ax.scatter(Z[sel, 0], Z[sel, 1], s=5, alpha=0.6, linewidths=0,
                   color=OKABE_ITO[c], label=f"cluster {c}")
    ax.set_xlabel("PC 1")
    ax.set_ylabel("PC 2")
    ax.set_title(f"K-means, K = {CHOSEN_K}, in PCA space")
    ax.legend(frameon=False, markerscale=2.5)
    save(fig, f"fig5_clusters_K{CHOSEN_K}_in_pca.png")


def tc_by_cluster(tc, labels, k, formulas):
    log(f"\n[Tc by cluster, K = {k}]  (Tc used only here)")
    log(f"  {'cluster':>7} {'n':>6} {'median Tc':>10} {'mean Tc':>9} {'%>77K':>7}")
    groups = []
    for c in range(k):
        t = tc[labels == c]
        groups.append(log_tc(t))
        log(f"  {c:7d} {len(t):6d} {np.median(t):10.2f} {t.mean():9.2f} "
            f"{np.mean(t > TC_LIQUID_N2) * 100:7.1f}")
    H, p = kruskal(*groups)
    log(f"  Kruskal-Wallis on log10 Tc: H = {H:.1f}, p = {p:.2e}")
    log(f"  eta^2 (log10 Tc explained by cluster): {eta_squared(log_tc(tc), labels):.4f}")

    # Pairwise Mann-Whitney with Holm correction.
    pairs = [(a, b) for a in range(k) for b in range(a + 1, k)]
    pvals = [mannwhitneyu(groups[a], groups[b], alternative="two-sided").pvalue
             for a, b in pairs]
    order = np.argsort(pvals)
    m = len(pvals)
    holm = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        holm[i] = min(running, 1.0)
    log("  pairwise Mann-Whitney (Holm-adjusted p):")
    for (a, b), hp in zip(pairs, holm):
        log(f"    cluster {a} vs {b}: p_adj = {hp:.2e}")

    df = pd.DataFrame({"cluster": labels.astype(str), "log10_Tc": log_tc(tc)})
    fig, ax = plt.subplots(figsize=(7.0, 4.8))
    palette = {str(c): OKABE_ITO[c] for c in range(k)}
    sns.boxplot(data=df, x="cluster", y="log10_Tc", hue="cluster", palette=palette,
                order=[str(c) for c in range(k)], ax=ax, width=0.55,
                showfliers=False, legend=False)
    ax.axhline(np.log10(TC_LIQUID_N2), color=OKABE_ITO[5], ls="--", lw=1.3,
               label=r"77 K (liquid $N_2$)")
    ax.set_xlabel("K-means cluster")
    ax.set_ylabel(r"$\log_{10} T_c$ (K)")
    ax.set_title(f"Critical temperature by cluster, K = {k}")
    ax.legend(frameon=False, loc="lower right")
    save(fig, f"fig7_tc_boxplot_K{k}.png")


def composition_profile(labels, k, formulas):
    """Chemistry of each cluster (interpretation only)."""
    elements = list(formulas.columns[:86])     # H..Rn element fractions
    present = formulas[elements].values > 0
    overall = present.mean(axis=0)
    log(f"\n[Composition by cluster, K = {k}]  (formulas used only here)")
    for c in range(k):
        mask = labels == c
        rate = present[mask].mean(axis=0)
        ok = np.where(present[mask].sum(axis=0) >= 50)[0]
        top = ok[np.argsort(-(rate[ok] / overall[ok]))[:6]]
        enriched = ", ".join(f"{elements[i]} {rate[i] * 100:.0f}% (all {overall[i] * 100:.0f}%)"
                             for i in top)
        cu_o = np.mean((formulas["Cu"].values > 0)[mask] & (formulas["O"].values > 0)[mask])
        log(f"  cluster {c} (n={mask.sum():,}): Cu+O present {cu_o * 100:.1f}%")
        log(f"    enriched elements: {enriched}")


# ----------------------------------------------------------------------------
# Robustness and similarity tests
# ----------------------------------------------------------------------------
def duplicate_sensitivity(X, Xs, labels_full):
    """Refit K-means after removing duplicate feature vectors."""
    log("\n[Duplicate sensitivity]")
    keep = ~X.duplicated().values
    km = KMeans(n_clusters=CHOSEN_K, n_init=10, random_state=RANDOM_STATE).fit(Xs[keep])
    ari = adjusted_rand_score(labels_full[keep], km.labels_)
    log(f"  unique feature vectors: {keep.sum():,} (of {len(X):,})")
    log(f"  K={CHOSEN_K} on unique rows vs K={CHOSEN_K} on all rows: ARI = {ari:.3f}")


def similarity_test(X, Xs, tc, Z):
    """Do materials close in feature space have similar Tc?

    kNN regression of log10 Tc, scored with grouped 5-fold CV so that identical
    feature vectors always land in the same fold. Tc is only the target here.
    """
    log("\n[Similarity test: does feature-space proximity predict Tc?]")
    groups = X.groupby(list(X.columns)).ngroup().values
    y = log_tc(tc)
    cv = GroupKFold(n_splits=5)
    feature_sets = {
        f"PCA, 2 components (PC1, PC2)": Z,
        f"PCA, 12 components (90% variance)": PCA(n_components=12, svd_solver="full").fit_transform(Xs),
        "All 81 standardized features": Xs,
    }
    results = {}
    for name, F in feature_sets.items():
        pred = np.empty_like(y)
        for tr, te in cv.split(F, y, groups):
            knn = KNeighborsRegressor(n_neighbors=KNN_NEIGHBORS, weights="distance")
            knn.fit(F[tr], y[tr])
            pred[te] = knn.predict(F[te])
        r2 = r2_score(y, pred)
        results[name] = r2
        log(f"  kNN (k={KNN_NEIGHBORS}) R^2 on log10 Tc, {name}: {r2:.3f}")
    log("  (R^2 = 0 corresponds to predicting the mean; higher means feature space predicts Tc)")

    # Centroid comparison of high- and low-Tc materials in PCA space.
    hi = tc > TC_LIQUID_N2
    lo = tc < 10
    log(f"  PCA centroid, Tc > 77 K (n={hi.sum():,}): PC1 {Z[hi, 0].mean():+.2f}, PC2 {Z[hi, 1].mean():+.2f}")
    log(f"  PCA centroid, Tc < 10 K (n={lo.sum():,}): PC1 {Z[lo, 0].mean():+.2f}, PC2 {Z[lo, 1].mean():+.2f}")
    log(f"  Pearson corr(PC1, log10 Tc) = {np.corrcoef(Z[:, 0], y)[0, 1]:+.3f}")

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    names = [n.replace("PCA, ", "PCA ") for n in results]
    vals = list(results.values())
    ax.barh(range(len(vals)), vals, color=[OKABE_ITO[0], OKABE_ITO[2], OKABE_ITO[7]])
    ax.set_yticks(range(len(vals)))
    ax.set_yticklabels(names, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel(r"Grouped 5-fold CV $R^2$ predicting $\log_{10} T_c$")
    ax.set_xlim(0, max(vals) * 1.15)
    ax.set_title("Does feature-space proximity predict Tc?")
    for i, v in enumerate(vals):
        ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=9)
    save(fig, "fig8_knn_similarity.png")



# ----------------------------------------------------------------------------
# Choice of K and robustness to skewed features
# ----------------------------------------------------------------------------
def cuprate_mask(formulas):
    """Evaluation-only physics label: compounds containing both copper and oxygen.
    This is the cuprate family (YBCO, BSCCO, ...), where all superconductors above 77 K at
    ambient pressure were found. It comes from the formulas and is never given to the clustering."""
    return (formulas["Cu"].values > 0) & (formulas["O"].values > 0)


def best_cluster_for(labels, mask):
    """The single cluster that best matches a boolean label: (cluster, precision, recall, F1)."""
    best = (None, 0.0, 0.0, 0.0)
    for c in np.unique(labels):
        in_c = labels == c
        tp = np.sum(in_c & mask)
        if tp == 0:
            continue
        prec, rec = tp / in_c.sum(), tp / mask.sum()
        f1 = 2 * prec * rec / (prec + rec)
        if f1 > best[3]:
            best = (int(c), prec, rec, f1)
    return best


def k_choice(Xs, results, cuprate, tc):
    """Is K = 3 a real choice or cherry-picking? For each K: silhouette (from the sweep), stability of the
    partition across random seeds (adjusted Rand index), and how cleanly one cluster isolates the cuprates."""
    log("\n[Choice of K: stability and cuprate recovery]  (Cu+O label used only here)")
    log(f"  cuprates (Cu and O in the formula): {cuprate.sum():,} of {len(cuprate):,} "
        f"({cuprate.mean() * 100:.1f}%)")
    hot = tc > TC_LIQUID_N2
    log(f"  materials above 77 K that are cuprates: {np.mean(cuprate[hot]) * 100:.1f}% "
        f"({np.sum(cuprate & hot):,} of {hot.sum():,}); median Tc cuprates {np.median(tc[cuprate]):.1f} K, "
        f"others {np.median(tc[~cuprate]):.1f} K")
    log(f"  {'K':>3} {'silhouette':>11} {'stability ARI':>14} {'cuprate cluster':>16} "
        f"{'precision':>10} {'recall':>7} {'F1':>6}")
    rows = {}
    for k in K_RANGE:
        ref = results[k]["labels"]
        aris = [adjusted_rand_score(ref, KMeans(n_clusters=k, n_init=10, random_state=s).fit(Xs).labels_)
                for s in STABILITY_SEEDS]
        c, prec, rec, f1 = best_cluster_for(ref, cuprate)
        rows[k] = dict(stab=np.mean(aris), stab_min=np.min(aris), f1=f1, prec=prec, rec=rec)
        log(f"  {k:3d} {results[k]['sil']:11.4f} {np.mean(aris):9.3f} (min {np.min(aris):.3f}) "
            f"{c:>8d} {prec:10.3f} {rec:7.3f} {f1:6.3f}")

    # What K = 2 splits, so the step from K = 2 to K = 3 can be described
    lab2 = results[2]["labels"]
    log("  K = 2 clusters:")
    for c in range(2):
        m = lab2 == c
        log(f"    cluster {c}: n = {m.sum():,}, cuprates {np.mean(cuprate[m]) * 100:.1f}%, "
            f"median Tc {np.median(tc[m]):.1f} K")

    ks = list(K_RANGE)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    axes[0].plot(ks, [rows[k]["stab"] for k in ks], "o-", color=OKABE_ITO[0], label="mean")
    axes[0].plot(ks, [rows[k]["stab_min"] for k in ks], "o--", color=OKABE_ITO[4], label="worst seed")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("ARI vs the reported clustering")
    axes[0].set_title(f"Stability across {len(STABILITY_SEEDS)} random seeds")
    axes[0].legend(frameon=False, loc="lower left")
    axes[1].plot(ks, [rows[k]["prec"] for k in ks], "o-", color=OKABE_ITO[2], label="precision")
    axes[1].plot(ks, [rows[k]["rec"] for k in ks], "o-", color=OKABE_ITO[1], label="recall")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("Best single cluster vs cuprate label")
    axes[1].set_title("How cleanly one cluster isolates the cuprates")
    axes[1].legend(frameon=False, loc="lower left")
    for ax in axes:
        ax.set_xlabel("K")
        ax.set_xticks(ks)
        ax.axvline(CHOSEN_K, color="#999999", ls=":", lw=1.2)
    fig.tight_layout()
    save(fig, "fig9_k_choice.png")
    return rows


def skew_robustness(X, results, cuprate, tc, sil_idx):
    """Many features are strongly skewed, and K-means on standardized but skewed data can split on a few
    extreme values. Repeat the clustering after a Yeo-Johnson power transform (which makes each feature
    roughly Gaussian) and compare."""
    log("\n[Skewed features: clustering after a Yeo-Johnson power transform]")
    Xp = PowerTransformer(method="yeo-johnson", standardize=True).fit_transform(X.values)
    skew_before = np.abs(X.skew())
    skew_after = np.abs(pd.DataFrame(Xp, columns=X.columns).skew())
    log(f"  features with |skew| > 2: {int(np.sum(skew_before > 2))} before, {int(np.sum(skew_after > 2))} after")
    log(f"  {'K':>3} {'ARI vs original':>16} {'silhouette':>11} {'eta^2':>7} {'cuprate F1':>11}"
        f"   (original: silhouette, eta^2, F1)")
    for k in (2, CHOSEN_K):
        lab = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(Xp).labels_
        ari = adjusted_rand_score(results[k]["labels"], lab)
        sil = silhouette_score(Xp[sil_idx], lab[sil_idx])
        eta2 = eta_squared(log_tc(tc), lab)
        f1 = best_cluster_for(lab, cuprate)[3]
        f1_orig = best_cluster_for(results[k]["labels"], cuprate)[3]
        log(f"  {k:3d} {ari:16.3f} {sil:11.4f} {eta2:7.3f} {f1:11.3f}   "
            f"({results[k]['sil']:.4f}, {results[k]['eta2']:.3f}, {f1_orig:.3f})")
    pc1 = PCA(n_components=1, svd_solver="full").fit_transform(Xp)[:, 0]
    r = np.corrcoef(pc1, log_tc(tc))[0, 1]
    log(f"  |corr(PC1, log10 Tc)| after the transform: {abs(r):.3f}")


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    df, X, tc, formulas = load()
    names = X.columns.tolist()
    log(f"Loaded {len(X):,} materials, {X.shape[1]} features (Tc excluded from features)")
    explore(df, X, tc)

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X.values)

    pca2, Z = pca_analysis(Xs, names)
    fig_pca_by_tc(Z, tc)

    results = kmeans_sweep(Xs, tc)
    fig_clusters(Z, results)

    cuprate = cuprate_mask(formulas)
    k_choice(Xs, results, cuprate, tc)
    sil_idx = np.random.default_rng(RANDOM_STATE).choice(len(Xs), size=min(N_SILHOUETTE, len(Xs)), replace=False)
    skew_robustness(X, results, cuprate, tc, sil_idx)

    labels = results[CHOSEN_K]["labels"]
    tc_by_cluster(tc, labels, CHOSEN_K, formulas)
    composition_profile(labels, CHOSEN_K, formulas)
    duplicate_sensitivity(X, Xs, labels)
    similarity_test(X, Xs, tc, Z)

    with open(os.path.join(FIG_DIR, "summary.txt"), "w") as fh:
        fh.write("\n".join(REPORT) + "\n")


if __name__ == "__main__":
    main()

