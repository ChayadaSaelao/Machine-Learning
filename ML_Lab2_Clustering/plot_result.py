"""Step 6: csv -> figures/*_<dataset>.png"""
import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import *

NAMES = {"mitbih": {0: "N", 1: "S", 2: "V", 3: "F", 4: "Q"},
         "ptbdb": {0: "Normal", 1: "Abnormal"}}

def plot(ds):
    names = NAMES[ds]
    el = pd.read_csv(RES/f"elbow_{ds}.csv"); cr = pd.read_csv(RES/f"cluster_result_{ds}.csv")
    raw = pd.read_csv(RES/"ecg_filtered.csv"); raw = raw[raw.dataset == ds].reset_index(drop=True)
    # elbow + silhouette
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(el.k, el.inertia, "o-"); ax[0].set(title=f"Elbow ({ds})", xlabel="k", ylabel="Inertia")
    ax[1].plot(el.k, el.silhouette, "o-", c="C1"); ax[1].set(title=f"Silhouette ({ds})", xlabel="k")
    plt.tight_layout(); plt.savefig(FIG/f"elbow_silhouette_{ds}.png", dpi=150); plt.close()
    # PCA scatter: clusters vs true labels
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    for a, col, t in zip(ax, ["cluster", "label"], ["K-Means clusters", "True labels"]):
        s = a.scatter(cr.pc1, cr.pc2, c=cr[col], cmap="tab10", s=3, alpha=.5); a.set(title=t, xlabel="PC1", ylabel="PC2")
        h, l = s.legend_elements()
        if col == "label": l = [names.get(int(c), c) for c in sorted(cr.label.unique())]
        a.legend(h, l, title=col, markerscale=1.5)
    plt.tight_layout(); plt.savefig(FIG/f"pca_clusters_{ds}.png", dpi=150); plt.close()
    # mean waveform per cluster
    k = cr.cluster.nunique(); fig, axs = plt.subplots(1, k, figsize=(3.2*k, 3), sharey=True)
    for c, a in zip(range(k), np.atleast_1d(axs)):
        w = raw.iloc[:, :187].values[cr.cluster.values == c]
        a.plot(w[:200].T, c="gray", alpha=.08); a.plot(w.mean(0), c="red", lw=2); a.set_title(f"Cluster {c} (n={len(w)})")
    plt.tight_layout(); plt.savefig(FIG/f"cluster_waveforms_{ds}.png", dpi=150); plt.close()
    # cluster x label heatmap
    ct = pd.crosstab(cr.cluster, cr.label, normalize="index")
    fig, a = plt.subplots(figsize=(5, 4)); im = a.imshow(ct.values, cmap="Blues", vmin=0, vmax=1)
    a.set(xticks=range(ct.shape[1]), xticklabels=[names.get(i, i) for i in ct.columns], yticks=range(len(ct)), yticklabels=ct.index,
          xlabel="True label", ylabel="Cluster", title=f"Label share per cluster ({ds})")
    for i in range(ct.shape[0]):
        for j in range(ct.shape[1]): a.text(j, i, f"{ct.values[i, j]:.2f}", ha="center", va="center")
    plt.colorbar(im); plt.tight_layout(); plt.savefig(FIG/f"cluster_label_heatmap_{ds}.png", dpi=150); plt.close()
    # tuning
    try:
        t = pd.read_csv(RES/f"tuning_kmeans_{ds}.csv").groupby("k")[["silhouette", "ARI"]].max()
        t.plot(marker="o", figsize=(6, 4), title=f"Tuning ({ds}): best score per k"); plt.tight_layout()
        plt.savefig(FIG/f"tuning_{ds}.png", dpi=150); plt.close()
    except FileNotFoundError: pass

def main(datasets=("mitbih", "ptbdb")):
    for ds in datasets: plot(ds)
    print("saved figures")

if __name__ == "__main__":
    main()
