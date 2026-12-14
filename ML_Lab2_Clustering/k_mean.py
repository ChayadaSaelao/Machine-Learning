"""Step 3: elbow + K-Means + PCA -> results/elbow_<dataset>.csv, results/cluster_result_<dataset>.csv

    python k_mean.py              # MIT-BIH, k = 5
    python k_mean.py ptbdb        # PTB-DB,  k = 2
    python k_mean.py mitbih 3     # ระบุ k เอง
"""
import sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from config import *

K_BY_DATASET = {"mitbih": 5, "ptbdb": 2}     # k เริ่มต้นของแต่ละชุดข้อมูล (ตามจำนวนคลาสจริง)
N_INIT = 20


def load():
    """อ่าน features -> (df, X_scaled) ; X เรียงแถวตรงกับ df"""
    df = pd.read_csv(RES/"ecg_features.csv")
    X = df.drop(columns=["label", "dataset"]).dropna()
    df = df.loc[X.index].reset_index(drop=True)
    return df, StandardScaler().fit_transform(X)


def run_kmeans(Xd, k):
    """จัดกลุ่มด้วย K-Means ที่ k ใดก็ได้ (เช่น 2 หรือ 5) -> (model, cluster labels)"""
    km = KMeans(n_clusters=k, n_init=N_INIT, random_state=SEED).fit(Xd)
    return km, km.labels_


def elbow(Xd, ks=range(2, 11)):
    rows = []
    for k in ks:
        km, lab = run_kmeans(Xd, k)
        rows.append(dict(k=k, inertia=km.inertia_,
                         silhouette=silhouette_score(Xd, lab, sample_size=5000, random_state=SEED)))
    return pd.DataFrame(rows)


def plot_kmeans(X_pca, clusters, centers_pca, k, dataset):
    plt.figure(figsize=(8, 6))
    plt.scatter(X_pca[:, 0], X_pca[:, 1], c=clusters, cmap="tab10", alpha=0.5, s=10)
    plt.scatter(centers_pca[:, 0], centers_pca[:, 1], c="red", marker="X", s=150)
    plt.xlabel("PC1"); plt.ylabel("PC2"); plt.title(f"K-Means (k={k})")
    plt.savefig(FIG/f"kmeans_{dataset}_k{k}.png", dpi=300, bbox_inches="tight"); plt.close()


def main(dataset="mitbih", k=None):
    k = k or K_BY_DATASET[dataset]
    df, X = load()
    m = (df.dataset == dataset).values
    Xd, d = X[m], df[m].reset_index(drop=True)

    elbow(Xd).to_csv(RES/f"elbow_{dataset}.csv", index=False)

    km, clusters = run_kmeans(Xd, k)
    pca = PCA(n_components=2, random_state=SEED)
    X_pca = pca.fit_transform(Xd)
    plot_kmeans(X_pca, clusters, pca.transform(km.cluster_centers_), k, dataset)

    out = pd.DataFrame(dict(dataset=dataset, label=d.label.values, cluster=clusters,
                            pc1=X_pca[:, 0], pc2=X_pca[:, 1]))
    out.to_csv(RES/f"cluster_result_{dataset}.csv", index=False)
    print(f"{dataset}: k={k}, n={len(out)}, PC1+PC2 explain {pca.explained_variance_ratio_.sum():.1%}")
    print(out.cluster.value_counts().sort_index().to_string())


if __name__ == "__main__":
    ds = sys.argv[1] if len(sys.argv) > 1 else "mitbih"
    main(ds, int(sys.argv[2]) if len(sys.argv) > 2 else None)
