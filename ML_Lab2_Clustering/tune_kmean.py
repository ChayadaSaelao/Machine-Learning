"""Step 5: fine-tune K-Means (k, init, n_init, algorithm) -> results/tuning_kmeans_<dataset>.csv"""
import itertools, pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score, davies_bouldin_score
from k_mean import load
from config import *

KS = {"mitbih": [3, 4, 5, 6, 7, 8], "ptbdb": [2, 3, 4, 5, 6]}   # ช่วง k ที่ทดลองของแต่ละชุด

def main(dataset="mitbih"):
    df, X = load(); m = (df.dataset == dataset).values
    Xd, y = X[m], df.label.values[m]
    rows = []
    for k, init, n_init, algo in itertools.product(KS[dataset], ["k-means++", "random"], [10, 30], ["lloyd", "elkan"]):
        km = KMeans(k, init=init, n_init=n_init, algorithm=algo, random_state=SEED).fit(Xd)
        rows.append(dict(k=k, init=init, n_init=n_init, algorithm=algo, inertia=km.inertia_, n_iter=km.n_iter_,
                         silhouette=silhouette_score(Xd, km.labels_, sample_size=5000, random_state=SEED),
                         davies_bouldin=davies_bouldin_score(Xd, km.labels_), ARI=adjusted_rand_score(y, km.labels_)))
    t = pd.DataFrame(rows).sort_values("silhouette", ascending=False)
    t.to_csv(RES/f"tuning_kmeans_{dataset}.csv", index=False)
    print(t.head(8).round(4).to_string(index=False))

if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else "mitbih")
