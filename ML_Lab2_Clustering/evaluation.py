"""Step 4: metrics -> results/evaluation.csv"""
import pandas as pd, numpy as np
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score, davies_bouldin_score, calinski_harabasz_score
from k_mean import load
from config import *

def purity(y, c):
    return pd.crosstab(c, y).max(axis=1).sum() / len(y)

def main():
    cr = pd.read_csv(RES/"cluster_result.csv")
    df, X = load(); ds = cr.dataset.iloc[0]
    Xd = X[(df.dataset == ds).values]
    y, c = cr.label.values, cr.cluster.values
    m = dict(dataset=ds, n=len(cr), k=len(set(c)),
             silhouette=silhouette_score(Xd, c, sample_size=5000, random_state=SEED),
             davies_bouldin=davies_bouldin_score(Xd, c), calinski_harabasz=calinski_harabasz_score(Xd, c),
             ARI=adjusted_rand_score(y, c), NMI=normalized_mutual_info_score(y, c), purity=purity(y, c))
    pd.DataFrame([m]).to_csv(RES/"evaluation.csv", index=False)
    pd.crosstab(c, y, rownames=["cluster"], colnames=["label"]).to_csv(RES/"confusion.csv")
    print(pd.Series(m).to_string()); print(pd.crosstab(c, y))

if __name__ == "__main__":
    main()
