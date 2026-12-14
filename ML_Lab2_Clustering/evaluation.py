"""Step 4: metrics -> results/evaluation.csv (ทุกชุดข้อมูล) + results/confusion_<dataset>.csv"""
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score, davies_bouldin_score, calinski_harabasz_score
from k_mean import load
from config import *

def purity(y, c):
    return pd.crosstab(c, y).max(axis=1).sum() / len(y)

def evaluate(dataset, df, X):
    cr = pd.read_csv(RES/f"cluster_result_{dataset}.csv")
    Xd = X[(df.dataset == dataset).values]
    y, c = cr.label.values, cr.cluster.values
    m = dict(dataset=dataset, n=len(cr), k=len(set(c)),
             silhouette=silhouette_score(Xd, c, sample_size=5000, random_state=SEED),
             davies_bouldin=davies_bouldin_score(Xd, c), calinski_harabasz=calinski_harabasz_score(Xd, c),
             ARI=adjusted_rand_score(y, c), NMI=normalized_mutual_info_score(y, c), purity=purity(y, c),
             baseline_purity=pd.Series(y).value_counts(normalize=True).max())   # ทายว่าทุก beat เป็นคลาสใหญ่สุด
    ct = pd.crosstab(c, y, rownames=["cluster"], colnames=["label"])
    ct.to_csv(RES/f"confusion_{dataset}.csv")
    print(f"\n== {dataset} ==");  print(pd.Series(m).to_string()); print(ct)
    return m

def main(datasets=("mitbih", "ptbdb")):
    df, X = load()
    new = pd.DataFrame([evaluate(d, df, X) for d in datasets])
    f = RES/"evaluation.csv"
    if f.exists():                                   # รันทีละชุดก็ไม่ทับอีกชุด
        old = pd.read_csv(f); new = pd.concat([old[~old.dataset.isin(new.dataset)], new])
    new.sort_values("dataset", ascending=False).to_csv(f, index=False)

if __name__ == "__main__":
    main()
