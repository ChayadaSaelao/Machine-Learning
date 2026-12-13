import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, "Dataset", "mitbih_train.csv")
FIG_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

K = 5  # กำหนดค่า K แบบ manual ตรงนี้

raw = pd.read_csv(DATA_FILE, header=None)
X = raw.iloc[:, :-1].dropna()

X_scaled = StandardScaler().fit_transform(X)

kmeans = KMeans(n_clusters=K, random_state=42, n_init="auto")
clusters = kmeans.fit_predict(X_scaled)
raw.loc[X.index, "cluster"] = clusters

pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)
centers_pca = pca.transform(kmeans.cluster_centers_)

plt.figure(figsize=(8, 6))
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=clusters, cmap="tab10", alpha=0.5, s=10)
plt.scatter(centers_pca[:, 0], centers_pca[:, 1], c="red", marker="X", s=150)
plt.savefig(os.path.join(FIG_DIR, f"kmeans_k{K}.png"), dpi=300, bbox_inches="tight")
plt.close()