"""sigint_pings.csv (x=col, y=row): KMeans, k picked by silhouette. Centroids -> file-location PRIOR (tie-break only)."""
import numpy as np, pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from grid import all_cells

def cluster(csv="data/sigint_pings.csv", kmax=5, seed=0):
    X = pd.read_csv(csv)[["x", "y"]].values
    scores = {k: silhouette_score(X, KMeans(k, n_init=10, random_state=seed).fit_predict(X)) for k in range(2, kmax+1)}
    k = max(scores, key=scores.get)
    km = KMeans(k, n_init=10, random_state=seed).fit(X)
    return km, scores, np.bincount(km.labels_)

def file_prior(csv="data/sigint_pings.csv", sigma=1.5):
    """Returns {(row,col): weight} summing to 1: Gaussian bumps at centroids, weighted by cluster size."""
    km, _, sizes = cluster(csv)
    w = {}
    for (r, c) in all_cells():
        w[(r, c)] = sum(s * np.exp(-((c-cx)**2 + (r-cy)**2) / (2*sigma**2)) for (cx, cy), s in zip(km.cluster_centers_, sizes))
    tot = sum(w.values()); return {k: v/tot for k, v in w.items()}

if __name__ == "__main__":
    km, sc, sizes = cluster()
    print("silhouette by k:", {k: round(v, 3) for k, v in sc.items()})
    print("centroids (col,row):", km.cluster_centers_.round(2).tolist(), "sizes:", sizes.tolist())
