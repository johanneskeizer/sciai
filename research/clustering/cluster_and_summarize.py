from _infra.config import load_settings
import os, json, argparse, numpy as np, pandas as pd
from sklearn.cluster import KMeans
import umap.umap_ as umap
import hdbscan


settings = load_settings()
def cluster_embeddings(vectors: np.ndarray, n_clusters: int, umap_params: dict, hdb_params: dict):
    reducer = umap.UMAP(n_neighbors=umap_params.get('n_neighbors',15),
                        min_dist=umap_params.get('min_dist',0.1),
                        random_state=umap_params.get('random_state',42))
    emb2d = reducer.fit_transform(vectors)
    # two views: HDBSCAN and KMeans
    hdb = hdbscan.HDBSCAN(min_cluster_size=hdb_params.get('min_cluster_size',6),
                          min_samples=hdb_params.get('min_samples',3),
                          metric=hdb_params.get('metric','euclidean'))
    h_labels = hdb.fit_predict(emb2d)

    km = KMeans(n_clusters=n_clusters, random_state=42)
    k_labels = km.fit_predict(vectors)
    return emb2d, h_labels, k_labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vectors", required=True)
    ap.add_argument("--doc_ids", required=True)
    ap.add_argument("--output_csv", required=True)
    ap.add_argument("--n_clusters", type=int, default=8)
    ap.add_argument("--umap_neighbors", type=int, default=15)
    ap.add_argument("--umap_min_dist", type=float, default=0.1)
    ap.add_argument("--hdb_min_cluster_size", type=int, default=6)
    ap.add_argument("--hdb_min_samples", type=int, default=3)
    args = ap.parse_args()

    X = np.load(args.vectors)
    with open(args.doc_ids, 'r') as f:
        doc_ids = json.load(f)

    emb2d, h_labels, k_labels = cluster_embeddings(
        X,
        n_clusters=args.n_clusters,
        umap_params={"n_neighbors": args.umap_neighbors, "min_dist": args.umap_min_dist, "random_state": 42},
        hdb_params={"min_cluster_size": args.hdb_min_cluster_size, "min_samples": args.hdb_min_samples}
    )

    df = pd.DataFrame({
        "doc_id": doc_ids,
        "hdbscan": h_labels,
        "kmeans": k_labels,
        # UMAP coords for plotting if you want
        "umap_x": emb2d[:,0],
        "umap_y": emb2d[:,1],
    })
    df.to_csv(args.output_csv, index=False)
    print(f"Saved clusters -> {args.output_csv}")

if __name__ == "__main__":
    main()
