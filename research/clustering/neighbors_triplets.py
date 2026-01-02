from _infra.config import load_settings
import os, json, argparse, numpy as np, pandas as pd
from sklearn.metrics import pairwise_distances

settings = load_settings()
def load_vecs(npy_path, ids_path):
    X = np.load(npy_path)
    with open(ids_path, "r") as f:
        ids = [str(x) for x in json.load(f)]
    if X.shape[0] != len(ids):
        raise ValueError(f"Row count mismatch: {npy_path} vs {ids_path}")
    return ids, X

def l2_normalize(X, axis=1, eps=1e-12):
    n = np.linalg.norm(X, axis=axis, keepdims=True)
    n = np.maximum(n, eps)
    return X / n

def top2_neighbors(ids, X):
    """
    Return DataFrame with columns:
      doc_id, nn1_id, nn2_id, nn1_dist, nn2_dist
    using cosine distance (lower is closer). X must be L2-normalized.
    """
    # cosine distance between L2-normalized vectors == 1 - cosine_sim
    D = pairwise_distances(X, metric="cosine")
    np.fill_diagonal(D, np.inf)  # exclude self
    nn1_idx = D.argmin(axis=1)
    # temporarily mask the best to find second best
    row_idx = np.arange(D.shape[0])
    first_vals = D[row_idx, nn1_idx].copy()
    D[row_idx, nn1_idx] = np.inf
    nn2_idx = D.argmin(axis=1)
    # restore (not strictly needed after)
    D[row_idx, nn1_idx] = first_vals

    out = pd.DataFrame({
        "doc_id": ids,
        "nn1_id": [ids[i] for i in nn1_idx],
        "nn2_id": [ids[i] for i in nn2_idx],
        "nn1_dist": D[row_idx, nn1_idx],
        "nn2_dist": D[row_idx, nn2_idx],
    })
    # For stable comparisons: order nn1/nn2 by (dist, id)
    def order_pair(r):
        a = (r["nn1_dist"], r["nn1_id"])
        b = (r["nn2_dist"], r["nn2_id"])
        first, second = (a, b) if a <= b else (b, a)
        return pd.Series([first[1], second[1], first[0], second[0]], index=["n1","n2","d1","d2"])
    ord_cols = out.apply(order_pair, axis=1)
    out["n1"], out["n2"], out["d1"], out["d2"] = ord_cols["n1"], ord_cols["n2"], ord_cols["d1"], ord_cols["d2"]
    out["triplet"] = out.apply(lambda r: f"{r['doc_id']}|{r['n1']}|{r['n2']}", axis=1)
    return out[["doc_id","n1","n2","d1","d2","triplet"]]

def align_on_doc_ids(dfA, dfB, key="doc_id"):
    return dfA.merge(dfB[[key, "triplet"]].rename(columns={"triplet":"triplet_B"}), on=key, how="inner")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--openai_npy", default="output/embeddings_openai.npy")
    ap.add_argument("--openai_ids", default="output/doc_ids_openai.json")
    ap.add_argument("--biobert_npy", default="output/embeddings_biobert.npy")
    ap.add_argument("--biobert_ids", default="output/doc_ids_biobert.json")
    ap.add_argument("--pubmedbert_npy", default="output/embeddings_pubmedbert.npy")
    ap.add_argument("--pubmedbert_ids", default="output/doc_ids_pubmedbert.json")
    ap.add_argument("--outdir", default="output")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    # Load + normalize
    ids_o, X_o = load_vecs(args.openai_npy, args.openai_ids)
    ids_b, X_b = load_vecs(args.biobert_npy, args.biobert_ids)
    ids_p, X_p = load_vecs(args.pubmedbert_npy, args.pubmedbert_ids)
    X_o = l2_normalize(X_o); X_b = l2_normalize(X_b); X_p = l2_normalize(X_p)

    # Compute triplets
    trip_o = top2_neighbors(ids_o, X_o); trip_o.to_csv(os.path.join(args.outdir, "triplets_openai.csv"), index=False)
    trip_b = top2_neighbors(ids_b, X_b); trip_b.to_csv(os.path.join(args.outdir, "triplets_biobert.csv"), index=False)
    trip_p = top2_neighbors(ids_p, X_p); trip_p.to_csv(os.path.join(args.outdir, "triplets_pubmedbert.csv"), index=False)

    # Compare per-doc triplets across models
    # Align all three on doc_id (intersection only)
    comp = trip_o.merge(trip_b[["doc_id","triplet"]].rename(columns={"triplet":"triplet_biobert"}), on="doc_id", how="inner") \
                 .merge(trip_p[["doc_id","triplet"]].rename(columns={"triplet":"triplet_pubmedbert"}), on="doc_id", how="inner") \
                 .rename(columns={"triplet":"triplet_openai"})
    # Equality flags
    comp["eq_bio_pubmed"] = (comp["triplet_biobert"] == comp["triplet_pubmedbert"])
    comp["eq_bio_openai"] = (comp["triplet_biobert"] == comp["triplet_openai"])
    comp["eq_pubmed_openai"] = (comp["triplet_pubmedbert"] == comp["triplet_openai"])
    comp["eq_all_three"] = comp["eq_bio_pubmed"] & comp["eq_bio_openai"]  # implies pubmed==openai as well

    comp.to_csv(os.path.join(args.outdir, "triplets_overlap.csv"), index=False)

    # Summary
    total = comp.shape[0]
    s1 = int(comp["eq_bio_pubmed"].sum())
    s2 = int(comp["eq_bio_openai"].sum())
    s3 = int(comp["eq_pubmed_openai"].sum())
    s_all = int(comp["eq_all_three"].sum())
    print(f"Docs compared (intersection): {total}")
    print(f"Identical triplets BioBERT vs PubMedBERT: {s1}/{total}")
    print(f"Identical triplets BioBERT vs OpenAI    : {s2}/{total}")
    print(f"Identical triplets PubMedBERT vs OpenAI : {s3}/{total}")
    print(f"Identical triplets across all three     : {s_all}/{total}")

if __name__ == "__main__":
    main()
