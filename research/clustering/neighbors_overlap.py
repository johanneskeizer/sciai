from _infra.config import load_settings
import os, json, argparse, numpy as np, pandas as pd
from sklearn.metrics import pairwise_distances
from scipy.stats import kendalltau

settings = load_settings()
def load_vecs(npy_path, ids_path):
    X = np.load(npy_path)
    ids = [str(x) for x in json.load(open(ids_path))]
    if len(ids) != X.shape[0]:
        raise ValueError(f"Row mismatch: {npy_path} vs {ids_path}")
    return ids, X

def l2_norm(X, eps=1e-12):
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(n, eps)

def neighbor_rank(ids, X, metric="cosine"):
    # return dict: id -> list of neighbor ids ordered by increasing distance (excluding self)
    D = pairwise_distances(X, metric=metric)
    np.fill_diagonal(D, np.inf)
    order = np.argsort(D, axis=1)
    return {ids[i]: [ids[j] for j in order[i]] for i in range(len(ids))}

def jaccard_topk(a_list, b_list, k):
    return len(set(a_list[:k]) & set(b_list[:k])) / max(1, len(set(a_list[:k]) | set(b_list[:k])))

def rank_tau(a_list, b_list, k):
    # compute Kendall tau on positions of the union of top-k from each
    top = list(dict.fromkeys(a_list[:k] + b_list[:k]))
    ia = {nid:i for i,nid in enumerate(a_list)}
    ib = {nid:i for i,nid in enumerate(b_list)}
    a = [ia.get(nid, len(a_list)) for nid in top]
    b = [ib.get(nid, len(b_list)) for nid in top]
    tau, _ = kendalltau(a, b)
    return float(tau) if tau == tau else np.nan

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--openai_npy", default="output/embeddings_openai.npy")
    ap.add_argument("--openai_ids", default="output/doc_ids_openai.json")
    ap.add_argument("--biobert_npy", default="output/embeddings_biobert.npy")
    ap.add_argument("--biobert_ids", default="output/doc_ids_biobert.json")
    ap.add_argument("--pubmedbert_npy", default="output/embeddings_pubmedbert.npy")
    ap.add_argument("--pubmedbert_ids", default="output/doc_ids_pubmedbert.json")
    ap.add_argument("--outdir", default="output")
    ap.add_argument("--klist", default="2,5,10")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    # load + normalize
    ids_o, X_o = load_vecs(args.openai_npy, args.openai_ids); X_o = l2_norm(X_o)
    ids_b, X_b = load_vecs(args.biobert_npy, args.biobert_ids); X_b = l2_norm(X_b)
    ids_p, X_p = load_vecs(args.pubmedbert_npy, args.pubmedbert_ids); X_p = l2_norm(X_p)

    # intersection of doc ids across all 3
    S = sorted(set(ids_o) & set(ids_b) & set(ids_p))
    idx_o = [ids_o.index(i) for i in S]; idx_b = [ids_b.index(i) for i in S]; idx_p = [ids_p.index(i) for i in S]
    X_o, X_b, X_p = X_o[idx_o], X_b[idx_b], X_p[idx_p]

    # neighbor rankings
    r_o = neighbor_rank(S, X_o)
    r_b = neighbor_rank(S, X_b)
    r_p = neighbor_rank(S, X_p)

    ks = [int(x) for x in args.klist.split(",")]
    rows = []
    for did in S:
        for k in ks:
            rows.append({
                "doc_id": did, "k": k,
                "jacc_bio_pub": jaccard_topk(r_b[did], r_p[did], k),
                "jacc_bio_open": jaccard_topk(r_b[did], r_o[did], k),
                "jacc_pub_open": jaccard_topk(r_p[did], r_o[did], k),
                "tau_bio_pub": rank_tau(r_b[did], r_p[did], k),
                "tau_bio_open": rank_tau(r_b[did], r_o[did], k),
                "tau_pub_open": rank_tau(r_p[did], r_o[did], k),
            })
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.outdir, "neighbors_overlap.csv"), index=False)

    # summary by k
    summ = df.groupby("k").agg({
        "jacc_bio_pub":"mean","jacc_bio_open":"mean","jacc_pub_open":"mean",
        "tau_bio_pub":"mean","tau_bio_open":"mean","tau_pub_open":"mean"
    }).reset_index()
    summ.to_csv(os.path.join(args.outdir, "neighbors_overlap_summary.csv"), index=False)
    print(summ.to_string(index=False))

if __name__ == "__main__":
    main()
