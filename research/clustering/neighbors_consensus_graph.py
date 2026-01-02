from _infra.config import load_settings
import os, json, argparse, numpy as np, pandas as pd
import networkx as nx
from sklearn.metrics import pairwise_distances

settings = load_settings()
def load_vecs(npy_path, ids_path):
    X = np.load(npy_path)
    ids = [str(x) for x in json.load(open(ids_path))]
    if len(ids) != X.shape[0]: raise ValueError("mismatch")
    return ids, X

def l2_norm(X, eps=1e-12):
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(n, eps)

def neighbors(ids, X, k=2):
    D = pairwise_distances(X, metric="cosine")
    np.fill_diagonal(D, np.inf)
    order = np.argsort(D, axis=1)[:, :k]
    return {ids[i]: [ids[j] for j in order[i]] for i in range(len(ids))}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--openai_npy", default="output/embeddings_openai.npy")
    ap.add_argument("--openai_ids", default="output/doc_ids_openai.json")
    ap.add_argument("--biobert_npy", default="output/embeddings_biobert.npy")
    ap.add_argument("--biobert_ids", default="output/doc_ids_biobert.json")
    ap.add_argument("--pubmedbert_npy", default="output/embeddings_pubmedbert.npy")
    ap.add_argument("--pubmedbert_ids", default="output/doc_ids_pubmedbert.json")
    ap.add_argument("--outdir", default="output")
    args = ap.parse_args(); os.makedirs(args.outdir, exist_ok=True)

    # intersection
    ids_o, X_o = load_vecs(args.openai_npy, args.openai_ids); X_o = l2_norm(X_o)
    ids_b, X_b = load_vecs(args.biobert_npy, args.biobert_ids); X_b = l2_norm(X_b)
    ids_p, X_p = load_vecs(args.pubmedbert_npy, args.pubmedbert_ids); X_p = l2_norm(X_p)
    S = sorted(set(ids_o) & set(ids_b) & set(ids_p))
    X_o, X_b, X_p = X_o[[ids_o.index(i) for i in S]], X_b[[ids_b.index(i) for i in S]], X_p[[ids_p.index(i) for i in S]]

    n_o, n_b, n_p = neighbors(S, X_o, 2), neighbors(S, X_b, 2), neighbors(S, X_p, 2)

    # Build consensus graph: undirected edges if a neighbor relation is shared by at least 2 models
    G = nx.Graph(); G.add_nodes_from(S)
    def add_edge(u, v, src): 
        if G.has_edge(u,v): G[u][v]["votes"] += 1; G[u][v]["models"].add(src)
        else: G.add_edge(u,v, votes=1, models={src})
    for src, neigh in [("openai", n_o), ("biobert", n_b), ("pubmedbert", n_p)]:
        for u, nbrs in neigh.items():
            for v in nbrs:
                if u==v: continue
                add_edge(min(u,v), max(u,v), src)  # undirected

    # keep edges with >=2 votes (agreement)
    H = nx.Graph(); H.add_nodes_from(G.nodes())
    for u,v,d in G.edges(data=True):
        if d["votes"] >= 2:
            H.add_edge(u,v, votes=d["votes"], models=",".join(sorted(d["models"])))
    nx.write_gexf(H, os.path.join(args.outdir, "consensus_pairs.gexf"))
    nx.write_gexf(G, os.path.join(args.outdir, "all_pairs.gexf"))

    # summary
    print(f"All pairs edges: {G.number_of_edges()} | Consensus (>=2 models) edges: {H.number_of_edges()}")
    comps = list(nx.connected_components(H))
    print(f"Consensus components: {len(comps)} (sizes: {[len(c) for c in comps]})")
    print("Files written: output/consensus_pairs.gexf (load in Gephi/Cytoscape)")

if __name__ == "__main__":
    main()
