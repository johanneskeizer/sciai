from _infra.config import load_settings
import os, json, argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from umap import UMAP

settings = load_settings()
try:
    import plotly.express as px
    _HAS_PLOTLY = True
except Exception:
    _HAS_PLOTLY = False

# ------------------ helpers ------------------

def _load_vecs(npy_path, ids_path):
    X = np.load(npy_path)
    with open(ids_path, 'r') as f:
        ids = [str(x) for x in json.load(f)]
    if len(ids) != X.shape[0]:
        raise ValueError(f"Row mismatch: {npy_path} has {X.shape[0]} rows, ids has {len(ids)}")
    return ids, X


def _load_clusters(csv_path):
    df = pd.read_csv(csv_path)
    df['doc_id'] = df['doc_id'].astype(str)
    # detect label col
    label_col = 'hdbscan' if 'hdbscan' in df.columns else ('kmeans' if 'kmeans' in df.columns else None)
    xcol = 'umap_x' if 'umap_x' in df.columns else ('x' if 'x' in df.columns else None)
    ycol = 'umap_y' if 'umap_y' in df.columns else ('y' if 'y' in df.columns else None)
    return df, label_col, xcol, ycol


def _project_umap(X, seed=42, n_neighbors=15, min_dist=0.1):
    umap = UMAP(n_neighbors=n_neighbors, min_dist=min_dist, random_state=seed)
    return umap.fit_transform(X)


def _plot_matplotlib(df, x, y, color, title, out_png, annotate=False):
    fig, ax = plt.subplots(figsize=(7,7))
    sc = ax.scatter(df[x], df[y], c=df[color] if color else 'tab:blue', s=24)
    ax.set_title(title)
    ax.set_xlabel(x); ax.set_ylabel(y)
    if color:
        cb = plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label(color)
    if annotate:
        for _, r in df.iterrows():
            ax.text(r[x], r[y], str(r['doc_id']), fontsize=7, alpha=0.7)
    fig.tight_layout()
    fig.savefig(out_png, dpi=220)
    plt.close(fig)


def _plot_plotly(df, x, y, color, title, out_html):
    if not _HAS_PLOTLY:
        return False
    fig = px.scatter(
        df, x=x, y=y, color=color if color else None,
        hover_name='doc_id', hover_data={x: ':.3f', y: ':.3f'},
        title=title, height=720, width=720
    )
    fig.write_html(out_html, include_plotlyjs='cdn')
    return True

# ------------------ main ------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--outdir', default='output/viz')
    ap.add_argument('--annotate', action='store_true', help='print PMIDs on matplotlib PNGs')
    # OpenAI
    ap.add_argument('--openai_npy'); ap.add_argument('--openai_ids'); ap.add_argument('--openai_clusters')
    # BioBERT
    ap.add_argument('--biobert_npy'); ap.add_argument('--biobert_ids'); ap.add_argument('--biobert_clusters')
    # PubMedBERT
    ap.add_argument('--pubmedbert_npy'); ap.add_argument('--pubmedbert_ids'); ap.add_argument('--pubmedbert_clusters')
    # UMAP params
    ap.add_argument('--n_neighbors', type=int, default=15)
    ap.add_argument('--min_dist', type=float, default=0.1)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    models = []
    for tag in ['openai','biobert','pubmedbert']:
        npy = getattr(args, f'{tag}_npy')
        ids = getattr(args, f'{tag}_ids')
        if not (npy and ids):
            continue
        clusters = getattr(args, f'{tag}_clusters')
        models.append((tag, npy, ids, clusters))

    if not models:
        raise SystemExit("No embeddings provided. Pass at least one of --openai_* / --biobert_* / --pubmedbert_*")

    panel = []
    for tag, npy_path, ids_path, clusters_csv in models:
        doc_ids, X = _load_vecs(npy_path, ids_path)
        Y = _project_umap(X, seed=args.seed, n_neighbors=args.n_neighbors, min_dist=args.min_dist)
        # base dataframe
        df2 = pd.DataFrame({'doc_id': doc_ids, 'umap_x': Y[:,0], 'umap_y': Y[:,1]})
        color_col = None
        if clusters_csv and os.path.exists(clusters_csv):
            dfC, label_col, xcol, ycol = _load_clusters(clusters_csv)
            # align on doc_id
            df2 = df2.merge(dfC[['doc_id', label_col]], on='doc_id', how='left')
            color_col = label_col
        # save coords
        out_csv = os.path.join(args.outdir, f'{tag}_umap_coords.csv')
        df2.to_csv(out_csv, index=False)
        # plots
        png = os.path.join(args.outdir, f'{tag}_umap.png')
        _plot_matplotlib(df2, 'umap_x', 'umap_y', color_col, f'{tag.upper()} — UMAP', png, annotate=args.annotate)
        html = os.path.join(args.outdir, f'{tag}_umap.html')
        _plot_plotly(df2, 'umap_x', 'umap_y', color_col, f'{tag.upper()} — UMAP', html)
        print(f"wrote {png}\nwrote {out_csv}{'\nwrote '+html if _HAS_PLOTLY else ''}")
        panel.append((tag, df2))

    # 3-panel comparison PNG (matplotlib)
    if len(panel) >= 2:
        import math
        cols = len(panel)
        fig, axes = plt.subplots(1, cols, figsize=(6*cols, 6))
        if cols == 1:
            axes = [axes]
        for ax, (tag, df2) in zip(axes, panel):
            ccol = 'hdbscan' if 'hdbscan' in df2.columns else ('kmeans' if 'kmeans' in df2.columns else None)
            sc = ax.scatter(df2['umap_x'], df2['umap_y'], c=df2[ccol] if ccol else 'tab:blue', s=22)
            ax.set_title(f'{tag.upper()} — UMAP')
            ax.set_xlabel('umap_x'); ax.set_ylabel('umap_y')
            if ccol:
                plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        out = os.path.join(args.outdir, 'comparison_umap.png')
        fig.savefig(out, dpi=220)
        plt.close(fig)
        print(f"wrote {out}")

if __name__ == '__main__':
    main()
