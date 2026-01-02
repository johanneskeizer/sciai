from _infra.config import load_settings
import argparse, os
import pandas as pd
import matplotlib.pyplot as plt

settings = load_settings()
def detect_cols(df):
    # coords
    if {"umap_x","umap_y"}.issubset(df.columns):
        xcol, ycol = "umap_x", "umap_y"
    elif {"x","y"}.issubset(df.columns):
        xcol, ycol = "x", "y"
    else:
        raise ValueError("No coordinate columns found. Expected umap_x/umap_y or x/y.")
    # labels
    if "hdbscan" in df.columns:
        default_label = "hdbscan"
    elif "kmeans" in df.columns:
        default_label = "kmeans"
    else:
        raise ValueError("No cluster label column found. Expected 'hdbscan' or 'kmeans'.")
    return xcol, ycol, default_label

def plot_one(ax, df, xcol, ycol, label_col, title):
    # noise in HDBSCAN is -1; show it as gray
    labels = df[label_col]
    scatter = ax.scatter(df[xcol], df[ycol], c=labels, s=18)
    ax.set_title(title)
    ax.set_xlabel(xcol); ax.set_ylabel(ycol)
    return scatter

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--openai", default="output/clusters_openai.csv")
    ap.add_argument("--biobert", default="output/clusters_biobert.csv")
    ap.add_argument("--pubmedbert", default="output/clusters_pubmedbert.csv")
    ap.add_argument("--label", default=None, help="hdbscan or kmeans (auto if omitted)")
    ap.add_argument("--outdir", default="output/viz")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    paths = {
        "OpenAI": args.openai,
        "BioBERT": args.biobert,
        "PubMedBERT": args.pubmedbert,
    }

    # load all, detect columns once per file
    dfs = {}
    xys = {}
    labels_for = {}
    for name, path in paths.items():
        df = pd.read_csv(path)
        df["doc_id"] = df["doc_id"].astype(str)
        xcol, ycol, default_label = detect_cols(df)
        label_col = args.label or default_label
        if label_col not in df.columns:
            raise ValueError(f"{path} has no '{label_col}' column.")
        dfs[name] = df
        xys[name] = (xcol, ycol)
        labels_for[name] = label_col

    # individual plots
    for name, df in dfs.items():
        fig, ax = plt.subplots(figsize=(6, 6))
        xcol, ycol = xys[name]
        label_col = labels_for[name]
        plot_one(ax, df, xcol, ycol, label_col, f"{name} — {label_col}")
        fig.tight_layout()
        out = os.path.join(args.outdir, f"{name.lower()}_{label_col}.png")
        fig.savefig(out, dpi=200)
        plt.close(fig)
        print(f"wrote {out}")

    # side-by-side comparison
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    for ax, name in zip(axes, ["OpenAI","BioBERT","PubMedBERT"]):
        df = dfs[name]
        xcol, ycol = xys[name]
        label_col = labels_for[name]
        plot_one(ax, df, xcol, ycol, label_col, f"{name} — {label_col}")
    fig.tight_layout()
    out = os.path.join(args.outdir, f"comparison_{labels_for['OpenAI']}.png")
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"wrote {out}")

if __name__ == "__main__":
    main()
