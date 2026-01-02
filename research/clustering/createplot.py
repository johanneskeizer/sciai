from _infra.config import load_settings
import pandas as pd
import matplotlib.pyplot as plt

settings = load_settings()
models = {
    "openai": "output/clusters_openai.csv",
    "biobert": "output/clusters_biobert.csv",
    "pubmedbert": "output/clusters_pubmedbert.csv"
}

fig, axes = plt.subplots(1, 3, figsize=(18, 6))

for ax, (name, path) in zip(axes, models.items()):
    df = pd.read_csv(path)
    df['doc_id'] = df['doc_id'].astype(str)  # safety
    scatter = ax.scatter(df['x'], df['y'], c=df['cluster'], cmap='tab10', s=10)
    ax.set_title(f"{name.upper()} clusters")
    ax.set_xlabel("x")
    ax.set_ylabel("y")

plt.colorbar(scatter, ax=axes, orientation="horizontal", fraction=0.05)
plt.tight_layout()
plt.savefig("comparison_clusters.png", dpi=300)
plt.show()
