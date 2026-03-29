#!/usr/bin/env python3
"""
mesh_step4_visualize.py

Generate strategic diagram and cluster summary visualizations.

Usage:
    python3 mesh_step4_visualize.py [--output-dir /ai/sciai/output/mesh_analysis/]

Requires: plotly, pandas, psycopg
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import plotly.graph_objects as go
from store.db import connect as db_connect


def load_clusters():
    conn = db_connect()
    with conn.cursor() as cur:
        cur.execute("""
            SELECT cluster_id, size, terms, density, centrality,
                   estimated_papers, quadrant, label
            FROM ops.mesh_clusters
            ORDER BY estimated_papers DESC
        """)
        rows = cur.fetchall()
    conn.close()
    df = pd.DataFrame(rows, columns=[
        'cluster_id', 'size', 'terms', 'density', 'centrality',
        'estimated_papers', 'quadrant', 'label'
    ])
    return df


def strategic_diagram(df, output_path):
    """
    Callon Strategic Diagram:
    X-axis = Centrality (connection to other clusters)
    Y-axis = Density (internal cohesion)
    Bubble size = estimated paper count
    Color = quadrant
    """
    color_map = {
        'MOTOR': '#2196F3',
        'NICHE': '#4CAF50',
        'BASIC': '#FF9800',
        'EMERGING': '#9E9E9E'
    }

    fig = go.Figure()

    for quadrant, color in color_map.items():
        subset = df[df['quadrant'] == quadrant]
        if len(subset) == 0:
            continue

        fig.add_trace(go.Scatter(
            x=subset['centrality'],
            y=subset['density'],
            mode='markers+text',
            name=quadrant,
            text=subset['label'],
            textposition='top center',
            textfont=dict(size=9),
            marker=dict(
                size=subset['estimated_papers'].apply(
                    lambda x: max(10, min(80, x / 500))),
                color=color,
                opacity=0.7,
                line=dict(width=1, color='white')
            ),
            hovertemplate=(
                '<b>%{text}</b><br>'
                'Centrality: %{x:.3f}<br>'
                'Density: %{y:.3f}<br>'
                'Papers: %{customdata[0]:,}<br>'
                'Terms: %{customdata[1]}'
            ),
            customdata=list(zip(
                subset['estimated_papers'],
                subset['size']
            ))
        ))

    # Add quadrant lines at median
    med_c = df['centrality'].median()
    med_d = df['density'].median()

    fig.add_vline(x=med_c, line_dash="dash", line_color="gray", opacity=0.5)
    fig.add_hline(y=med_d, line_dash="dash", line_color="gray", opacity=0.5)

    # Quadrant labels
    fig.add_annotation(x=0.02, y=0.98, xref="paper", yref="paper",
        text="NICHE<br>(specialized, isolated)", showarrow=False,
        font=dict(size=11, color="gray"), xanchor="left", yanchor="top")
    fig.add_annotation(x=0.98, y=0.98, xref="paper", yref="paper",
        text="MOTOR<br>(mainstream, developed)", showarrow=False,
        font=dict(size=11, color="gray"), xanchor="right", yanchor="top")
    fig.add_annotation(x=0.02, y=0.02, xref="paper", yref="paper",
        text="EMERGING/DECLINING<br>(peripheral)", showarrow=False,
        font=dict(size=11, color="gray"), xanchor="left", yanchor="bottom")
    fig.add_annotation(x=0.98, y=0.02, xref="paper", yref="paper",
        text="BASIC<br>(cross-cutting, underdeveloped)", showarrow=False,
        font=dict(size=11, color="gray"), xanchor="right", yanchor="bottom")

    fig.update_layout(
        title="SciAI PD Research — MeSH Topic Clusters (Callon Strategic Diagram)",
        xaxis_title="Centrality (connection to other topics)",
        yaxis_title="Density (internal cohesion)",
        width=1200, height=800,
        template="plotly_white",
        showlegend=True
    )

    fig.write_html(output_path)
    print(f"  Strategic diagram: {output_path}")


def cluster_table(df, output_path):
    """Generate an HTML table of all clusters with details."""
    html = """<!DOCTYPE html>
<html><head>
<style>
    body { font-family: Arial, sans-serif; margin: 20px; }
    table { border-collapse: collapse; width: 100%; }
    th, td { border: 1px solid #ddd; padding: 8px; text-align: left; }
    th { background: #2196F3; color: white; }
    tr:nth-child(even) { background: #f9f9f9; }
    .motor { background: #E3F2FD; }
    .niche { background: #E8F5E9; }
    .basic { background: #FFF3E0; }
    .emerging { background: #F5F5F5; }
    .terms { font-size: 0.85em; color: #555; max-width: 400px; }
</style>
</head><body>
<h1>SciAI — MeSH Topic Clusters</h1>
<p>Generated from co-word analysis of PD research papers.</p>
<table>
<tr>
    <th>#</th><th>Quadrant</th><th>Label</th>
    <th>Terms</th><th>Est. Papers</th>
    <th>Density</th><th>Centrality</th>
</tr>"""

    for i, (_, row) in enumerate(df.iterrows(), 1):
        qclass = row['quadrant'].lower()
        terms_str = ', '.join(row['terms'][:10])
        if len(row['terms']) > 10:
            terms_str += f' ... (+{len(row["terms"]) - 10})'
        html += f"""
<tr class="{qclass}">
    <td>{i}</td>
    <td>{row['quadrant']}</td>
    <td><b>{row['label']}</b></td>
    <td class="terms">{terms_str}</td>
    <td>{row['estimated_papers']:,}</td>
    <td>{row['density']:.3f}</td>
    <td>{row['centrality']:.3f}</td>
</tr>"""

    html += "</table></body></html>"

    with open(output_path, 'w') as f:
        f.write(html)
    print(f"  Cluster table: {output_path}")


def main():
    output_dir = '/ai/sciai/output/mesh_analysis/'
    os.makedirs(output_dir, exist_ok=True)

    print("Loading cluster data...")
    df = load_clusters()
    print(f"  {len(df)} clusters loaded")

    print("Generating strategic diagram...")
    strategic_diagram(df, os.path.join(output_dir, 'strategic_diagram.html'))

    print("Generating cluster table...")
    cluster_table(df, os.path.join(output_dir, 'cluster_table.html'))

    print("\nDone.")


if __name__ == '__main__':
    main()
