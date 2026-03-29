#!/usr/bin/env python3
"""
mesh_step3_clustering.py

Cluster MeSH terms into topic groups using co-occurrence network analysis.

Usage:
    python3 mesh_step3_clustering.py [--npmi-threshold 0.1] [--min-cluster-size 3]

Requires: networkx, python-louvain (community), psycopg, pandas
"""

import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import networkx as nx
import community as community_louvain
import pandas as pd
from store.db import connect as db_connect


def load_cooccurrence(conn, npmi_threshold=0.1):
    """Load co-occurrence pairs above NPMI threshold."""
    query = """
        SELECT term_a, term_b, co_count, npmi
        FROM ops.mesh_cooccurrence
        WHERE npmi >= %s
        ORDER BY npmi DESC
    """
    with conn.cursor() as cur:
        cur.execute(query, (npmi_threshold,))
        rows = cur.fetchall()
    return pd.DataFrame(rows, columns=['term_a', 'term_b', 'co_count', 'npmi'])


def load_term_stats(conn):
    """Load term frequency statistics."""
    query = "SELECT descriptor, paper_count, major_count FROM ops.mesh_term_stats"
    with conn.cursor() as cur:
        cur.execute(query)
        rows = cur.fetchall()
    return pd.DataFrame(rows, columns=['descriptor', 'paper_count', 'major_count'])


def build_graph(cooc_df):
    """Build weighted graph from co-occurrence data."""
    G = nx.Graph()
    for _, row in cooc_df.iterrows():
        G.add_edge(row['term_a'], row['term_b'],
                    weight=row['npmi'],
                    co_count=row['co_count'])
    return G


def detect_communities(G, resolution=4.0):
    """Run Louvain community detection."""
    partition = community_louvain.best_partition(
        G, weight='weight', resolution=resolution, random_state=42)
    return partition


def compute_callon_metrics(G, partition):
    """
    Compute Callon strategic diagram metrics for each cluster.

    Density = average internal edge weight (cohesion within cluster)
    Centrality = sum of external edge weights (connection to other clusters)
    """
    clusters = {}
    for node, cid in partition.items():
        clusters.setdefault(cid, []).append(node)

    metrics = {}
    for cid, members in clusters.items():
        if len(members) < 2:
            continue

        internal_weights = []
        external_weights = []

        for u, v, data in G.edges(data=True):
            u_in = partition.get(u) == cid
            v_in = partition.get(v) == cid
            w = data.get('weight', 0)

            if u_in and v_in:
                internal_weights.append(w)
            elif u_in or v_in:
                external_weights.append(w)

        density = sum(internal_weights) / len(internal_weights) if internal_weights else 0
        centrality = sum(external_weights)

        metrics[cid] = {
            'cluster_id': cid,
            'size': len(members),
            'terms': sorted(members),
            'density': round(density, 4),
            'centrality': round(centrality, 4),
            'internal_edges': len(internal_weights),
            'external_edges': len(external_weights),
        }

    return metrics


def estimate_paper_counts(conn, cluster_metrics):
    """
    For each cluster, estimate how many papers carry >=2 of the cluster's
    MeSH terms.
    """
    for cid, info in cluster_metrics.items():
        terms = info['terms']
        if len(terms) < 2:
            info['estimated_papers'] = 0
            continue

        placeholders = ','.join(['%s'] * len(terms))
        query = f"""
            SELECT COUNT(DISTINCT pmid) AS paper_count
            FROM (
                SELECT pmid, COUNT(DISTINCT descriptor) AS term_hits
                FROM pubmed.mesh
                WHERE descriptor IN ({placeholders})
                GROUP BY pmid
                HAVING COUNT(DISTINCT descriptor) >= 2
            ) sub
        """
        with conn.cursor() as cur:
            cur.execute(query, terms)
            row = cur.fetchone()
        info['estimated_papers'] = row[0] if row else 0

    return cluster_metrics


def save_results(conn, cluster_metrics):
    """Save cluster results to database."""
    with conn.cursor() as cur:
        cur.execute("""
            CREATE TABLE IF NOT EXISTS ops.mesh_clusters (
                cluster_id INTEGER PRIMARY KEY,
                size INTEGER NOT NULL,
                terms TEXT[] NOT NULL,
                density DOUBLE PRECISION,
                centrality DOUBLE PRECISION,
                internal_edges INTEGER,
                external_edges INTEGER,
                estimated_papers INTEGER,
                quadrant TEXT,
                label TEXT,
                created_at TIMESTAMPTZ DEFAULT NOW()
            )
        """)
        cur.execute("DELETE FROM ops.mesh_clusters")

        # Compute median thresholds once
        densities = [m['density'] for m in cluster_metrics.values()]
        centralities = [m['centrality'] for m in cluster_metrics.values()]
        med_d = sorted(densities)[len(densities) // 2]
        med_c = sorted(centralities)[len(centralities) // 2]

        for cid, info in sorted(cluster_metrics.items(),
                                key=lambda x: x[1]['estimated_papers'],
                                reverse=True):
            if info['density'] >= med_d and info['centrality'] >= med_c:
                quadrant = 'MOTOR'
            elif info['density'] >= med_d and info['centrality'] < med_c:
                quadrant = 'NICHE'
            elif info['density'] < med_d and info['centrality'] >= med_c:
                quadrant = 'BASIC'
            else:
                quadrant = 'EMERGING'

            # Auto-label: top 3 terms by paper count
            label = ' + '.join(info['terms'][:3])

            cur.execute("""
                INSERT INTO ops.mesh_clusters
                    (cluster_id, size, terms, density, centrality,
                     internal_edges, external_edges, estimated_papers,
                     quadrant, label)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """, (cid, info['size'], info['terms'],
                  info['density'], info['centrality'],
                  info['internal_edges'], info['external_edges'],
                  info['estimated_papers'], quadrant, label))

        conn.commit()


def main():
    parser = argparse.ArgumentParser(description='MeSH topic clustering')
    parser.add_argument('--npmi-threshold', type=float, default=0.1,
                        help='Minimum NPMI for edge inclusion (default: 0.1)')
    parser.add_argument('--min-cluster-size', type=int, default=3,
                        help='Minimum terms per cluster (default: 3)')
    parser.add_argument('--resolution', type=float, default=1.0,
                        help='Louvain resolution parameter (higher = more clusters)')
    args = parser.parse_args()

    conn = db_connect()

    print("Loading co-occurrence data...")
    cooc_df = load_cooccurrence(conn, args.npmi_threshold)
    print(f"  {len(cooc_df)} pairs above NPMI threshold {args.npmi_threshold}")

    print("Loading term statistics...")
    term_stats = load_term_stats(conn)
    term_paper_counts = dict(zip(term_stats['descriptor'], term_stats['paper_count']))

    print("Building graph...")
    G = build_graph(cooc_df)
    print(f"  {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    print("Detecting communities (Louvain)...")
    partition = detect_communities(G, args.resolution)
    n_clusters = len(set(partition.values()))
    print(f"  {n_clusters} clusters detected")

    print("Computing Callon metrics (density + centrality)...")
    metrics = compute_callon_metrics(G, partition)

    # Filter small clusters
    metrics = {k: v for k, v in metrics.items()
               if v['size'] >= args.min_cluster_size}
    print(f"  {len(metrics)} clusters with >= {args.min_cluster_size} terms")

    # Sort terms within each cluster by paper count (most popular first)
    for cid, info in metrics.items():
        info['terms'] = sorted(info['terms'],
                               key=lambda t: term_paper_counts.get(t, 0),
                               reverse=True)
        # Update label to top 3 by paper count
        info['label'] = ' + '.join(info['terms'][:3])

    print("Estimating paper counts per cluster...")
    metrics = estimate_paper_counts(conn, metrics)

    print("Saving to ops.mesh_clusters...")
    save_results(conn, metrics)

    # Print summary — read back from DB to get quadrant labels
    print("\n" + "=" * 80)
    print("TOPIC CLUSTERS (sorted by estimated paper count)")
    print("=" * 80)
    with conn.cursor() as cur:
        cur.execute("""
            SELECT cluster_id, size, terms, density, centrality,
                   estimated_papers, quadrant, label
            FROM ops.mesh_clusters
            ORDER BY estimated_papers DESC
        """)
        for cid, size, terms, density, centrality, est_papers, quadrant, label in cur.fetchall():
            print(f"\n  [{quadrant:8s}] Cluster {cid} "
                  f"({size} terms, ~{est_papers:,} papers)")
            print(f"    Density: {density:.3f}  Centrality: {centrality:.3f}")
            print(f"    Terms: {', '.join(terms[:8])}")
            if len(terms) > 8:
                print(f"           ... and {len(terms) - 8} more")

    conn.close()
    print(f"\nDone. Results in ops.mesh_clusters.")


if __name__ == '__main__':
    main()
