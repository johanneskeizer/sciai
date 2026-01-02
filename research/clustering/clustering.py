#!/usr/bin/env python3
"""
clustering.py - Cluster papers by vector similarity and MeSH terms

Provides two main clustering approaches:
1. Vector vicinity clustering - semantic similarity using embeddings
2. MeSH-based clustering - co-occurrence of medical subject headings

Both methods link back to full metadata (authors, institutions, etc.)
"""
import os
import sys
from pathlib import Path
from typing import List, Dict, Any, Tuple
import logging
from collections import defaultdict
import numpy as np


from store import db as dbh
from _infra.config import load_settings
from sentence_transformers import SentenceTransformer
import weaviate
from weaviate.classes.query import MetadataQuery

settings = load_settings()

EMBED_MODEL_NAME = os.getenv("EMBED_MODEL_NAME", "pritamdeka/S-PubMedBert-MS-MARCO")

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("Clustering")


class PaperClusterer:
    def __init__(self):
        self.model = SentenceTransformer(EMBED_MODEL_NAME)

    def cluster_by_vectors(self, paper_ids: List[int] = None, n_clusters: int = 5, method: str = "kmeans") -> Dict[int, List[int]]:
        """
        Cluster papers by vector similarity.

        Args:
            paper_ids: List of paper_ids to cluster (None = use all)
            n_clusters: Number of clusters
            method: "kmeans" or "hierarchical"

        Returns:
            Dict mapping cluster_id -> list of paper_ids
        """
        # Get vectors from Weaviate
        client = weaviate.connect_to_local()
        try:
            collection = client.collections.get("ClSciAI_Papers")

            # Fetch vectors
            if paper_ids:
                # Fetch specific papers
                # Note: This is simplified - in production, batch fetch by paper_id
                logger.warning("Fetching specific paper_ids not yet implemented - using all papers")
                response = collection.query.fetch_objects(limit=10000, include_vector=True)
            else:
                response = collection.query.fetch_objects(limit=10000, include_vector=True)

            vectors = []
            obj_paper_ids = []

            for obj in response.objects:
                if obj.vector:
                    vectors.append(obj.vector)
                    obj_paper_ids.append(obj.properties.get("paper_id"))

            if not vectors:
                logger.error("No vectors found")
                return {}

            vectors_array = np.array(vectors)
            logger.info(f"Clustering {len(vectors)} papers into {n_clusters} clusters...")

            # Perform clustering
            if method == "kmeans":
                from sklearn.cluster import KMeans
                clusterer = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
                labels = clusterer.fit_predict(vectors_array)

            elif method == "hierarchical":
                from sklearn.cluster import AgglomerativeClustering
                clusterer = AgglomerativeClustering(n_clusters=n_clusters)
                labels = clusterer.fit_predict(vectors_array)

            else:
                raise ValueError(f"Unknown method: {method}")

            # Group by cluster
            clusters = defaultdict(list)
            for paper_id, label in zip(obj_paper_ids, labels):
                clusters[int(label)].append(paper_id)

            logger.info(f"Created {len(clusters)} clusters")
            for cluster_id, members in clusters.items():
                logger.info(f"  Cluster {cluster_id}: {len(members)} papers")

            return dict(clusters)

        finally:
            client.close()

    def cluster_by_mesh(self, paper_ids: List[int] = None, min_papers: int = 5) -> Dict[str, List[str]]:
        """
        Cluster papers by MeSH term co-occurrence.

        Returns:
            Dict mapping MeSH_term -> list of PMIDs
        """
        with dbh.connect() as conn:
            with conn.cursor() as cur:
                if paper_ids:
                    # Get PMIDs for paper_ids
                    placeholders = ','.join(['%s'] * len(paper_ids))
                    cur.execute(f"""
                        SELECT pmid FROM pubmed.papers WHERE paper_id IN ({placeholders})
                    """, paper_ids)
                    pmids = [row[0] for row in cur.fetchall()]

                    if not pmids:
                        return {}

                    # Get MeSH terms for these papers
                    pmid_placeholders = ','.join(['%s'] * len(pmids))
                    cur.execute(f"""
                        SELECT descriptor, pmid, is_major
                        FROM pubmed.mesh
                        WHERE pmid IN ({pmid_placeholders})
                        ORDER BY descriptor
                    """, pmids)
                else:
                    # Get all MeSH terms
                    cur.execute("""
                        SELECT descriptor, pmid, is_major
                        FROM pubmed.mesh
                        ORDER BY descriptor
                    """)

                mesh_clusters = defaultdict(list)
                for descriptor, pmid, is_major in cur.fetchall():
                    mesh_clusters[descriptor].append(pmid)

                # Filter by minimum papers
                filtered_clusters = {
                    mesh_term: pmids
                    for mesh_term, pmids in mesh_clusters.items()
                    if len(pmids) >= min_papers
                }

                logger.info(f"Found {len(filtered_clusters)} MeSH clusters (min {min_papers} papers each)")

                # Show top clusters
                sorted_clusters = sorted(filtered_clusters.items(), key=lambda x: len(x[1]), reverse=True)
                for mesh_term, pmids in sorted_clusters[:10]:
                    logger.info(f"  {mesh_term}: {len(pmids)} papers")

                return filtered_clusters

    def get_cluster_metadata(self, cluster_paper_ids: List[int]) -> Dict[str, Any]:
        """
        Get metadata summary for a cluster of papers.

        Returns:
            {
                'paper_count': int,
                'year_range': (min, max),
                'top_authors': [...],
                'top_journals': [...],
                'common_mesh_terms': [...]
            }
        """
        with dbh.connect() as conn:
            with conn.cursor() as cur:
                placeholders = ','.join(['%s'] * len(cluster_paper_ids))

                # Get PMIDs
                cur.execute(f"""
                    SELECT pmid FROM pubmed.papers WHERE paper_id IN ({placeholders})
                """, cluster_paper_ids)
                pmids = [row[0] for row in cur.fetchall()]

                if not pmids:
                    return {}

                pmid_placeholders = ','.join(['%s'] * len(pmids))

                # Year range
                cur.execute(f"""
                    SELECT MIN(year), MAX(year)
                    FROM pubmed.papers
                    WHERE pmid IN ({pmid_placeholders})
                """, pmids)
                min_year, max_year = cur.fetchone()

                # Top authors
                cur.execute(f"""
                    SELECT author_name, COUNT(*) as paper_count
                    FROM pubmed.authorships
                    WHERE pmid IN ({pmid_placeholders})
                    GROUP BY author_name
                    ORDER BY paper_count DESC
                    LIMIT 10
                """, pmids)
                top_authors = [(name, count) for name, count in cur.fetchall()]

                # Top journals
                cur.execute(f"""
                    SELECT journal, COUNT(*) as paper_count
                    FROM pubmed.papers
                    WHERE pmid IN ({pmid_placeholders}) AND journal IS NOT NULL
                    GROUP BY journal
                    ORDER BY paper_count DESC
                    LIMIT 10
                """, pmids)
                top_journals = [(journal, count) for journal, count in cur.fetchall()]

                # Common MeSH terms
                cur.execute(f"""
                    SELECT descriptor, COUNT(*) as paper_count
                    FROM pubmed.mesh
                    WHERE pmid IN ({pmid_placeholders})
                    GROUP BY descriptor
                    ORDER BY paper_count DESC
                    LIMIT 10
                """, pmids)
                common_mesh = [(descriptor, count) for descriptor, count in cur.fetchall()]

                return {
                    'paper_count': len(cluster_paper_ids),
                    'year_range': (min_year, max_year),
                    'top_authors': top_authors,
                    'top_journals': top_journals,
                    'common_mesh_terms': common_mesh
                }

    def analyze_vector_clusters(self, n_clusters: int = 5):
        """
        Perform vector clustering and analyze each cluster.
        """
        logger.info(f"Clustering papers by vector similarity ({n_clusters} clusters)...")
        clusters = self.cluster_by_vectors(n_clusters=n_clusters)

        print(f"\n{'='*80}")
        print(f"VECTOR SIMILARITY CLUSTERING ({n_clusters} clusters)")
        print(f"{'='*80}\n")

        for cluster_id, paper_ids in sorted(clusters.items()):
            print(f"\nCluster {cluster_id + 1}:")
            print(f"  Papers: {len(paper_ids)}")

            metadata = self.get_cluster_metadata(paper_ids)

            if metadata:
                print(f"  Year range: {metadata['year_range'][0]}-{metadata['year_range'][1]}")

                if metadata['common_mesh_terms']:
                    print(f"  Top MeSH terms:")
                    for term, count in metadata['common_mesh_terms'][:5]:
                        print(f"    - {term} ({count} papers)")

                if metadata['top_authors']:
                    print(f"  Top authors:")
                    for author, count in metadata['top_authors'][:3]:
                        print(f"    - {author} ({count} papers)")

    def analyze_mesh_clusters(self, min_papers: int = 10, top_n: int = 20):
        """
        Perform MeSH clustering and show top clusters.
        """
        logger.info(f"Clustering papers by MeSH terms (min {min_papers} papers)...")
        clusters = self.cluster_by_mesh(min_papers=min_papers)

        print(f"\n{'='*80}")
        print(f"MeSH TERM CLUSTERING (Top {top_n} clusters)")
        print(f"{'='*80}\n")

        sorted_clusters = sorted(clusters.items(), key=lambda x: len(x[1]), reverse=True)

        for i, (mesh_term, pmids) in enumerate(sorted_clusters[:top_n], 1):
            print(f"\n{i}. MeSH Term: {mesh_term}")
            print(f"   Papers: {len(pmids)}")

            # Get paper_ids for these PMIDs
            with dbh.connect() as conn:
                with conn.cursor() as cur:
                    pmid_placeholders = ','.join(['%s'] * len(pmids))
                    cur.execute(f"""
                        SELECT paper_id FROM pubmed.papers WHERE pmid IN ({pmid_placeholders})
                    """, pmids)
                    paper_ids = [row[0] for row in cur.fetchall()]

            if paper_ids:
                metadata = self.get_cluster_metadata(paper_ids)
                if metadata:
                    print(f"   Year range: {metadata['year_range'][0]}-{metadata['year_range'][1]}")
                    if metadata['top_authors']:
                        top_author, count = metadata['top_authors'][0]
                        print(f"   Top author: {top_author} ({count} papers)")


def main():
    """Main entry point."""
    import argparse

    parser = argparse.ArgumentParser(description="Cluster papers by vectors or MeSH terms")
    parser.add_argument("--method", choices=["vectors", "mesh", "both"], default="both")
    parser.add_argument("--n-clusters", type=int, default=5, help="Number of vector clusters")
    parser.add_argument("--min-papers", type=int, default=10, help="Min papers for MeSH clusters")

    args = parser.parse_args()

    clusterer = PaperClusterer()

    if args.method in ("vectors", "both"):
        clusterer.analyze_vector_clusters(n_clusters=args.n_clusters)

    if args.method in ("mesh", "both"):
        clusterer.analyze_mesh_clusters(min_papers=args.min_papers)


if __name__ == "__main__":
    main()
