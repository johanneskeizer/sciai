#!/usr/bin/env python3
"""
scientist_analytics.py - Query scientists and institutions by research topic

Combines:
- Vector search (semantic similarity to query)
- Author metadata (who wrote the papers)
- Institution data (where they work)
- Publication counts and trends

Example queries:
- "Which scientists work on mitochondrial function and PD?"
- "Top institutions researching alpha-synuclein?"
- "Authors with most papers on LRRK2?"
"""
import os
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional
import logging
from collections import defaultdict


from store import db as dbh
from _infra.config import load_settings
from sentence_transformers import SentenceTransformer
import weaviate
from weaviate.classes.query import MetadataQuery

settings = load_settings()

EMBED_MODEL_NAME = os.getenv("EMBED_MODEL_NAME", "pritamdeka/S-PubMedBert-MS-MARCO")

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("ScientistAnalytics")


class ScientistAnalytics:
    def __init__(self):
        self.model = SentenceTransformer(EMBED_MODEL_NAME)
        self.weaviate_client = None

    def search_papers_by_topic(self, query: str, k: int = 100) -> List[int]:
        """
        Search papers by semantic similarity to query.
        Returns list of paper_ids.
        """
        # Generate query embedding
        vec = self.model.encode([query], normalize_embeddings=True)[0]
        vec_list = vec.tolist() if hasattr(vec, 'tolist') else list(vec)

        # Search in Weaviate
        client = weaviate.connect_to_local()
        try:
            collection = client.collections.get("ClSciAI_Papers")

            response = collection.query.near_vector(
                near_vector=vec_list,
                limit=k,
                return_metadata=MetadataQuery(distance=True)
            )

            paper_ids = []
            for obj in response.objects:
                paper_id = obj.properties.get("paper_id")
                if paper_id:
                    paper_ids.append(paper_id)

            logger.info(f"Found {len(paper_ids)} papers for query: {query}")
            return paper_ids

        finally:
            client.close()

    def get_authors_for_papers(self, paper_ids: List[int]) -> List[Dict[str, Any]]:
        """
        Get authors (normalized) for a list of papers.
        Returns list of {author_id, name, paper_count, papers_in_set, ...}
        """
        if not paper_ids:
            return []

        with dbh.connect() as conn:
            with conn.cursor() as cur:
                # Get PMIDs for paper_ids
                placeholders = ','.join(['%s'] * len(paper_ids))
                cur.execute(f"""
                    SELECT paper_id, pmid
                    FROM pubmed.papers
                    WHERE paper_id IN ({placeholders})
                """, paper_ids)
                pmid_map = {paper_id: pmid for paper_id, pmid in cur.fetchall()}
                pmids = list(pmid_map.values())

                if not pmids:
                    return []

                # Get authors for these papers (via authorships)
                pmid_placeholders = ','.join(['%s'] * len(pmids))
                cur.execute(f"""
                    SELECT
                        an.normalized_author_id,
                        an.canonical_name,
                        an.last_name,
                        an.first_name,
                        an.orcid,
                        an.institution,
                        an.paper_count as total_papers,
                        COUNT(DISTINCT aship.pmid) as papers_in_set,
                        MIN(p.year) as first_year_in_set,
                        MAX(p.year) as latest_year_in_set,
                        STRING_AGG(DISTINCT p.pmid, ',' ORDER BY p.pmid) as pmid_list
                    FROM pubmed.authorships aship
                    JOIN pubmed.author_mapping am ON am.author_id = aship.author_id
                    JOIN pubmed.authors_normalized an ON an.normalized_author_id = am.normalized_author_id
                    JOIN pubmed.papers p ON p.pmid = aship.pmid
                    WHERE aship.pmid IN ({pmid_placeholders})
                    GROUP BY an.normalized_author_id, an.canonical_name, an.last_name, an.first_name, an.orcid, an.institution, an.paper_count
                    ORDER BY papers_in_set DESC, an.paper_count DESC
                """, pmids)

                authors = []
                for row in cur.fetchall():
                    authors.append({
                        'author_id': row[0],
                        'name': row[1],
                        'last_name': row[2],
                        'first_name': row[3],
                        'orcid': row[4],
                        'institution': row[5],
                        'total_papers': row[6],
                        'papers_in_topic': row[7],
                        'first_year': row[8],
                        'latest_year': row[9],
                        'pmids': row[10].split(',') if row[10] else []
                    })

                return authors

    def get_institutions_for_papers(self, paper_ids: List[int]) -> List[Dict[str, Any]]:
        """
        Get institutions for a list of papers.
        Returns list of {institution, paper_count, authors, ...}
        """
        authors = self.get_authors_for_papers(paper_ids)

        # Group by institution
        institution_data = defaultdict(lambda: {
            'paper_count': 0,
            'authors': set(),
            'total_papers': 0
        })

        for author in authors:
            inst = author.get('institution') or 'Unknown'
            institution_data[inst]['paper_count'] += author['papers_in_topic']
            institution_data[inst]['authors'].add(author['name'])
            institution_data[inst]['total_papers'] += author['total_papers']

        # Convert to list
        institutions = []
        for inst, data in institution_data.items():
            institutions.append({
                'institution': inst,
                'papers_in_topic': data['paper_count'],
                'num_authors': len(data['authors']),
                'authors': sorted(data['authors']),
                'total_papers': data['total_papers']
            })

        # Sort by paper count
        institutions.sort(key=lambda x: x['papers_in_topic'], reverse=True)

        return institutions

    def search_by_mesh_terms(self, mesh_terms: List[str], limit: int = 100) -> List[int]:
        """
        Find papers by MeSH terms.
        Returns list of paper_ids.
        """
        with dbh.connect() as conn:
            with conn.cursor() as cur:
                # Build query for multiple MeSH terms (AND logic)
                conditions = []
                params = []

                for term in mesh_terms:
                    conditions.append("EXISTS (SELECT 1 FROM pubmed.mesh m WHERE m.pmid = p.pmid AND m.descriptor ILIKE %s)")
                    params.append(f"%{term}%")

                where_clause = " AND ".join(conditions)

                query = f"""
                    SELECT p.paper_id
                    FROM pubmed.papers p
                    WHERE {where_clause}
                    ORDER BY p.year DESC NULLS LAST
                    LIMIT %s
                """
                params.append(limit)

                cur.execute(query, params)
                paper_ids = [row[0] for row in cur.fetchall()]

                logger.info(f"Found {len(paper_ids)} papers for MeSH terms: {mesh_terms}")
                return paper_ids

    def cluster_by_mesh_cooccurrence(self, paper_ids: List[int], min_cooccurrence: int = 2) -> Dict[str, Any]:
        """
        Cluster papers by MeSH term co-occurrence.
        Returns clusters of papers with common MeSH terms.
        """
        with dbh.connect() as conn:
            with conn.cursor() as cur:
                # Get PMIDs
                placeholders = ','.join(['%s'] * len(paper_ids))
                cur.execute(f"""
                    SELECT paper_id, pmid FROM pubmed.papers WHERE paper_id IN ({placeholders})
                """, paper_ids)
                pmid_map = {pid: pmid for pid, pmid in cur.fetchall()}
                pmids = list(pmid_map.values())

                if not pmids:
                    return {}

                # Get MeSH terms for these papers
                pmid_placeholders = ','.join(['%s'] * len(pmids))
                cur.execute(f"""
                    SELECT descriptor, pmid, is_major
                    FROM pubmed.mesh
                    WHERE pmid IN ({pmid_placeholders})
                    ORDER BY descriptor, pmid
                """, pmids)

                mesh_papers = defaultdict(list)
                for descriptor, pmid, is_major in cur.fetchall():
                    mesh_papers[descriptor].append({
                        'pmid': pmid,
                        'is_major': is_major
                    })

                # Filter by co-occurrence threshold
                clusters = {}
                for descriptor, papers in mesh_papers.items():
                    if len(papers) >= min_cooccurrence:
                        clusters[descriptor] = {
                            'paper_count': len(papers),
                            'major_topic_count': sum(1 for p in papers if p['is_major']),
                            'pmids': [p['pmid'] for p in papers]
                        }

                return clusters

    def report_scientists_by_topic(self, query: str, top_n: int = 20, search_limit: int = 100):
        """
        Generate report: Top scientists working on a topic.
        """
        logger.info(f"Searching for scientists working on: {query}")

        # Search papers
        paper_ids = self.search_papers_by_topic(query, k=search_limit)

        if not paper_ids:
            logger.info("No papers found")
            return

        # Get authors
        authors = self.get_authors_for_papers(paper_ids)

        print(f"\n{'='*80}")
        print(f"TOP {top_n} SCIENTISTS WORKING ON: {query}")
        print(f"{'='*80}\n")
        print(f"Found {len(paper_ids)} relevant papers")
        print(f"Found {len(authors)} unique authors\n")

        for i, author in enumerate(authors[:top_n], 1):
            print(f"{i}. {author['name']}")
            print(f"   Papers on this topic: {author['papers_in_topic']}")
            print(f"   Total career papers: {author['total_papers']}")
            if author['institution']:
                print(f"   Institution: {author['institution']}")
            if author['orcid']:
                print(f"   ORCID: {author['orcid']}")
            print(f"   Years active (in dataset): {author['first_year']}-{author['latest_year']}")
            print()

    def report_institutions_by_topic(self, query: str, top_n: int = 10, search_limit: int = 100):
        """
        Generate report: Top institutions working on a topic.
        """
        logger.info(f"Searching for institutions working on: {query}")

        # Search papers
        paper_ids = self.search_papers_by_topic(query, k=search_limit)

        if not paper_ids:
            logger.info("No papers found")
            return

        # Get institutions
        institutions = self.get_institutions_for_papers(paper_ids)

        print(f"\n{'='*80}")
        print(f"TOP {top_n} INSTITUTIONS WORKING ON: {query}")
        print(f"{'='*80}\n")
        print(f"Found {len(paper_ids)} relevant papers")
        print(f"Found {len(institutions)} institutions\n")

        for i, inst in enumerate(institutions[:top_n], 1):
            print(f"{i}. {inst['institution']}")
            print(f"   Papers on this topic: {inst['papers_in_topic']}")
            print(f"   Number of authors: {inst['num_authors']}")
            print(f"   Total papers (all authors): {inst['total_papers']}")
            print(f"   Sample authors: {', '.join(inst['authors'][:5])}")
            if len(inst['authors']) > 5:
                print(f"   ... and {len(inst['authors']) - 5} more")
            print()


def main():
    """Main entry point."""
    import argparse

    parser = argparse.ArgumentParser(description="Analyze scientists and institutions by topic")
    parser.add_argument("query", help="Research topic query")
    parser.add_argument("--type", choices=["scientists", "institutions", "both"], default="both")
    parser.add_argument("--top-n", type=int, default=20, help="Number of results to show")
    parser.add_argument("--search-limit", type=int, default=100, help="Number of papers to search")

    args = parser.parse_args()

    analytics = ScientistAnalytics()

    if args.type in ("scientists", "both"):
        analytics.report_scientists_by_topic(args.query, top_n=args.top_n, search_limit=args.search_limit)

    if args.type in ("institutions", "both"):
        analytics.report_institutions_by_topic(args.query, top_n=args.top_n, search_limit=args.search_limit)


if __name__ == "__main__":
    main()
