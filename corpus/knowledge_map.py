"""
corpus/knowledge_map.py - Data layer for the Knowledge Map panel.

Provides functions to load Areas, Collections, collection detail views,
and scope resolution (cluster_ids → PMIDs).
"""

from typing import Dict, List, Optional, Set, Tuple


def get_all_areas(conn) -> List[Dict]:
    """Load all 15 knowledge areas with their cluster_ids."""
    with conn.cursor() as cur:
        cur.execute("""
            SELECT area_id, name, description, cluster_ids, display_order, color
            FROM ops.knowledge_areas
            ORDER BY display_order
        """)
        return [
            {
                'area_id': r[0],
                'name': r[1],
                'description': r[2],
                'cluster_ids': r[3],
                'display_order': r[4],
                'color': r[5],
            }
            for r in cur.fetchall()
        ]


def get_collections_for_area(conn, cluster_ids: List[int]) -> List[Dict]:
    """Load collection details for a set of cluster_ids."""
    if not cluster_ids:
        return []
    with conn.cursor() as cur:
        cur.execute("""
            SELECT cluster_id, label, terms, estimated_papers, quadrant,
                   density, centrality, size
            FROM ops.mesh_clusters
            WHERE cluster_id = ANY(%s)
            ORDER BY estimated_papers DESC
        """, (cluster_ids,))
        return [
            {
                'cluster_id': r[0],
                'label': r[1],
                'terms': r[2],
                'estimated_papers': r[3],
                'quadrant': r[4],
                'density': r[5],
                'centrality': r[6],
                'n_terms': r[7],
            }
            for r in cur.fetchall()
        ]


def get_collection_detail(conn, cluster_id: int) -> Dict:
    """
    Full detail view for a single collection.

    Returns:
        - cluster info (label, terms, papers, quadrant, density, centrality)
        - mesh_terms: all terms with paper counts
        - year_histogram: papers per 2-year bin (2000-2026)
        - growth_rate: ratio of 2020-2025 vs 2015-2019 papers
        - top_papers: top 20 papers by MeSH overlap with cluster
        - adjacent_collections: collections sharing >5% papers
        - existing_corpora: corpora that use this collection as scope
    """
    with conn.cursor() as cur:
        # Base cluster info
        cur.execute("""
            SELECT cluster_id, label, terms, estimated_papers, quadrant,
                   density, centrality, size
            FROM ops.mesh_clusters
            WHERE cluster_id = %s
        """, (cluster_id,))
        row = cur.fetchone()
        if not row:
            return {}

        info = {
            'cluster_id': row[0],
            'label': row[1],
            'terms': row[2],
            'estimated_papers': row[3],
            'quadrant': row[4],
            'density': row[5],
            'centrality': row[6],
            'n_terms': row[7],
        }

        # MeSH terms with paper counts
        terms = row[2] or []
        if terms:
            placeholders = ','.join(['%s'] * len(terms))
            cur.execute(f"""
                SELECT descriptor, paper_count
                FROM ops.mesh_term_stats
                WHERE descriptor IN ({placeholders})
                ORDER BY paper_count DESC
            """, terms)
            info['mesh_terms'] = [
                {'term': r[0], 'paper_count': r[1]}
                for r in cur.fetchall()
            ]
        else:
            info['mesh_terms'] = []

        # Year histogram (2-year bins, 2000-2026)
        cur.execute("""
            SELECT
                (year / 2) * 2 AS bin_start,
                COUNT(DISTINCT pc.pmid) AS paper_count
            FROM ops.paper_clusters pc
            JOIN pubmed.papers p ON p.pmid = pc.pmid
            WHERE pc.cluster_id = %s
              AND p.year >= 2000 AND p.year <= 2026
            GROUP BY bin_start
            ORDER BY bin_start
        """, (cluster_id,))
        info['year_histogram'] = [
            {'year_bin': f"{r[0]}-{r[0]+1}", 'count': r[1]}
            for r in cur.fetchall()
        ]

        # Growth rate: 2020-2025 vs 2015-2019
        cur.execute("""
            SELECT
                COUNT(DISTINCT CASE WHEN p.year BETWEEN 2015 AND 2019
                                    THEN pc.pmid END) AS period_1,
                COUNT(DISTINCT CASE WHEN p.year BETWEEN 2020 AND 2025
                                    THEN pc.pmid END) AS period_2
            FROM ops.paper_clusters pc
            JOIN pubmed.papers p ON p.pmid = pc.pmid
            WHERE pc.cluster_id = %s
        """, (cluster_id,))
        g = cur.fetchone()
        p1, p2 = g[0] or 0, g[1] or 0
        info['growth_rate'] = round(p2 / p1, 2) if p1 > 0 else None
        info['period_1_count'] = p1
        info['period_2_count'] = p2

        # Top 20 papers by MeSH overlap
        cur.execute("""
            SELECT pc.pmid, p.title, p.year, p.journal, pc.term_overlap
            FROM ops.paper_clusters pc
            JOIN pubmed.papers p ON p.pmid = pc.pmid
            WHERE pc.cluster_id = %s
            ORDER BY pc.term_overlap DESC
            LIMIT 20
        """, (cluster_id,))
        info['top_papers'] = [
            {
                'pmid': r[0],
                'title': r[1],
                'year': r[2],
                'journal': r[3],
                'term_overlap': r[4],
            }
            for r in cur.fetchall()
        ]

        # Adjacent collections (>5% shared papers)
        cur.execute("""
            WITH this_cluster AS (
                SELECT DISTINCT pmid FROM ops.paper_clusters
                WHERE cluster_id = %s
            ),
            overlap AS (
                SELECT
                    pc.cluster_id,
                    COUNT(DISTINCT pc.pmid) AS shared,
                    mc.label,
                    mc.estimated_papers
                FROM ops.paper_clusters pc
                JOIN this_cluster tc ON tc.pmid = pc.pmid
                JOIN ops.mesh_clusters mc ON mc.cluster_id = pc.cluster_id
                WHERE pc.cluster_id != %s
                GROUP BY pc.cluster_id, mc.label, mc.estimated_papers
            )
            SELECT cluster_id, label, shared, estimated_papers,
                   ROUND(100.0 * shared / NULLIF(estimated_papers, 0), 1) AS pct
            FROM overlap
            WHERE 100.0 * shared / NULLIF(estimated_papers, 0) > 5
            ORDER BY shared DESC
        """, (cluster_id, cluster_id))
        info['adjacent_collections'] = [
            {
                'cluster_id': r[0],
                'label': r[1],
                'shared_papers': r[2],
                'total_papers': r[3],
                'overlap_pct': float(r[4]) if r[4] else 0,
            }
            for r in cur.fetchall()
        ]

        # Existing corpora using this collection as scope
        cur.execute("""
            SELECT corpus_id, name, research_question
            FROM reviews.corpus_definitions
            WHERE cluster_ids IS NOT NULL
              AND %s = ANY(cluster_ids)
            ORDER BY corpus_id
        """, (cluster_id,))
        info['existing_corpora'] = [
            {'corpus_id': r[0], 'name': r[1], 'research_question': r[2]}
            for r in cur.fetchall()
        ]

        return info


def get_scope_pmids(conn, cluster_ids: List[int]) -> Set[str]:
    """
    Resolve cluster_ids to a set of PMIDs from ops.paper_clusters.

    Returns set of PMID strings (matching pubmed.papers.pmid type).
    """
    if not cluster_ids:
        return set()
    with conn.cursor() as cur:
        cur.execute("""
            SELECT DISTINCT pmid
            FROM ops.paper_clusters
            WHERE cluster_id = ANY(%s)
        """, (cluster_ids,))
        return {r[0] for r in cur.fetchall()}


def get_scope_paper_count(conn, cluster_ids: List[int]) -> int:
    """Quick count of unique papers in scope (without fetching all PMIDs)."""
    if not cluster_ids:
        return 0
    with conn.cursor() as cur:
        cur.execute("""
            SELECT COUNT(DISTINCT pmid)
            FROM ops.paper_clusters
            WHERE cluster_id = ANY(%s)
        """, (cluster_ids,))
        return cur.fetchone()[0]


def get_area_for_cluster(conn, cluster_id: int) -> Optional[Dict]:
    """Find which area a cluster belongs to."""
    with conn.cursor() as cur:
        cur.execute("""
            SELECT area_id, name, color
            FROM ops.knowledge_areas
            WHERE %s = ANY(cluster_ids)
        """, (cluster_id,))
        row = cur.fetchone()
        if row:
            return {'area_id': row[0], 'name': row[1], 'color': row[2]}
        return None
