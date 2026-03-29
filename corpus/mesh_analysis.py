"""
MeSH Analysis for Corpus Refinement.

Provides tools for analyzing MeSH term distribution in a corpus
and using MeSH hierarchy for precision/recall optimization.
"""
from __future__ import annotations

from typing import List, Dict, Any, Optional, Set, Tuple
from collections import defaultdict
import numpy as np

from store.db import connect as db_connect


# Generic MeSH terms to exclude from analysis (too common to be useful)
GENERIC_MESH_TERMS = {
    'Humans', 'Animals', 'Male', 'Female', 'Adult', 'Aged',
    'Middle Aged', 'Rats', 'Mice', 'Young Adult', 'Adolescent',
    'Child', 'Infant', 'Aged, 80 and over', 'Child, Preschool',
    'RNA, Messenger', 'Cells, Cultured', 'Time Factors',
    'Dose-Response Relationship, Drug', 'Treatment Outcome',
    'Risk Factors', 'Follow-Up Studies', 'Retrospective Studies',
    'Prospective Studies', 'Cross-Sectional Studies', 'Cohort Studies',
    'Disease Models, Animal', 'Rats, Sprague-Dawley', 'Rats, Wistar',
    'Mice, Inbred C57BL', 'Signal Transduction', 'Gene Expression',
}


def get_mesh_frequencies(
    pmids: List[str],
    min_count: int = 10,
    exclude_generic: bool = True
) -> List[Dict[str, Any]]:
    """
    Get MeSH descriptor frequencies for a set of papers.

    Args:
        pmids: List of PMIDs to analyze
        min_count: Minimum occurrence count to include
        exclude_generic: Whether to exclude generic terms

    Returns:
        List of {descriptor, count, percentage}
    """
    if not pmids:
        return []

    exclude_terms = list(GENERIC_MESH_TERMS) if exclude_generic else []

    with db_connect() as conn:
        with conn.cursor() as cur:
            # Get all MeSH descriptors with counts
            cur.execute("""
                SELECT
                    m.descriptor,
                    COUNT(DISTINCT m.pmid) as paper_count
                FROM pubmed.mesh m
                WHERE m.pmid = ANY(%s::text[])
                  AND m.descriptor != ALL(%s)
                GROUP BY m.descriptor
                HAVING COUNT(DISTINCT m.pmid) >= %s
                ORDER BY paper_count DESC
            """, (pmids, exclude_terms, min_count))

            total_papers = len(pmids)
            results = []
            for row in cur.fetchall():
                results.append({
                    'descriptor': row[0],
                    'count': row[1],
                    'percentage': round(100 * row[1] / total_papers, 1),
                })

            return results


def get_mesh_cooccurrence(
    pmids: List[str],
    selected_descriptors: List[str],
    min_cooccurrence: int = 5
) -> Dict[str, Any]:
    """
    Compute co-occurrence matrix for selected MeSH descriptors.

    Args:
        pmids: List of PMIDs to analyze
        selected_descriptors: Descriptors to include in analysis
        min_cooccurrence: Minimum co-occurrence to include edge

    Returns:
        {
            'nodes': [{descriptor, count}],
            'edges': [{source, target, weight}],
            'matrix': {(desc1, desc2): count}
        }
    """
    if not pmids or not selected_descriptors:
        return {'nodes': [], 'edges': [], 'matrix': {}}

    with db_connect() as conn:
        with conn.cursor() as cur:
            # Get papers for each descriptor
            cur.execute("""
                SELECT descriptor, ARRAY_AGG(DISTINCT pmid) as paper_pmids
                FROM pubmed.mesh
                WHERE pmid = ANY(%s::text[])
                  AND descriptor = ANY(%s)
                GROUP BY descriptor
            """, (pmids, selected_descriptors))

            descriptor_papers = {}
            for row in cur.fetchall():
                descriptor_papers[row[0]] = set(row[1])

    # Build nodes
    nodes = []
    for desc in selected_descriptors:
        if desc in descriptor_papers:
            nodes.append({
                'descriptor': desc,
                'count': len(descriptor_papers[desc])
            })

    # Build edges (co-occurrence)
    edges = []
    matrix = {}
    descriptors = list(descriptor_papers.keys())

    for i, desc1 in enumerate(descriptors):
        for desc2 in descriptors[i+1:]:
            overlap = len(descriptor_papers[desc1] & descriptor_papers[desc2])
            if overlap >= min_cooccurrence:
                edges.append({
                    'source': desc1,
                    'target': desc2,
                    'weight': overlap
                })
                matrix[(desc1, desc2)] = overlap
                matrix[(desc2, desc1)] = overlap

    return {
        'nodes': nodes,
        'edges': edges,
        'matrix': matrix
    }


def filter_papers_by_mesh(
    pmids: List[str],
    required_descriptors: List[str],
    mode: str = 'any'  # 'any' (OR) or 'all' (AND)
) -> List[str]:
    """
    Filter papers by MeSH descriptor selection.

    Args:
        pmids: PMIDs to filter
        required_descriptors: MeSH descriptors to filter by
        mode: 'any' = paper has at least one descriptor (OR)
              'all' = paper has all descriptors (AND)

    Returns:
        Filtered list of PMIDs
    """
    if not pmids or not required_descriptors:
        return pmids

    with db_connect() as conn:
        with conn.cursor() as cur:
            if mode == 'all':
                # Paper must have ALL descriptors
                cur.execute("""
                    SELECT pmid
                    FROM pubmed.mesh
                    WHERE pmid = ANY(%s::text[])
                      AND descriptor = ANY(%s)
                    GROUP BY pmid
                    HAVING COUNT(DISTINCT descriptor) = %s
                """, (pmids, required_descriptors, len(required_descriptors)))
            else:
                # Paper must have ANY descriptor
                cur.execute("""
                    SELECT DISTINCT pmid
                    FROM pubmed.mesh
                    WHERE pmid = ANY(%s::text[])
                      AND descriptor = ANY(%s)
                """, (pmids, required_descriptors))

            return [str(row[0]) for row in cur.fetchall()]


def get_papers_with_mesh_details(
    pmids: List[str],
    selected_descriptors: List[str],
    semantic_pmids: Optional[Set[str]] = None,
    limit: int = 100
) -> List[Dict[str, Any]]:
    """
    Get paper details with MeSH matching info and optional semantic boost.

    Args:
        pmids: PMIDs to get details for
        selected_descriptors: Currently selected MeSH descriptors
        semantic_pmids: PMIDs that also matched semantic search (for boost)
        limit: Max papers to return

    Returns:
        List of paper dicts with mesh_matches, semantic_match, and boost_score
    """
    if not pmids:
        return []

    semantic_set = semantic_pmids or set()

    with db_connect() as conn:
        with conn.cursor() as cur:
            # Get papers with their MeSH terms
            cur.execute("""
                SELECT
                    p.pmid,
                    p.title,
                    p.year,
                    p.journal,
                    ARRAY_AGG(DISTINCT m.descriptor) FILTER (WHERE m.descriptor IS NOT NULL) as mesh_terms
                FROM pubmed.papers p
                LEFT JOIN pubmed.mesh m ON p.pmid = m.pmid
                WHERE p.pmid = ANY(%s::text[])
                GROUP BY p.pmid, p.title, p.year, p.journal
            """, (pmids[:limit*2],))  # Fetch extra for ranking

            results = []
            selected_set = set(selected_descriptors)

            for row in cur.fetchall():
                pmid_str = str(row[0])
                mesh_terms = row[4] or []

                # Count matching descriptors
                matching_mesh = [t for t in mesh_terms if t in selected_set]
                mesh_match_count = len(matching_mesh)

                # Check semantic match
                semantic_match = pmid_str in semantic_set

                # Calculate boost score
                # Base: 1 point per MeSH match
                # Bonus: 3 points if also in semantic search
                boost_score = mesh_match_count + (3 if semantic_match else 0)

                results.append({
                    'pmid': pmid_str,
                    'title': row[1],
                    'year': row[2],
                    'journal': row[3],
                    'mesh_terms': mesh_terms,
                    'mesh_matches': matching_mesh,
                    'mesh_match_count': mesh_match_count,
                    'semantic_match': semantic_match,
                    'boost_score': boost_score
                })

            # Sort by boost score (highest first)
            results.sort(key=lambda x: (-x['boost_score'], -x['mesh_match_count'], -(x['year'] or 0)))

            return results[:limit]


def categorize_mesh_term(descriptor: str) -> str:
    """
    Categorize a MeSH term based on common patterns in the descriptor name.
    This is a heuristic approach since we don't have tree numbers.
    """
    descriptor_lower = descriptor.lower()

    # Disease patterns
    if any(kw in descriptor_lower for kw in ['disease', 'syndrome', 'disorder', 'cancer',
        'carcinoma', 'tumor', 'itis', 'osis', 'pathy', 'infection', 'deficiency']):
        return 'Diseases'

    # Chemical/Drug patterns
    if any(kw in descriptor_lower for kw in ['receptor', 'protein', 'enzyme', 'kinase',
        'acid', 'ase', 'inhibitor', 'agonist', 'antagonist', 'drug', 'compound',
        'molecule', 'peptide', 'hormone', 'neurotransmitter', 'vitamin']):
        return 'Chemicals and Drugs'

    # Anatomy patterns
    if any(kw in descriptor_lower for kw in ['brain', 'neuron', 'cell', 'tissue',
        'organ', 'muscle', 'bone', 'blood', 'heart', 'liver', 'kidney', 'lung']):
        return 'Anatomy'

    # Process patterns
    if any(kw in descriptor_lower for kw in ['metabolism', 'signaling', 'pathway',
        'expression', 'regulation', 'apoptosis', 'autophagy', 'oxidation', 'phosphorylation']):
        return 'Phenomena and Processes'

    # Technique patterns
    if any(kw in descriptor_lower for kw in ['therapy', 'treatment', 'imaging',
        'assay', 'analysis', 'measurement', 'test', 'screening']):
        return 'Techniques'

    # Organism patterns
    if any(kw in descriptor_lower for kw in ['mice', 'rats', 'human', 'animal', 'model']):
        return 'Organisms'

    return 'Other'


def build_mesh_hierarchy_graph(
    pmids: List[str],
    selected_descriptors: List[str],
    all_descriptors: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """
    Build a hierarchical graph structure for visualization.

    Groups descriptors by MeSH category (using heuristic categorization).

    Returns:
        {
            'categories': {
                'Diseases': [
                    {'descriptor': '...', 'count': N, 'selected': bool},
                    ...
                ],
                ...
            },
        }
    """
    selected_set = set(selected_descriptors)

    # Group by category using heuristic
    categories = defaultdict(list)
    for desc_info in all_descriptors:
        desc = desc_info['descriptor']
        category = categorize_mesh_term(desc)

        categories[category].append({
            'descriptor': desc,
            'count': desc_info['count'],
            'percentage': desc_info['percentage'],
            'selected': desc in selected_set,
        })

    # Sort each category by count
    for cat in categories:
        categories[cat].sort(key=lambda x: -x['count'])

    return {
        'categories': dict(categories),
        'descriptor_count': len(all_descriptors),
        'selected_count': len(selected_descriptors)
    }


def search_mesh_terms(
    search_text: str,
    limit: int = 50,
    min_papers: int = 5
) -> List[Dict[str, Any]]:
    """
    Search for MeSH terms matching the given text.

    Args:
        search_text: Text to search for (case-insensitive, partial match)
        limit: Maximum number of results
        min_papers: Minimum number of papers with this term

    Returns:
        List of {descriptor, paper_count, category}
    """
    if not search_text or len(search_text) < 2:
        return []

    with db_connect() as conn:
        with conn.cursor() as cur:
            # Search for MeSH terms matching the text
            cur.execute("""
                SELECT
                    descriptor,
                    COUNT(DISTINCT pmid) as paper_count
                FROM pubmed.mesh
                WHERE LOWER(descriptor) LIKE %s
                GROUP BY descriptor
                HAVING COUNT(DISTINCT pmid) >= %s
                ORDER BY paper_count DESC
                LIMIT %s
            """, (f"%{search_text.lower()}%", min_papers, limit))

            results = []
            for row in cur.fetchall():
                results.append({
                    'descriptor': row[0],
                    'paper_count': row[1],
                    'category': categorize_mesh_term(row[0])
                })

            return results


def get_all_mesh_terms(
    min_papers: int = 10,
    limit: int = 1000,
    exclude_generic: bool = True
) -> List[Dict[str, Any]]:
    """
    Get all MeSH terms in the database, ordered by frequency.

    Args:
        min_papers: Minimum number of papers with this term
        limit: Maximum number of terms to return
        exclude_generic: Whether to exclude generic demographic terms

    Returns:
        List of {descriptor, paper_count, category}
    """
    exclude_terms = list(GENERIC_MESH_TERMS) if exclude_generic else []

    with db_connect() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT
                    descriptor,
                    COUNT(DISTINCT pmid) as paper_count
                FROM pubmed.mesh
                WHERE descriptor != ALL(%s)
                GROUP BY descriptor
                HAVING COUNT(DISTINCT pmid) >= %s
                ORDER BY paper_count DESC
                LIMIT %s
            """, (exclude_terms, min_papers, limit))

            results = []
            for row in cur.fetchall():
                results.append({
                    'descriptor': row[0],
                    'paper_count': row[1],
                    'category': categorize_mesh_term(row[0])
                })

            return results


def get_mesh_term_stats() -> Dict[str, Any]:
    """
    Get statistics about MeSH terms in the database.

    Returns:
        {
            'total_terms': int,
            'total_assignments': int,
            'top_categories': {category: count}
        }
    """
    with db_connect() as conn:
        with conn.cursor() as cur:
            # Count unique terms
            cur.execute("SELECT COUNT(DISTINCT descriptor) FROM pubmed.mesh")
            total_terms = cur.fetchone()[0]

            # Count total assignments
            cur.execute("SELECT COUNT(*) FROM pubmed.mesh")
            total_assignments = cur.fetchone()[0]

            # Get top terms for category analysis
            cur.execute("""
                SELECT descriptor, COUNT(DISTINCT pmid) as cnt
                FROM pubmed.mesh
                GROUP BY descriptor
                ORDER BY cnt DESC
                LIMIT 500
            """)

            category_counts = defaultdict(int)
            for row in cur.fetchall():
                category = categorize_mesh_term(row[0])
                category_counts[category] += row[1]

            return {
                'total_terms': total_terms,
                'total_assignments': total_assignments,
                'top_categories': dict(category_counts)
            }
