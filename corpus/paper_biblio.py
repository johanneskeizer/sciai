"""
Paper Bibliographical Record Module.

Provides functions to fetch and display complete bibliographical
records for papers from the pubmed schema.
"""
from __future__ import annotations

from typing import Dict, Any, List, Optional
from store.db import connect as db_connect


def get_paper_biblio(pmid: str) -> Optional[Dict[str, Any]]:
    """
    Fetch complete bibliographical record for a paper.

    Args:
        pmid: PubMed ID (string)

    Returns:
        Dict with keys:
            - pmid, title, journal, year, doi, abstract
            - authors: List[{fullname, affiliation, orcid, position}]
            - mesh_terms: List[{descriptor, qualifier, is_major}]
        Or None if paper not found
    """
    with db_connect() as conn:
        with conn.cursor() as cur:
            # Get paper basic info
            cur.execute("""
                SELECT pmid, title, journal, year, doi, abstract
                FROM pubmed.papers
                WHERE pmid = %s
            """, (pmid,))
            row = cur.fetchone()

            if not row:
                return None

            paper = {
                'pmid': row[0],
                'title': row[1],
                'journal': row[2],
                'year': row[3],
                'doi': row[4],
                'abstract': row[5],
                'authors': [],
                'mesh_terms': [],
            }

            # Get authors (simplified - affiliation/position not available in current schema)
            cur.execute("""
                SELECT
                    COALESCE(au.full_name, au.last_name || ' ' || COALESCE(au.fore_name, '')) as fullname,
                    au.orcid
                FROM pubmed.authorships a
                JOIN pubmed.authors au ON a.author_id = au.author_id
                WHERE a.pmid = %s
            """, (pmid,))

            for arow in cur.fetchall():
                paper['authors'].append({
                    'fullname': arow[0],
                    'orcid': arow[1],
                })

            # Get MeSH terms
            cur.execute("""
                SELECT descriptor, qualifier, is_major
                FROM pubmed.mesh
                WHERE pmid = %s
                ORDER BY is_major DESC, descriptor
            """, (pmid,))

            for mrow in cur.fetchall():
                paper['mesh_terms'].append({
                    'descriptor': mrow[0],
                    'qualifier': mrow[1],
                    'is_major': mrow[2],
                })

            return paper


def format_authors_citation(authors: List[Dict[str, Any]], max_authors: int = 3) -> str:
    """
    Format author list for citation display.

    Args:
        authors: List of author dicts with 'fullname'
        max_authors: Maximum authors to show before "et al."

    Returns:
        Formatted author string like "Smith J, Jones A, et al."
    """
    if not authors:
        return "Unknown authors"

    names = [a.get('fullname', 'Unknown') for a in authors if a.get('fullname')]

    if len(names) <= max_authors:
        return ", ".join(names)
    else:
        return ", ".join(names[:max_authors]) + ", et al."


def format_citation(paper: Dict[str, Any]) -> str:
    """
    Format paper as a citation string.

    Returns:
        Citation like "Smith J, et al. (2023). Title. Journal."
    """
    authors = format_authors_citation(paper.get('authors', []))
    year = paper.get('year', 'n.d.')
    title = paper.get('title', 'Untitled')
    journal = paper.get('journal', '')

    parts = [authors]
    if year:
        parts.append(f"({year})")
    parts.append(f"{title}.")
    if journal:
        parts.append(f"{journal}.")

    return " ".join(parts)


def get_pubmed_url(pmid: str) -> str:
    """Get PubMed URL for a paper."""
    return f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"


def get_doi_url(doi: str) -> Optional[str]:
    """Get DOI URL if DOI is available."""
    if not doi:
        return None
    # Clean DOI if it contains URL prefix
    if doi.startswith("http"):
        return doi
    return f"https://doi.org/{doi}"
