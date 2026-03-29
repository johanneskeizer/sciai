"""
Quick corpus creation for simple keyword-match cases (like Anle138b).

This module provides a simplified interface for creating corpora
based on a single keyword match in title OR abstract.
"""
from __future__ import annotations

from typing import Optional, Dict, Any

from corpus.corpus_manager import CorpusManager, CorpusDefinition
from store.db import connect as db_connect


def create_quick_corpus(
    keyword: str,
    name: Optional[str] = None,
    year_from: Optional[int] = None,
    year_to: Optional[int] = None,
    auto_build: bool = True
) -> int:
    """
    Create corpus from simple keyword match in title OR abstract.

    Args:
        keyword: Term to search for (case-insensitive)
        name: Corpus name (defaults to f"Papers mentioning {keyword}")
        year_from: Optional start year filter
        year_to: Optional end year filter
        auto_build: If True, build the corpus immediately

    Returns:
        corpus_id

    Example:
        corpus_id = create_quick_corpus("anle138b")
        # Creates corpus with all papers having "anle138b" in title or abstract
    """
    if not keyword or not keyword.strip():
        raise ValueError("Keyword cannot be empty")

    keyword = keyword.strip()
    corpus_name = name or f"Papers mentioning '{keyword}'"

    # Create definition with keyword in 'any' field (matches title OR abstract)
    definition = CorpusDefinition(
        name=corpus_name,
        description=f"Quick corpus: papers containing '{keyword}' in title or abstract",
        keyword_any=[keyword],
        year_from=year_from,
        year_to=year_to,
        combine_mode='union'  # No intersection needed for simple keyword search
    )

    # Create and optionally build
    manager = CorpusManager(db_connect)
    corpus_id = manager.create_corpus(definition)

    if auto_build:
        manager.build_corpus(corpus_id)

    return corpus_id


def preview_quick_corpus(
    keyword: str,
    year_from: Optional[int] = None,
    year_to: Optional[int] = None
) -> Dict[str, Any]:
    """
    Preview what a quick corpus would contain without creating it.

    Args:
        keyword: Term to search for
        year_from: Optional start year filter
        year_to: Optional end year filter

    Returns:
        {
            'paper_count': int,
            'sample_papers': [{'pmid', 'title', 'year', 'journal'}, ...],
            'year_distribution': {'2020': 5, '2021': 8, ...}
        }
    """
    if not keyword or not keyword.strip():
        raise ValueError("Keyword cannot be empty")

    keyword = keyword.strip()

    definition = CorpusDefinition(
        name=f"Preview: {keyword}",
        keyword_any=[keyword],
        year_from=year_from,
        year_to=year_to,
        combine_mode='union'
    )

    manager = CorpusManager(db_connect)
    preview = manager.preview_corpus(definition)

    # Add year distribution
    year_dist = {}
    for paper in preview.get('sample_papers', []):
        year = paper.get('year')
        if year:
            year_str = str(year)
            year_dist[year_str] = year_dist.get(year_str, 0) + 1

    preview['year_distribution'] = year_dist

    return preview


def get_quick_corpus_pmids(keyword: str, year_from: Optional[int] = None, year_to: Optional[int] = None) -> list[int]:
    """
    Get PMIDs matching keyword without creating a corpus.

    Useful for one-off searches or previews.

    Args:
        keyword: Term to search for
        year_from: Optional start year filter
        year_to: Optional end year filter

    Returns:
        List of PMIDs
    """
    preview = preview_quick_corpus(keyword, year_from, year_to)
    return preview.get('pmids', [])
