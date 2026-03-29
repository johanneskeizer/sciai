"""
ui/components.py — Shared UI components for the B3 pipeline.

Reusable across Steps 1–4. Each component renders Streamlit widgets
and returns values; no side effects beyond session state.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import streamlit as st


def render_llm_selector(
    key: str,
    default_provider: str = 'deepseek',
    default_model: str = 'deepseek-chat',
    label: str = "Model",
) -> tuple[str, str]:
    """
    Render a compact inline model selector.

    Returns (provider, model) tuple.
    Persists selection in session state under `key`.
    """
    providers = {
        'deepseek': ['deepseek-chat'],
        'anthropic': ['claude-sonnet-4-5', 'claude-opus-4-5'],
        'openai': ['gpt-4o', 'gpt-4o-mini'],
        'kimi': ['moonshot-v1-8k', 'moonshot-v1-32k', 'moonshot-v1-128k'],
    }

    # Initialize from session state or default
    provider_key = f"{key}_provider"
    model_key = f"{key}_model"

    if provider_key not in st.session_state:
        st.session_state[provider_key] = default_provider
    if model_key not in st.session_state:
        st.session_state[model_key] = default_model

    col1, col2 = st.columns([1, 2])
    with col1:
        provider = st.selectbox(
            label,
            options=list(providers.keys()),
            index=list(providers.keys()).index(
                st.session_state[provider_key]
            ),
            key=provider_key,
            label_visibility="collapsed",
        )
    with col2:
        available_models = providers.get(provider, [])
        # If stored model is not in available list for current provider, reset
        current_model = st.session_state.get(model_key)
        if current_model not in available_models:
            st.session_state[model_key] = available_models[0] if available_models else default_model

        model = st.selectbox(
            "Model",
            options=available_models,
            key=model_key,
            label_visibility="collapsed",
        )

    return provider, model


def fetch_paper_metadata(conn, pmids: list) -> list[dict[str, Any]]:
    """
    Batch-fetch paper metadata for display and bibliography rendering.

    Queries pubmed.papers + pubmed.authorships/authors + ops.fulltexts.
    Returns list of dicts (in input order) with keys:
        pmid, title, year, journal, doi, authors (formatted string),
        fulltext_available (bool).
    """
    if not pmids:
        return []

    pmid_strs = [str(p) for p in pmids]

    papers: dict[str, dict] = {}

    with conn.cursor() as cur:
        # 1. Basic paper info
        cur.execute("""
            SELECT pmid, title, journal, year, doi
            FROM pubmed.papers
            WHERE pmid = ANY(%s)
        """, (pmid_strs,))
        for row in cur.fetchall():
            papers[str(row[0])] = {
                'pmid': str(row[0]),
                'title': row[1] or 'Unknown',
                'journal': row[2] or '',
                'year': row[3] or '',
                'doi': row[4] or '',
                'authors': '',
                'fulltext_available': False,
            }

        # 2. Authors (batch, ordered by author_id as proxy for position)
        cur.execute("""
            SELECT a.pmid,
                   COALESCE(au.full_name,
                            au.last_name || ' ' || COALESCE(au.fore_name, ''))
            FROM pubmed.authorships a
            JOIN pubmed.authors au ON a.author_id = au.author_id
            WHERE a.pmid = ANY(%s)
            ORDER BY a.pmid, a.author_id
        """, (pmid_strs,))
        authors_by_pmid: dict[str, list[str]] = defaultdict(list)
        for row in cur.fetchall():
            authors_by_pmid[str(row[0])].append(row[1])

        for pmid_key, names in authors_by_pmid.items():
            if pmid_key in papers:
                if len(names) > 3:
                    papers[pmid_key]['authors'] = ', '.join(names[:3]) + ', et al.'
                else:
                    papers[pmid_key]['authors'] = ', '.join(names)

        # 3. Fulltext availability
        cur.execute("""
            SELECT pmid::text FROM ops.fulltexts
            WHERE pmid::text = ANY(%s) AND path IS NOT NULL
        """, (pmid_strs,))
        for row in cur.fetchall():
            if str(row[0]) in papers:
                papers[str(row[0])]['fulltext_available'] = True

    # Return in input order, skip any not found
    return [papers[str(p)] for p in pmids if str(p) in papers]


def fetch_paper_metadata_as_dict(conn_or_pmids, pmids: list | None = None) -> dict[str, dict[str, Any]]:
    """
    Same as fetch_paper_metadata but returns a dict keyed by PMID string.
    Drop-in replacement for rag.pipeline.fetch_paper_metadata_by_pmid.

    Can be called two ways:
        fetch_paper_metadata_as_dict(conn, pmids)   — uses existing connection
        fetch_paper_metadata_as_dict(pmids)          — opens its own connection
    """
    if pmids is None:
        # Called as fetch_paper_metadata_as_dict(pmids) — no conn provided
        pmid_list = conn_or_pmids
        from store.db import connect
        with connect() as conn:
            rows = fetch_paper_metadata(conn, pmid_list)
    else:
        rows = fetch_paper_metadata(conn_or_pmids, pmids)
    return {str(r['pmid']): r for r in rows}
