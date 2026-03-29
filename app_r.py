#!/usr/bin/env python3
"""
SciAI Research Frontend (Restructured)
=======================================
Corpus-centric research interface with:
- Corpus Definition (foundation for all analysis)
- Quick Question (fast single-query answers)
- Research Question (multi-paper synthesis)
- Systematic Review (schema-based extraction)
- Bibliometrics (publication analytics)

Run with: streamlit run app_r.py --server.port 8501
"""
from __future__ import annotations

import os
import json
import datetime as dt
from pathlib import Path
from typing import Optional, List, Dict, Any

import streamlit as st
import pandas as pd

from dotenv import load_dotenv

# Load environment
APP_ROOT = Path(__file__).resolve().parent
load_dotenv(APP_ROOT / ".env")
load_dotenv(APP_ROOT / "_infra" / ".env")  # API keys from infra

from _infra.config import load_settings
from store.db import connect as db_connect
from rag.llm import LLMClient

# Import corpus and review modules
from corpus.corpus_manager import CorpusManager, CorpusDefinition
from corpus.quick_corpus import create_quick_corpus, preview_quick_corpus
from corpus.corpus_clustering import cluster_corpus_papers
from corpus.mesh_analysis import (
    get_mesh_frequencies, get_mesh_cooccurrence,
    filter_papers_by_mesh, get_papers_with_mesh_details,
    build_mesh_hierarchy_graph, search_mesh_terms, get_all_mesh_terms
)
from corpus.paper_biblio import get_paper_biblio, format_citation, get_pubmed_url, get_doi_url
from reviews.extraction_manager import ExtractionManager, estimate_extraction_cost
from reviews.schema_editor import render_field_configurator, clear_field_configuration
from reviews.synthesis_ui import render_synthesis_tab
from reviews.screening import screen_result_set, estimate_screening_cost
from rag.dual_search import search_both_collections, get_chunks_for_pmids, PaperResult
from rag.pipeline import (
    build_sciai_context, validate_citations, process_llm_response,
    make_prompt, PROMPT_TMPL,
)
from ui.components import fetch_paper_metadata_as_dict

# New pipeline UI modules
from ui.knowledge_map import render_knowledge_map_panel
from ui.research_panel import render_research_panel

settings = load_settings()

# =============================================================================
# Page Configuration
# =============================================================================

st.set_page_config(
    page_title="SciAI Research",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =============================================================================
# Session State Initialization
# =============================================================================

def init_session_state():
    """Initialize session state variables."""
    defaults = {
        'active_corpus_id': None,
        'active_corpus_name': None,
        'corpus_preview': None,
        'corpus_pmids': [],
        'corpus_step': 'query',  # 'query', 'explore', 'finalize'
        'corpus_candidates': None,
        'corpus_clusters': None,
        'corpus_mesh_analysis': None,
        'research_mode': 'quick',
        'last_answer': None,
        'paper_results': [],
        'active_schema_id': None,
        'extraction_progress': None,
        'current_panel': 'Corpus Definition',
        'show_paper_detail': None,  # PMID of paper to show in detail
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

init_session_state()


# =============================================================================
# Helper Functions
# =============================================================================

def _get_paper_details_for_pmids(pmids: List) -> List[Dict[str, Any]]:
    """
    Fetch basic paper details for a list of PMIDs.
    Used for displaying semantic-only or keyword-only paper lists.
    """
    if not pmids:
        return []

    from store.db import connect as db_connect

    pmid_strs = [str(p) for p in pmids]

    with db_connect() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT pmid, title, year, journal
                FROM pubmed.papers
                WHERE pmid = ANY(%s::text[])
            """, (pmid_strs,))

            papers = []
            for row in cur.fetchall():
                papers.append({
                    'pmid': row[0],
                    'title': row[1],
                    'year': row[2],
                    'journal': row[3]
                })

            return papers


def _get_paper_details_with_abstracts(pmids: List) -> List[Dict[str, Any]]:
    """Fetch paper details including abstracts (for AI screening)."""
    if not pmids:
        return []

    from store.db import connect as db_connect

    pmid_strs = [str(p) for p in pmids]

    with db_connect() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT pmid, title, year, journal, abstract
                FROM pubmed.papers
                WHERE pmid = ANY(%s::text[])
            """, (pmid_strs,))

            papers = []
            for row in cur.fetchall():
                papers.append({
                    'pmid': row[0],
                    'title': row[1],
                    'year': row[2],
                    'journal': row[3],
                    'abstract': row[4],
                })

            return papers


# =============================================================================
# Paper Bibliographical Record Display (Modal Dialog)
# =============================================================================

@st.dialog("Paper Details", width="large")
def _show_paper_dialog(pmid: str):
    """
    Modal dialog showing paper bibliographical details.
    Opens as a popup overlay, doesn't affect main page state.
    """
    paper = get_paper_biblio(str(pmid))
    if not paper:
        st.warning(f"Paper {pmid} not found in database")
        return

    # Header with PMID
    st.markdown(f"### PMID {pmid}")

    # Main info
    st.markdown(f"**{paper.get('title', 'No title')}**")

    # Authors
    authors = paper.get('authors', [])
    if authors:
        author_names = [a.get('fullname', '?') for a in authors]
        st.markdown(f"*{', '.join(author_names)}*")

    # Journal, Year
    meta_parts = []
    if paper.get('journal'):
        meta_parts.append(paper['journal'])
    if paper.get('year'):
        meta_parts.append(f"({paper['year']})")
    if meta_parts:
        st.markdown(" ".join(meta_parts))

    # Links
    link_col1, link_col2, link_col3 = st.columns(3)
    with link_col1:
        pubmed_url = get_pubmed_url(str(pmid))
        st.markdown(f"[PubMed]({pubmed_url})")
    with link_col2:
        if paper.get('doi'):
            doi_url = get_doi_url(paper['doi'])
            st.markdown(f"[DOI]({doi_url})")
    with link_col3:
        # Full text link (check if available)
        ft_pmids = st.session_state.get('_fulltext_pmids_cache', set())
        if str(pmid) in ft_pmids:
            st.markdown("Full Text Available")
        elif paper.get('doi'):
            st.caption(f"DOI: {paper['doi']}")

    # Abstract
    if paper.get('abstract'):
        with st.expander("Abstract", expanded=True):
            st.markdown(paper['abstract'])

    # Authors with ORCID links
    if authors and any(a.get('orcid') for a in authors):
        with st.expander("Authors & ORCID"):
            for i, a in enumerate(authors, 1):
                name = a.get('fullname', 'Unknown')
                orcid = a.get('orcid', '')
                line = f"{i}. **{name}**"
                if orcid:
                    line += f" ([ORCID](https://orcid.org/{orcid}))"
                st.markdown(line)

    # MeSH terms
    mesh_terms = paper.get('mesh_terms', [])
    if mesh_terms:
        with st.expander(f"MeSH Terms ({len(mesh_terms)})"):
            major = [m for m in mesh_terms if m.get('is_major')]
            minor = [m for m in mesh_terms if not m.get('is_major')]

            if major:
                st.markdown("**Major Topics:**")
                for m in major:
                    qual = f" / {m['qualifier']}" if m.get('qualifier') else ""
                    st.markdown(f"- {m['descriptor']}{qual}")

            if minor:
                st.markdown("**Other Terms:**")
                terms_text = ", ".join([m['descriptor'] for m in minor])
                st.caption(terms_text)


def render_paper_detail_dialog():
    """
    Check if a paper detail should be shown and open the dialog.
    Call this at the top of the main content area.
    """
    pmid = st.session_state.get('show_paper_detail')
    if pmid:
        _show_paper_dialog(str(pmid))
        # Clear after showing (dialog handles its own state)
        st.session_state['show_paper_detail'] = None


# =============================================================================
# Common Output Components: Metadata & Bibliography
# =============================================================================

def render_llm_settings(key_prefix: str = "llm") -> Dict[str, Any]:
    """
    Render editable LLM settings section before request submission.

    Returns a dict with: provider, k_papers, similarity_threshold, max_tokens
    """
    with st.expander("⚙️ LLM & Search Settings", expanded=False):
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            provider = st.selectbox(
                "LLM Provider",
                ["deepseek", "anthropic", "openai", "kimi"],
                key=f"{key_prefix}_provider",
                help="Language model for generating answers"
            )

        with col2:
            k_papers = st.slider(
                "Papers to retrieve (k)",
                min_value=5, max_value=100, value=20,
                key=f"{key_prefix}_k",
                help="Number of papers to search and include"
            )

        with col3:
            similarity_threshold = st.slider(
                "Similarity threshold",
                min_value=0.0, max_value=1.0, value=0.3, step=0.05,
                key=f"{key_prefix}_similarity",
                help="Minimum similarity score for semantic matches"
            )

        with col4:
            max_tokens = st.number_input(
                "Max output tokens",
                min_value=500, max_value=8000, value=2000, step=500,
                key=f"{key_prefix}_max_tokens",
                help="Maximum tokens for LLM response"
            )

    return {
        'provider': provider,
        'k_papers': k_papers,
        'similarity_threshold': similarity_threshold,
        'max_tokens': max_tokens
    }


def render_output_metadata(
    settings: Dict[str, Any],
    context_tokens: int = 0,
    output_tokens: int = 0,
    key_prefix: str = "meta"
):
    """
    Render metadata section showing LLM settings and token usage.

    Args:
        settings: Dict with provider, k_papers, similarity_threshold, max_tokens
        context_tokens: Number of tokens in context (if available)
        output_tokens: Number of tokens in output (if available)
    """
    st.markdown("#### Metadata")
    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.metric("LLM", settings.get('provider', 'unknown'))
    with col2:
        st.metric("k (papers)", settings.get('k_papers', 0))
    with col3:
        st.metric("Sim. threshold", f"{settings.get('similarity_threshold', 0):.2f}")
    with col4:
        st.metric("Context tokens", f"{context_tokens:,}" if context_tokens else "—")
    with col5:
        st.metric("Output tokens", f"{output_tokens:,}" if output_tokens else "—")


def render_bibliography(
    papers: List[Dict[str, Any]],
    key_prefix: str = "biblio",
    show_fulltext_link: bool = True
):
    """
    Render a formatted bibliography section with links.

    Each paper dict should have: pmid, title, authors, journal, year, doi (optional)

    Args:
        papers: List of paper metadata dicts
        key_prefix: Unique key prefix for widgets
        show_fulltext_link: Whether to show fulltext link (based on DOI)
    """
    if not papers:
        st.info("No papers to display")
        return

    st.markdown("#### Bibliography")

    # Create table header
    st.markdown("""
| Title | Authors | Journal/Year | PMID |
|-------|---------|--------------|------|""")

    for i, paper in enumerate(papers):
        pmid = str(paper.get('pmid', ''))
        title = paper.get('title', 'Unknown title')
        authors = paper.get('authors', '')
        journal = paper.get('journal', '')
        year = paper.get('year', '')
        doi = paper.get('doi', '')

        # Format authors (truncate if too many)
        author_list = authors.split(', ') if authors else []
        if len(author_list) > 3:
            author_str = ', '.join(author_list[:3]) + ' et al.'
        else:
            author_str = authors or '—'

        # Build links
        pubmed_link = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else ""
        doi_link = f"https://doi.org/{doi}" if doi else ""

        # Title with fulltext link
        if show_fulltext_link and doi_link:
            title_cell = f"[{title[:60]}{'...' if len(title) > 60 else ''}]({doi_link})"
        else:
            title_cell = title[:60] + ('...' if len(title) > 60 else '')

        # PMID link
        pmid_cell = f"[{pmid}]({pubmed_link})" if pmid else "—"

        # Journal/Year
        journal_year = f"{journal}, {year}" if journal and year else (journal or str(year) or "—")

        st.markdown(f"| {title_cell} | {author_str} | {journal_year} | {pmid_cell} |")


def render_bibliography_cards(
    papers: List[Dict[str, Any]],
    key_prefix: str = "biblio_cards",
    show_fulltext_link: bool = True
):
    """
    Render bibliography in requested format: Title | Authors | Journal/Year | PMID
    Title links to fulltext (DOI), PMID links to PubMed.

    Args:
        papers: List of paper metadata dicts
        key_prefix: Unique key prefix for widgets
        show_fulltext_link: Whether to show fulltext link
    """
    if not papers:
        st.info("No papers to display")
        return

    st.markdown("#### Bibliography")

    for i, paper in enumerate(papers, 1):
        pmid = str(paper.get('pmid', ''))
        title = paper.get('title', 'Unknown title')
        authors = paper.get('authors', '')
        journal = paper.get('journal', '')
        year = paper.get('year', '')
        doi = paper.get('doi', '')

        # Format authors (truncate if too many)
        author_list = authors.split(', ') if authors else []
        if len(author_list) > 3:
            author_str = ', '.join(author_list[:3]) + ' et al.'
        else:
            author_str = authors or ''

        # Build links
        pubmed_link = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else ""
        doi_link = f"https://doi.org/{doi}" if doi else ""

        # PMID: linked to PubMed
        pmid_display = f"[PMID:{pmid}]({pubmed_link})" if pubmed_link else f"PMID:{pmid}"

        # Journal/Year
        journal_year = f"*{journal}*, {year}" if journal and year else (f"*{journal}*" if journal else str(year) or "")

        # Numbered entry: [N] Authors (Year). Title. Journal. PMID
        parts = [f"[{i}]"]
        if author_str:
            parts.append(f"{author_str} ({year}).")
        if doi_link:
            parts.append(f"[{title}]({doi_link}).")
        else:
            parts.append(f"{title}.")
        if journal:
            parts.append(f"{journal_year}.")
        parts.append(pmid_display)

        st.markdown(" ".join(parts))


def save_output_to_file(
    query: str,
    answer: str,
    settings: Dict[str, Any],
    papers: List[Dict[str, Any]],
    output_type: str = "quick_question",
    context_tokens: int = 0,
    output_tokens: int = 0
) -> str:
    """
    Save output to a markdown file in /ai/sciai/output.

    Returns the filepath of the saved file.
    """
    import datetime
    output_dir = Path("/ai/sciai/output")
    output_dir.mkdir(exist_ok=True)

    # Generate filename with timestamp
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_query = "".join(c if c.isalnum() or c in " -_" else "" for c in query[:50]).strip().replace(" ", "_")
    filename = f"{output_type}_{timestamp}_{safe_query}.md"
    filepath = output_dir / filename

    # Build markdown content
    content = []

    # Header
    content.append(f"# {output_type.replace('_', ' ').title()}")
    content.append(f"\n**Date:** {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    # Metadata section
    content.append("## Metadata\n")
    content.append(f"| Parameter | Value |")
    content.append(f"|-----------|-------|")
    content.append(f"| LLM Provider | {settings.get('provider', 'unknown')} |")
    content.append(f"| Papers (k) | {settings.get('k_papers', 0)} |")
    content.append(f"| Similarity Threshold | {settings.get('similarity_threshold', 0):.2f} |")
    content.append(f"| Max Tokens | {settings.get('max_tokens', 0)} |")
    content.append(f"| Context Tokens | {context_tokens:,} |")
    content.append(f"| Output Tokens | {output_tokens:,} |")
    content.append("")

    # Query
    content.append("## Query\n")
    content.append(query)
    content.append("")

    # Answer
    content.append("## Answer\n")
    content.append(answer)
    content.append("")

    # Bibliography
    if papers:
        content.append("## Bibliography\n")
        for paper in papers:
            pmid = paper.get('pmid', '')
            title = paper.get('title', 'Unknown title')
            authors = paper.get('authors', '')
            journal = paper.get('journal', '')
            year = paper.get('year', '')
            doi = paper.get('doi', '')

            # Format authors
            author_list = authors.split(', ') if authors else []
            if len(author_list) > 3:
                author_str = ', '.join(author_list[:3]) + ' et al.'
            else:
                author_str = authors or 'Unknown authors'

            # Links
            pubmed_link = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else ""
            doi_link = f"https://doi.org/{doi}" if doi else ""

            links = []
            if pubmed_link:
                links.append(f"[PubMed]({pubmed_link})")
            if doi_link:
                links.append(f"[Full Text]({doi_link})")
            link_str = " | ".join(links)

            content.append(f"- **{author_str}** ({year}). {title}. *{journal}*. {link_str}")

    # Write file
    filepath.write_text("\n".join(content), encoding="utf-8")

    return str(filepath)


def render_save_button(
    query: str,
    answer: str,
    settings: Dict[str, Any],
    papers: List[Dict[str, Any]],
    output_type: str = "quick_question",
    context_tokens: int = 0,
    output_tokens: int = 0,
    key_prefix: str = "save"
):
    """
    Render a save button that saves the output to a file.
    """
    col1, col2 = st.columns([1, 5])
    with col1:
        if st.button("💾 Save Output", key=f"{key_prefix}_save_btn", type="secondary"):
            try:
                filepath = save_output_to_file(
                    query=query,
                    answer=answer,
                    settings=settings,
                    papers=papers,
                    output_type=output_type,
                    context_tokens=context_tokens,
                    output_tokens=output_tokens
                )
                st.success(f"Saved to: {filepath}")
            except Exception as e:
                st.error(f"Save failed: {e}")
    with col2:
        st.caption("Save output with metadata and bibliography to /ai/sciai/output/")


def make_pmid_clickable(pmid: str, key_suffix: str = "") -> bool:
    """
    Render a clickable PMID button. Returns True if clicked.

    Usage:
        if make_pmid_clickable(paper['pmid'], key_suffix=f"row_{i}"):
            _show_paper_dialog(paper['pmid'])
    """
    return st.button(
        str(pmid),
        key=f"pmid_btn_{pmid}_{key_suffix}",
        help=f"View details for PMID {pmid}",
        type="secondary"
    )


def render_papers_table(
    papers: List[Dict[str, Any]],
    key_prefix: str = "papers",
    show_columns: List[str] = None,
    max_rows: int = 50,
    allow_selection: bool = True,
    all_papers_pmids: List[int] = None,
    corpus_pmids: List[int] = None
):
    """
    Render a table of papers with clickable PMIDs, selection capability, and pagination.

    Args:
        papers: List of paper dicts (must have 'pmid', optionally 'title', 'year', 'journal')
        key_prefix: Unique prefix for widget keys
        show_columns: Which columns to show (default: pmid, title, year, journal)
        max_rows: Maximum rows per page
        allow_selection: Whether to show checkboxes for selecting papers to add to corpus
        all_papers_pmids: Optional list of ALL paper PMIDs (for Select All functionality)
        corpus_pmids: Optional list of PMIDs already in corpus database (unchecking adds to excluded_pmids)
    """
    if not papers:
        st.info("No papers to display")
        return

    if show_columns is None:
        show_columns = ['pmid', 'title', 'year', 'journal']

    # Full-text availability lookup (cached in session state)
    ft_cache_key = '_fulltext_pmids_cache'
    if ft_cache_key not in st.session_state:
        try:
            with db_connect() as conn:
                with conn.cursor() as cur:
                    cur.execute("""
                        SELECT DISTINCT df.paper_id
                        FROM docs.files df
                        WHERE df.path IS NOT NULL
                          AND (df.status IS NULL OR df.status NOT IN
                               ('unchunkable','error_read','error_extract','misnamed_pdf','landing_page_pending'))
                    """)
                    ft_paper_ids = {str(row[0]) for row in cur.fetchall()}
                    # Also map pmid -> has_fulltext
                    cur.execute("""
                        SELECT DISTINCT p.pmid
                        FROM docs.files df
                        JOIN pubmed.papers p ON df.paper_id::bigint = p.paper_id
                        WHERE df.path IS NOT NULL
                          AND (df.status IS NULL OR df.status NOT IN
                               ('unchunkable','error_read','error_extract','misnamed_pdf','landing_page_pending'))
                    """)
                    st.session_state[ft_cache_key] = {str(row[0]) for row in cur.fetchall()}
        except Exception:
            st.session_state[ft_cache_key] = set()
    ft_pmids = st.session_state[ft_cache_key]

    # Pagination state
    page_key = f"{key_prefix}_page"
    if page_key not in st.session_state:
        st.session_state[page_key] = 0

    current_page = st.session_state[page_key]
    total_papers = len(papers)
    total_pages = (total_papers + max_rows - 1) // max_rows

    # Calculate display range
    start_idx = current_page * max_rows
    end_idx = min(start_idx + max_rows, total_papers)
    display_papers = papers[start_idx:end_idx]

    # Top controls: pagination info and Select All
    if allow_selection or total_papers > max_rows:
        ctrl_cols = st.columns([3, 2, 2])
        with ctrl_cols[0]:
            if total_papers > max_rows:
                st.caption(f"Showing {start_idx + 1}-{end_idx} of {total_papers} papers (Page {current_page + 1}/{total_pages})")
            else:
                st.caption(f"Showing {total_papers} papers")

        with ctrl_cols[1]:
            if allow_selection:
                # Get current manual selection state
                added_pmids = st.session_state.get('added_pmids', set())
                excluded_pmids = st.session_state.get('excluded_pmids', set())
                corpus_pmids_set = set(str(p) for p in (corpus_pmids or []))

                # Determine all PMIDs for Select All
                all_pmids_for_select = all_papers_pmids if all_papers_pmids else [str(p.get('pmid', '')) for p in papers]
                all_pmids_set = set(str(p) for p in all_pmids_for_select)

                # Count selected (in added_pmids OR (in corpus AND not excluded))
                selected_in_this_set = set()
                for pmid in all_pmids_set:
                    if pmid in added_pmids or (pmid in corpus_pmids_set and pmid not in excluded_pmids):
                        selected_in_this_set.add(pmid)
                not_selected_count = len(all_pmids_set - selected_in_this_set)

                # Show Select All / Deselect All buttons
                sel_cols = st.columns(2)
                with sel_cols[0]:
                    if not_selected_count > 0:
                        if st.button(f"Select All ({len(all_pmids_set)})", key=f"{key_prefix}_select_all", type="primary"):
                            if 'added_pmids' not in st.session_state:
                                st.session_state['added_pmids'] = set()
                            if 'excluded_pmids' not in st.session_state:
                                st.session_state['excluded_pmids'] = set()
                            for pmid in all_pmids_set:
                                # Remove from excluded if it was excluded
                                st.session_state['excluded_pmids'].discard(str(pmid))
                                # Add to added if not in corpus
                                if str(pmid) not in corpus_pmids_set:
                                    st.session_state['added_pmids'].add(str(pmid))
                            st.success(f"Selected {not_selected_count} papers")
                            st.rerun()
                    else:
                        st.caption("✅ All selected")
                with sel_cols[1]:
                    if selected_in_this_set:
                        if st.button(f"Deselect All ({len(selected_in_this_set)})", key=f"{key_prefix}_deselect_all"):
                            if 'excluded_pmids' not in st.session_state:
                                st.session_state['excluded_pmids'] = set()
                            for pmid in all_pmids_set:
                                # Remove from added if manually added
                                st.session_state['added_pmids'].discard(str(pmid))
                                # Add to excluded if it's a corpus paper
                                if str(pmid) in corpus_pmids_set:
                                    st.session_state['excluded_pmids'].add(str(pmid))
                            st.info(f"Marked {len(selected_in_this_set)} papers for removal")
                            st.rerun()

        with ctrl_cols[2]:
            if total_papers > max_rows:
                # Pagination controls
                nav_cols = st.columns(3)
                with nav_cols[0]:
                    if current_page > 0:
                        if st.button("◀ Prev", key=f"{key_prefix}_prev"):
                            st.session_state[page_key] = current_page - 1
                            st.rerun()
                with nav_cols[1]:
                    st.caption(f"{current_page + 1}/{total_pages}")
                with nav_cols[2]:
                    if current_page < total_pages - 1:
                        if st.button("Next ▶", key=f"{key_prefix}_next"):
                            st.session_state[page_key] = current_page + 1
                            st.rerun()

    # Get current manual selection state
    added_pmids = st.session_state.get('added_pmids', set())

    # Selection controls
    if allow_selection:
        st.caption("✓ = Click PMID to view details | ☐ = Select to add to corpus")

    # Create header — columns: [Select] # PMID Title Year Journal FT
    if allow_selection:
        cols = st.columns([0.4, 0.3, 0.9, 4.5, 0.6, 1.8, 0.3])
        with cols[0]:
            st.markdown("**Sel**")
        with cols[1]:
            st.markdown("**#**")
        with cols[2]:
            st.markdown("**PMID**")
        with cols[3]:
            st.markdown("**Title**")
        with cols[4]:
            st.markdown("**Year**")
        with cols[5]:
            st.markdown("**Journal**")
        with cols[6]:
            st.markdown("**FT**")
    else:
        cols = st.columns([0.3, 0.9, 4.5, 0.6, 1.8, 0.3] if 'journal' in show_columns else [0.3, 0.9, 5.5, 0.6, 0.3])
        with cols[0]:
            st.markdown("**#**")
        with cols[1]:
            st.markdown("**PMID**")
        with cols[2]:
            st.markdown("**Title**")
        with cols[3]:
            st.markdown("**Year**")
        if 'journal' in show_columns:
            with cols[4]:
                st.markdown("**Journal**")
            with cols[5]:
                st.markdown("**FT**")
        else:
            with cols[4]:
                st.markdown("**FT**")

    # Track selection changes for this render
    newly_selected = []
    newly_deselected = []
    newly_excluded = []  # For corpus papers that should be deleted
    newly_reincluded = []  # For corpus papers that were excluded but now re-included

    # Build set of corpus PMIDs for faster lookup
    corpus_pmids_set = set(str(p) for p in (corpus_pmids or []))
    excluded_pmids = st.session_state.get('excluded_pmids', set())

    # Render rows
    for i, paper in enumerate(display_papers):
        row_idx = start_idx + i  # Unique index across pages
        pmid = str(paper.get('pmid', ''))
        is_already_added = pmid in added_pmids
        is_in_corpus = pmid in corpus_pmids_set
        is_excluded = pmid in excluded_pmids

        # Paper should be checked if: it's manually added OR (it's in corpus AND not excluded)
        should_be_checked = is_already_added or (is_in_corpus and not is_excluded)

        row_num = start_idx + i + 1  # 1-based row number
        has_ft = pmid in ft_pmids

        if allow_selection:
            cols = st.columns([0.4, 0.3, 0.9, 4.5, 0.6, 1.8, 0.3])

            with cols[0]:
                checked = st.checkbox("", key=f"{key_prefix}_sel_{row_idx}",
                                      value=should_be_checked, help="Add/remove from corpus")
                if checked and not should_be_checked:
                    if is_in_corpus and is_excluded:
                        newly_reincluded.append(pmid)
                    else:
                        newly_selected.append(pmid)
                elif not checked and should_be_checked:
                    if is_in_corpus:
                        newly_excluded.append(pmid)
                    if is_already_added:
                        newly_deselected.append(pmid)

            with cols[1]:
                st.caption(str(row_num))

            with cols[2]:
                if st.button(pmid, key=f"{key_prefix}_pmid_{row_idx}", help="View details"):
                    _show_paper_dialog(pmid)

            with cols[3]:
                title = paper.get('title', 'No title')
                if len(title) > 70:
                    title = title[:70] + "..."
                st.caption(title)

            with cols[4]:
                st.caption(str(paper.get('year', '')))

            with cols[5]:
                journal = paper.get('journal', '')
                if len(journal) > 20:
                    journal = journal[:20] + "..."
                st.caption(journal)

            with cols[6]:
                st.caption("FT" if has_ft else "")
        else:
            cols = st.columns([0.3, 0.9, 4.5, 0.6, 1.8, 0.3] if 'journal' in show_columns else [0.3, 0.9, 5.5, 0.6, 0.3])

            with cols[0]:
                st.caption(str(row_num))

            with cols[1]:
                if st.button(pmid, key=f"{key_prefix}_pmid_{row_idx}", help="View details"):
                    _show_paper_dialog(pmid)

            with cols[2]:
                title = paper.get('title', 'No title')
                if len(title) > 80:
                    title = title[:80] + "..."
                st.caption(title)

            with cols[3]:
                st.caption(str(paper.get('year', '')))

            if 'journal' in show_columns:
                with cols[4]:
                    journal = paper.get('journal', '')
                    if len(journal) > 25:
                        journal = journal[:25] + "..."
                    st.caption(journal)
                with cols[5]:
                    st.caption("FT" if has_ft else "")
            else:
                with cols[4]:
                    st.caption("FT" if has_ft else "")

    # Handle selection changes
    if allow_selection and (newly_selected or newly_deselected or newly_excluded or newly_reincluded):
        if 'added_pmids' not in st.session_state:
            st.session_state['added_pmids'] = set()
        if 'excluded_pmids' not in st.session_state:
            st.session_state['excluded_pmids'] = set()

        # Add newly selected (papers not in corpus that user wants to add)
        for pmid in newly_selected:
            st.session_state['added_pmids'].add(pmid)

        # Remove deselected (papers that were manually added but now unchecked)
        for pmid in newly_deselected:
            st.session_state['added_pmids'].discard(pmid)

        # Add corpus papers to excluded list (will be deleted on save)
        for pmid in newly_excluded:
            st.session_state['excluded_pmids'].add(pmid)

        # Re-include papers that were excluded (remove from excluded list)
        for pmid in newly_reincluded:
            st.session_state['excluded_pmids'].discard(pmid)

        # Show feedback (no rerun - let Streamlit handle naturally to avoid blocking button clicks)
        total_removed = len(newly_deselected) + len(newly_excluded)
        total_added = len(newly_selected) + len(newly_reincluded)
        if total_added and total_removed:
            st.info(f"Added/restored {total_added}, marked {total_removed} for removal")
        elif total_added:
            st.success(f"Added/restored {total_added} paper(s) to corpus")
        else:
            st.info(f"Marked {total_removed} paper(s) for removal")

# =============================================================================
# Sidebar Navigation
# =============================================================================

st.sidebar.title("SciAI Research")
st.sidebar.caption("Knowledge-driven research pipeline")

# Panel selection — Research first (default), then Knowledge Map
panels = [
    "Research",
    "Knowledge Map",
    "Legacy",
]

# Handle navigation requests (must be before widget creation)
nav_request = st.session_state.pop('_nav_request', None)
default_index = 0
if nav_request and nav_request in panels:
    default_index = panels.index(nav_request)
    # Delete widget key so radio uses index parameter
    if 'nav_panel' in st.session_state:
        del st.session_state['nav_panel']
elif 'nav_panel' in st.session_state and st.session_state['nav_panel'] in panels:
    default_index = panels.index(st.session_state['nav_panel'])

panel = st.sidebar.radio(
    "Panel",
    panels,
    index=default_index,
    key="nav_panel",
    label_visibility="collapsed"
)
st.session_state['current_panel'] = panel

# =============================================================================
# Active Corpus Display (single active corpus at a time)
# =============================================================================
st.sidebar.divider()

# Fetch current corpus info
_sidebar_manager = CorpusManager(db_connect)
current_corpus_id = st.session_state.get('active_corpus_id')

if current_corpus_id:
    # Show active corpus as display (not selector)
    corpus_info = _sidebar_manager.get_corpus(current_corpus_id)
    if corpus_info:
        _sidebar_count = _sidebar_manager.get_paper_count(current_corpus_id)
        st.sidebar.markdown(f"**Active corpus:** {corpus_info['name']}")
        st.sidebar.caption(f"{_sidebar_count} papers | {corpus_info.get('extracted_count', 0) or 0} extracted")

        # Change corpus button - navigates to corpus management
        if st.sidebar.button("Change corpus", key="change_corpus_btn", use_container_width=True):
            st.info("Use the Research panel → Systematic Review to build a corpus.")
    else:
        # Corpus no longer exists - clear it
        st.session_state['active_corpus_id'] = None
        st.session_state['active_corpus_name'] = None
        st.session_state['corpus_pmids'] = []
        st.rerun()
else:
    # No active corpus
    st.sidebar.markdown("**Active corpus:** None")
    st.sidebar.caption("Use Research → Systematic Review to build a corpus")

# =============================================================================
# Panel: Corpus Definition (Redesigned per 20260224 spec)
# =============================================================================

def render_corpus_definition_panel():
    """Main entry point — routes to management table or corpus editor."""
    corpus_editor_id = st.session_state.get('corpus_editor_open')
    if corpus_editor_id:
        _render_corpus_editor(corpus_editor_id)
    else:
        _render_corpus_management()


# =============================================================================
# Section 0: Corpus Management Panel
# =============================================================================

def _render_corpus_management():
    """Corpus repository with hierarchical tree display + Create New / Split."""
    st.markdown("## Corpus Builder")

    manager = CorpusManager(db_connect)

    # --- Create New Corpus form ---
    create_key = 'cb_creating_new'
    if st.session_state.get(create_key):
        _render_create_corpus_form(manager)
        return

    # --- Split panel ---
    split_key = 'cb_splitting_corpus_id'
    if st.session_state.get(split_key):
        _render_split_panel(manager, st.session_state[split_key])
        return

    # --- Re-sync panel ---
    resync_key = 'cb_resyncing_corpus_id'
    if st.session_state.get(resync_key):
        _render_resync_panel(manager, st.session_state[resync_key])
        return

    corpora = manager.list_corpora_tree()

    # Edit-in-place form
    edit_key = 'cb_editing_meta_id'
    editing_meta_id = st.session_state.get(edit_key)

    if not corpora:
        st.info("No corpora yet.")
    else:
        # Table header
        hdr = st.columns([3.0, 3.0, 0.8, 3.2])
        hdr[0].markdown("**Corpus Name**")
        hdr[1].markdown("**Research Question**")
        hdr[2].markdown("**Papers**")
        hdr[3].markdown("**Actions**")

        for c in corpora:
            cid = c['corpus_id']
            depth = c.get('depth', 0)
            rq = (c.get('research_question') or '')
            rq_display = (rq[:80] + '...') if len(rq) > 80 else rq
            paper_count = c.get('paper_count', 0)

            # Indentation for tree display
            indent = "\u00A0\u00A0\u00A0\u00A0" * depth
            name_display = f"{indent}{'>' if depth == 0 else '>'} {c['name']}"

            if editing_meta_id == cid:
                st.markdown("---")
                new_name = st.text_input("Name", value=c['name'], key=f"cb_edit_name_{cid}")
                new_rq = st.text_area("Research Question", value=rq, key=f"cb_edit_rq_{cid}", height=68)
                ec1, ec2 = st.columns(2)
                with ec1:
                    if st.button("Save", key=f"cb_meta_save_{cid}", type="primary"):
                        corpus_data = manager.get_corpus(cid)
                        if corpus_data:
                            defn = _corpus_data_to_definition(corpus_data)
                            defn.name = new_name
                            defn.research_question = new_rq or None
                            manager.update_corpus_definition(cid, defn)
                        st.session_state[edit_key] = None
                        st.rerun()
                with ec2:
                    if st.button("Cancel", key=f"cb_meta_cancel_{cid}"):
                        st.session_state[edit_key] = None
                        st.rerun()
                st.markdown("---")
                continue

            is_child = c.get('parent_corpus_id') is not None
            cols = st.columns([3.0, 3.0, 0.8, 3.2])
            with cols[0]:
                st.markdown(f"**{name_display}**")
            with cols[1]:
                st.caption(rq_display or "\u2014")
            with cols[2]:
                st.markdown(str(paper_count))
            with cols[3]:
                if is_child:
                    bc1, bc2, bc3, bc4, bc5 = st.columns(5)
                else:
                    bc1, bc2, bc3, bc4 = st.columns(4)
                with bc1:
                    if st.button("Select", key=f"cb_select_{cid}", type="primary"):
                        st.session_state['corpus_editor_open'] = cid
                        st.session_state['active_corpus_id'] = cid
                        st.session_state['active_corpus_name'] = c['name']
                        st.session_state['corpus_pmids'] = manager.get_corpus_papers(cid)
                        for k in ['cb_keyword_results', 'cb_semantic_results',
                                   'cb_kw_executed', 'cb_sem_executed']:
                            st.session_state.pop(k, None)
                        st.rerun()
                with bc2:
                    if st.button("Edit", key=f"cb_edit_{cid}"):
                        st.session_state[edit_key] = cid
                        st.rerun()
                with bc3:
                    if st.button("Split", key=f"cb_split_{cid}"):
                        st.session_state[split_key] = cid
                        st.rerun()
                with bc4:
                    if st.button("Del", key=f"cb_del_{cid}", type="secondary"):
                        st.session_state[f'cb_confirm_delete_{cid}'] = True
                if is_child:
                    with bc5:
                        if st.button("Sync", key=f"cb_resync_{cid}"):
                            st.session_state[resync_key] = cid
                            st.rerun()

            # Split config provenance for child corpora
            sc = c.get('split_config')
            if is_child and sc:
                parent_row = next(
                    (pc for pc in corpora if pc['corpus_id'] == c['parent_corpus_id']),
                    None
                )
                parent_name = parent_row['name'] if parent_row else 'unknown'
                parent_now = parent_row.get('paper_count', '?') if parent_row else '?'
                split_date = sc.get('created_at', '')[:10]
                count_at_split = sc.get('paper_count_at_split', '?')
                prov_indent = "\u00A0\u00A0\u00A0\u00A0" * depth
                st.caption(
                    f"{prov_indent}Split from **{parent_name}** on {split_date}"
                    f" \u00B7 Parent had {count_at_split} papers then, {parent_now} now"
                )

            # Delete confirmation with children warning
            if st.session_state.get(f'cb_confirm_delete_{cid}'):
                children_count = manager.get_children_count(cid)
                if children_count > 0:
                    st.warning(
                        f"This corpus has **{children_count}** sub-corpora. "
                        f"Deleting it will also delete all sub-corpora. Continue?"
                    )
                else:
                    st.warning(
                        f"Delete corpus **{c['name']}** ({paper_count} papers)? "
                        f"This cannot be undone."
                    )
                dc1, dc2 = st.columns(2)
                with dc1:
                    if st.button("Yes, delete", key=f"cb_del_yes_{cid}", type="primary"):
                        manager.delete_corpus(cid)
                        if st.session_state.get('active_corpus_id') == cid:
                            st.session_state['active_corpus_id'] = None
                            st.session_state['active_corpus_name'] = None
                            st.session_state['corpus_pmids'] = []
                        st.session_state.pop(f'cb_confirm_delete_{cid}', None)
                        st.rerun()
                with dc2:
                    if st.button("No, cancel", key=f"cb_del_no_{cid}"):
                        st.session_state.pop(f'cb_confirm_delete_{cid}', None)
                        st.rerun()

    st.markdown("---")
    if st.button("Create New Corpus", type="primary"):
        st.session_state[create_key] = True
        st.rerun()


def _render_create_corpus_form(manager: CorpusManager):
    """Create new corpus form — name (required) + RQ (required)."""
    st.markdown("### Create New Corpus")

    corpus_name = st.text_input("Corpus Name *", key="cb_new_name")
    corpus_rq = st.text_area(
        "Research Question *", key="cb_new_rq", height=68,
        placeholder="e.g., What is the therapeutic potential of GLP-1 receptor agonists for Parkinson's disease?"
    )

    c1, c2 = st.columns(2)
    with c1:
        if st.button("Save", key="cb_new_save", type="primary"):
            if not corpus_name:
                st.error("Corpus name is required.")
            elif not corpus_rq:
                st.error("Research question is required.")
            else:
                defn = CorpusDefinition(
                    name=corpus_name,
                    research_question=corpus_rq,
                    combine_mode='intersection',
                )
                cid = manager.create_corpus(defn)
                # Open in editor immediately
                st.session_state['corpus_editor_open'] = cid
                st.session_state['active_corpus_id'] = cid
                st.session_state['active_corpus_name'] = corpus_name
                st.session_state['corpus_pmids'] = []
                st.session_state.pop('cb_creating_new', None)
                st.session_state.pop('cb_new_name', None)
                st.session_state.pop('cb_new_rq', None)
                st.rerun()
    with c2:
        if st.button("Cancel", key="cb_new_cancel"):
            st.session_state.pop('cb_creating_new', None)
            st.session_state.pop('cb_new_name', None)
            st.session_state.pop('cb_new_rq', None)
            st.rerun()


def _render_split_panel(manager: CorpusManager, parent_corpus_id: int):
    """Filter/Split panel: filter papers from parent corpus to create child corpus."""
    corpus_data = manager.get_corpus(parent_corpus_id)
    if not corpus_data:
        st.error("Parent corpus not found.")
        st.session_state.pop('cb_splitting_corpus_id', None)
        return

    parent_name = corpus_data['name']
    parent_count = manager.get_paper_count(parent_corpus_id)

    st.markdown(f"### Split corpus: {parent_name} ({parent_count} papers)")

    # Child corpus metadata
    child_name = st.text_input("New Corpus Name *", key="split_child_name")
    child_rq = st.text_area("Research Question *", key="split_child_rq", height=68)

    st.markdown("#### Filter Controls")
    st.caption("All active filters are combined with AND logic.")

    # --- Publication Type filter ---
    available_pub_types = manager.get_corpus_pub_types(parent_corpus_id)
    selected_pub_types = st.multiselect(
        "Publication Type",
        options=available_pub_types,
        key="split_pub_types",
        help="Filter by PubMed publication types (e.g., Review, Clinical Trial)"
    )

    # --- Year Range filter ---
    col_yr1, col_yr2 = st.columns(2)
    with col_yr1:
        year_from = st.number_input("Year from", min_value=1900, max_value=2030,
                                    value=None, key="split_year_from",
                                    help="Minimum publication year (inclusive)")
    with col_yr2:
        year_to = st.number_input("Year to", min_value=1900, max_value=2030,
                                  value=None, key="split_year_to",
                                  help="Maximum publication year (inclusive)")

    # --- Full Text Available ---
    ft_only = st.checkbox("Full text available only", key="split_ft_only",
                          help="Only include papers with downloadable full text")

    # --- Journal filter ---
    journal_contains = st.text_input("Journal (contains)", key="split_journal",
                                     help="e.g., 'Nature' matches Nature Neuroscience, etc.")

    # Check if at least one filter is active
    any_filter_active = bool(
        selected_pub_types or year_from or year_to or ft_only or journal_contains
    )

    # --- Preview ---
    if any_filter_active:
        preview_count = manager.count_split_preview(
            corpus_id=parent_corpus_id,
            pub_types=selected_pub_types or None,
            year_from=int(year_from) if year_from else None,
            year_to=int(year_to) if year_to else None,
            ft_only=ft_only,
            journal_contains=journal_contains or None,
        )
        if preview_count == 0:
            st.warning("No papers match these filters.")
        else:
            st.info(f"**{preview_count}** papers match these filters.")
    else:
        st.caption("Set at least one filter to preview matching papers.")

    # --- Action buttons ---
    st.markdown("---")
    col_create, col_cancel = st.columns(2)
    with col_create:
        if st.button("Create Sub-corpus", key="split_create", type="primary"):
            if not child_name:
                st.error("Corpus name is required.")
            elif not child_rq:
                st.error("Research question is required.")
            elif not any_filter_active:
                st.error("At least one filter must be active.")
            else:
                child_id, count = manager.create_child_corpus(
                    parent_corpus_id=parent_corpus_id,
                    name=child_name,
                    research_question=child_rq,
                    pub_types=selected_pub_types or None,
                    year_from=int(year_from) if year_from else None,
                    year_to=int(year_to) if year_to else None,
                    ft_only=ft_only,
                    journal_contains=journal_contains or None,
                )
                st.success(f"Sub-corpus '{child_name}' created with {count} papers.")
                # Clear split state and return to tree
                st.session_state.pop('cb_splitting_corpus_id', None)
                for k in ['split_child_name', 'split_child_rq', 'split_pub_types',
                           'split_year_from', 'split_year_to', 'split_ft_only',
                           'split_journal']:
                    st.session_state.pop(k, None)
                st.rerun()
    with col_cancel:
        if st.button("Cancel", key="split_cancel"):
            st.session_state.pop('cb_splitting_corpus_id', None)
            st.rerun()


def _render_resync_panel(manager: CorpusManager, child_corpus_id: int):
    """Re-sync a child corpus against its parent using stored split filters."""
    child_data = manager.get_corpus(child_corpus_id)
    if not child_data:
        st.error("Corpus not found.")
        st.session_state.pop('cb_resyncing_corpus_id', None)
        return

    child_name = child_data['name']
    parent_id = child_data.get('parent_corpus_id')
    parent_data = manager.get_corpus(parent_id) if parent_id else None
    parent_name = parent_data['name'] if parent_data else "unknown"

    st.markdown(f"### Re-sync: {child_name}")

    # Check for split_config
    if not child_data.get('split_config'):
        st.warning(
            "Split configuration not available for this corpus. "
            "It was created before split tracking was implemented. "
            "Please re-create the split manually."
        )
        if st.button("Back", key="resync_back"):
            st.session_state.pop('cb_resyncing_corpus_id', None)
            st.rerun()
        return

    # Show split config info
    sc = child_data['split_config']
    filters = sc.get('filters', {})
    filter_parts = []
    if filters.get('pub_type'):
        filter_parts.append(f"Publication types: {', '.join(filters['pub_type'])}")
    if filters.get('year_from') or filters.get('year_to'):
        yr = f"{filters.get('year_from', '...')}\u2013{filters.get('year_to', '...')}"
        filter_parts.append(f"Years: {yr}")
    if filters.get('fulltext_only'):
        filter_parts.append("Full text only")
    if filters.get('journal_contains'):
        filter_parts.append(f"Journal contains: {filters['journal_contains']}")

    st.caption(
        f"Split from **{parent_name}** on {sc.get('created_at', '')[:10]}  \n"
        f"Filters: {'; '.join(filter_parts) if filter_parts else 'none'}"
    )

    # Compute diff
    try:
        diff = manager.resync_child_corpus(child_corpus_id, dry_run=True)
    except ValueError as e:
        st.error(str(e))
        if st.button("Back", key="resync_back_err"):
            st.session_state.pop('cb_resyncing_corpus_id', None)
            st.rerun()
        return

    if diff.get('already_in_sync'):
        st.success("No changes \u2014 child corpus is already in sync with parent.")
        if st.button("OK", key="resync_ok"):
            st.session_state.pop('cb_resyncing_corpus_id', None)
            st.rerun()
        return

    # Show impact
    n_add = len(diff['to_add'])
    n_remove = len(diff['to_remove'])
    n_extractions = diff['extractions_to_delete']

    st.markdown(f'Re-sync **"{child_name}"** from **"{parent_name}"**?')
    st.markdown(
        "This will:\n"
        "- Re-apply the original split filters to the current parent corpus\n"
        "- Add papers in parent (matching filters) that are not yet in child\n"
        "- Remove papers from child that are no longer in parent\n"
        "- Preserve all existing extractions for papers that remain\n"
        "- Delete extractions for papers removed from child"
    )

    mc1, mc2, mc3 = st.columns(3)
    mc1.metric("Papers to add", n_add)
    mc2.metric("Papers to remove", n_remove)
    mc3.metric("Extractions to delete", n_extractions)

    if n_remove > 0 and n_remove >= manager.get_paper_count(child_corpus_id):
        st.warning(
            "Re-sync would remove **all** papers from the child corpus. "
            "Are you sure?"
        )

    col_resync, col_cancel = st.columns(2)
    with col_resync:
        if st.button("Re-sync", key="resync_execute", type="primary"):
            result = manager.resync_child_corpus(child_corpus_id, dry_run=False)
            st.success(
                f"Re-sync complete. {len(result['to_add'])} papers added, "
                f"{len(result['to_remove'])} removed, "
                f"{result['extractions_to_delete']} extractions deleted."
            )
            # Refresh active corpus if it was the one we resynced
            if st.session_state.get('active_corpus_id') == child_corpus_id:
                st.session_state['corpus_pmids'] = manager.get_corpus_papers(child_corpus_id)
            st.session_state.pop('cb_resyncing_corpus_id', None)
            st.rerun()
    with col_cancel:
        if st.button("Cancel", key="resync_cancel"):
            st.session_state.pop('cb_resyncing_corpus_id', None)
            st.rerun()


# =============================================================================
# Section 1: Corpus Editor
# =============================================================================

def _render_corpus_editor(corpus_id: int):
    """Full corpus editor: header, search, paper lists, optional panels."""
    manager = CorpusManager(db_connect)
    corpus_data = manager.get_corpus(corpus_id)
    if not corpus_data:
        st.error("Corpus not found.")
        st.session_state.pop('corpus_editor_open', None)
        return

    # --- Header: always visible ---
    col_back, col_title = st.columns([1, 5])
    with col_back:
        if st.button("← Back", key="cb_back"):
            st.session_state.pop('corpus_editor_open', None)
            # Clear search state
            for k in ['cb_keyword_results', 'cb_semantic_results',
                       'cb_kw_executed', 'cb_sem_executed',
                       'cb_selected_tab', 'cb_corpus_clusters']:
                st.session_state.pop(k, None)
            # Clear screening results
            for sk in list(st.session_state.keys()):
                if sk.startswith('screen_kw_') or sk.startswith('screen_sem_'):
                    st.session_state.pop(sk, None)
            st.rerun()
    with col_title:
        st.markdown(f"## {corpus_data['name']}")

    # Research question — always visible
    rq = corpus_data.get('research_question') or ''
    if rq:
        st.info(f"**Research Question:** {rq}")
    else:
        st.warning("No research question set. Use the management panel to add one.")

    # Paper count from DB (authoritative)
    paper_count = manager.get_paper_count(corpus_id)
    st.metric("Papers in Corpus", paper_count)
    if paper_count > 80:
        st.warning(
            f"This corpus has {paper_count} papers. Synthesis quality degrades "
            "above ~80 papers. Consider splitting into sub-corpora."
        )

    # --- Section 2: Search Controls ---
    _render_search_controls(corpus_id, corpus_data, manager)

    st.markdown("---")

    # --- Section 3: Paper List Area ---
    _render_paper_list_area(corpus_id, manager, paper_count, corpus_data)

    # --- Sections 4-5: Optional Panels ---
    st.markdown("---")
    opt_tab1, opt_tab2 = st.tabs(["Mapping", "MeSH"])
    with opt_tab1:
        _render_mapping_panel(corpus_id, manager)
    with opt_tab2:
        _render_mesh_panel(corpus_id, manager)


# =============================================================================
# Section 2: Search Controls
# =============================================================================

def _render_search_controls(corpus_id: int, corpus_data: dict, manager: CorpusManager):
    """Keyword + semantic search with separate execution buttons."""
    st.markdown("### Search")

    # Restore saved params from DB
    saved_kw = corpus_data.get('keyword_query') or ''
    saved_sq = corpus_data.get('semantic_query') or ''
    saved_th = corpus_data.get('semantic_threshold') or 0.5

    # Pre-populate if not set
    if 'cb_keyword_input' not in st.session_state:
        st.session_state['cb_keyword_input'] = saved_kw
    if 'cb_semantic_input' not in st.session_state:
        st.session_state['cb_semantic_input'] = saved_sq
    if 'cb_threshold' not in st.session_state:
        st.session_state['cb_threshold'] = saved_th

    # --- 2a: Keyword Search ---
    st.markdown("**Boolean Keyword Search**")
    keyword_query = st.text_area(
        "Keyword query", height=80, key="cb_keyword_input",
        placeholder='(nicotine OR smoking) AND neuroprotection NOT cancer',
        label_visibility="collapsed",
        help="AND, OR, NOT operators. Field prefixes: title:, abstract:, mesh:. Quoted phrases."
    )

    # --- 2b: Semantic Search ---
    st.markdown("**Semantic Search**")
    semantic_query = st.text_area(
        "Semantic query", height=80, key="cb_semantic_input",
        placeholder="Neuroprotective mechanisms of nicotinic receptor activation in Parkinson's disease",
        label_visibility="collapsed"
    )
    threshold = 0.5
    if semantic_query:
        threshold = st.slider(
            "Similarity threshold", 0.0, 1.0, key="cb_threshold", step=0.05,
            help="Higher = more precise, fewer results."
        )

    # --- Search buttons ---
    btn_cols = st.columns(3)
    with btn_cols[0]:
        kw_clicked = st.button("Search Keywords", key="cb_search_kw",
                               type="primary", disabled=not keyword_query,
                               use_container_width=True)
    with btn_cols[1]:
        sem_clicked = st.button("Search Semantic", key="cb_search_sem",
                                type="primary", disabled=not semantic_query,
                                use_container_width=True)
    with btn_cols[2]:
        both_have_values = bool(keyword_query) and bool(semantic_query)
        both_clicked = st.button("Search Both", key="cb_search_both",
                                 type="primary",
                                 disabled=not both_have_values,
                                 use_container_width=True)

    # --- Execute searches ---
    if kw_clicked or both_clicked:
        if keyword_query:
            with st.spinner("Running keyword search..."):
                kw_results = manager.search_keywords(keyword_query)
                st.session_state['cb_keyword_results'] = kw_results
                st.session_state['cb_kw_executed'] = True
                manager.save_search_params(corpus_id, keyword_query=keyword_query)
                st.toast(f"Keyword search: {len(kw_results)} results")
                # Clear stale screening results for keyword tab
                st.session_state.pop(f"screen_kw_{corpus_id}", None)

    if sem_clicked or both_clicked:
        if semantic_query:
            with st.spinner("Running semantic search..."):
                sem_results = manager.search_semantic(semantic_query, threshold)
                st.session_state['cb_semantic_results'] = sem_results
                st.session_state['cb_sem_executed'] = True
                manager.save_search_params(corpus_id, semantic_query=semantic_query,
                                           semantic_threshold=threshold)
                st.toast(f"Semantic search: {len(sem_results)} results")
                # Clear stale screening results for semantic tab
                st.session_state.pop(f"screen_sem_{corpus_id}", None)

    if kw_clicked or sem_clicked or both_clicked:
        st.rerun()


# =============================================================================
# Section 3: AI Screening Controls
# =============================================================================

def _render_screening_controls(pmids: List, research_question: str,
                               screen_key: str, widget_suffix: str):
    """Render AI screening button and execute screening on click.

    Args:
        pmids: List of PMIDs to screen
        research_question: Corpus research question for relevance assessment
        screen_key: Session state key for storing screening results
        widget_suffix: Unique suffix for widget keys (e.g. 'kw_26')
    """
    if not research_question:
        st.caption("Set a research question on the corpus to enable AI screening.")
        return
    if not pmids:
        return

    screening_results = st.session_state.get(screen_key)
    cost = estimate_screening_cost(len(pmids))

    scr_cols = st.columns([3, 1.5, 1.5])
    with scr_cols[0]:
        screen_btn = st.button(
            f"AI Screen for Relevance ({len(pmids)} papers)",
            key=f"screen_btn_{widget_suffix}",
            help=(f"Est. cost: ${cost['est_cost']:.3f} "
                  f"({cost['n_batches']} batch{'es' if cost['n_batches'] > 1 else ''})"),
        )
    with scr_cols[1]:
        if screening_results:
            n_rel = sum(1 for v in screening_results.values() if v['verdict'] == 'relevant')
            n_mar = sum(1 for v in screening_results.values() if v['verdict'] == 'marginal')
            n_off = sum(1 for v in screening_results.values() if v['verdict'] == 'off_topic')
            st.caption(f"Screened: {n_rel} relevant, {n_mar} marginal, {n_off} off-topic")
    with scr_cols[2]:
        if screening_results:
            if st.button("Clear Screening", key=f"clear_screen_{widget_suffix}"):
                st.session_state.pop(screen_key, None)
                st.rerun()

    if screen_btn:
        papers_with_abs = _get_paper_details_with_abstracts(pmids)
        if not papers_with_abs:
            st.warning("Could not fetch paper details for screening.")
            return
        progress_bar = st.progress(0.0, text="Starting AI screening...")

        def _update_progress(pct, text):
            progress_bar.progress(min(pct, 1.0), text=text)

        llm = LLMClient(provider='deepseek')
        results = screen_result_set(
            papers_with_abs, research_question, llm,
            progress_callback=_update_progress,
        )
        st.session_state[screen_key] = results
        st.rerun()


# =============================================================================
# Section 3: Paper List Area
# =============================================================================

def _render_paper_list_area(corpus_id: int, manager: CorpusManager,
                            paper_count: int, corpus_data: Dict[str, Any] = None):
    """Tabbed paper lists: Current Corpus, Keyword, Semantic, Intersection."""
    st.markdown("### Papers")

    kw_executed = st.session_state.get('cb_kw_executed', False)
    sem_executed = st.session_state.get('cb_sem_executed', False)
    kw_results = st.session_state.get('cb_keyword_results', set())
    sem_results = st.session_state.get('cb_semantic_results', {})

    # Get current corpus PMIDs for 3g filtering
    corpus_pmids_set = set(str(p) for p in manager.get_corpus_papers(corpus_id))

    # Filter results against corpus (Section 3g)
    kw_filtered = kw_results - corpus_pmids_set if kw_results else set()
    sem_filtered = {k: v for k, v in sem_results.items() if k not in corpus_pmids_set} if sem_results else {}

    # Intersection (only when both executed)
    intersection = set()
    if kw_executed and sem_executed:
        intersection = kw_filtered & set(sem_filtered.keys())

    # Build tab list with counts
    tab_names = [f"Current Corpus ({paper_count})"]
    if kw_executed:
        tab_names.append(f"Keyword Results ({len(kw_filtered)})")
    if sem_executed:
        tab_names.append(f"Semantic Results ({len(sem_filtered)})")
    if kw_executed and sem_executed:
        tab_names.append(f"Intersection ({len(intersection)})")

    tabs = st.tabs(tab_names)
    tab_idx = 0

    # --- Current Corpus tab ---
    with tabs[tab_idx]:
        if paper_count == 0:
            st.info("No papers in corpus yet. Use search to find and add papers.")
        else:
            papers = manager.get_corpus_papers_detailed(corpus_id)
            _cb_paper_list(papers, "cb_corpus", corpus_id=corpus_id, show_remove=True)
    tab_idx += 1

    # Research question for screening
    research_question = ((corpus_data or {}).get('research_question') or '').strip()

    # --- Keyword Results tab ---
    if kw_executed:
        with tabs[tab_idx]:
            if not kw_filtered:
                if kw_results:
                    st.info("All keyword results are already in the corpus.")
                else:
                    st.info("No results found.")
            else:
                screen_key = f"screen_kw_{corpus_id}"
                screening_results = st.session_state.get(screen_key)
                _render_screening_controls(
                    list(kw_filtered), research_question, screen_key,
                    f"kw_{corpus_id}"
                )
                papers = _get_paper_details_for_pmids(list(kw_filtered))
                _cb_paper_list(papers, "cb_kw", corpus_id=corpus_id,
                               show_add=True, screening_results=screening_results)
        tab_idx += 1

    # --- Semantic Results tab ---
    if sem_executed:
        with tabs[tab_idx]:
            if not sem_filtered:
                if sem_results:
                    st.info("All semantic results are already in the corpus.")
                else:
                    st.info("No results found.")
            else:
                screen_key = f"screen_sem_{corpus_id}"
                screening_results = st.session_state.get(screen_key)
                _render_screening_controls(
                    list(sem_filtered.keys()), research_question, screen_key,
                    f"sem_{corpus_id}"
                )
                papers = _get_paper_details_for_pmids(list(sem_filtered.keys()))
                _cb_paper_list(papers, "cb_sem", corpus_id=corpus_id,
                               show_add=True, screening_results=screening_results)
        tab_idx += 1

    # --- Intersection tab ---
    if kw_executed and sem_executed:
        with tabs[tab_idx]:
            if not intersection:
                if kw_filtered and sem_filtered:
                    st.info("No papers appear in both keyword and semantic results (that aren't already in corpus).")
                else:
                    st.info("No results found.")
            else:
                papers = _get_paper_details_for_pmids(list(intersection))
                _cb_paper_list(papers, "cb_int", corpus_id=corpus_id, show_add=True)


# =============================================================================
# Section 3b: Standard Paper List
# =============================================================================

def _cb_paper_list(papers: List[Dict[str, Any]], key_prefix: str,
                   corpus_id: int = None, show_add: bool = False,
                   show_remove: bool = False, max_rows: int = 50,
                   screening_results: Dict[int, Dict] = None):
    """
    Section 3b-compliant paper list.
    Columns: # | ☐ | PMID (popup) | [AI] | Title | Year | FT
    When screening_results is provided, adds AI verdict column and sorting.
    """
    if not papers:
        st.info("No papers to display.")
        return

    has_screening = bool(screening_results)

    # --- Verdict filtering and sorting ---
    if has_screening:
        # Filter checkboxes
        filt_key = f"{key_prefix}_verdict_filter"
        if filt_key not in st.session_state:
            st.session_state[filt_key] = {'relevant', 'marginal', 'off_topic', 'unscreened'}
        active_filters = st.session_state[filt_key]

        fc = st.columns(4)
        verdict_labels = [
            ('relevant', 'Relevant'),
            ('marginal', 'Marginal'),
            ('off_topic', 'Off-topic'),
            ('unscreened', 'Unscreened'),
        ]
        for i, (vkey, vlabel) in enumerate(verdict_labels):
            with fc[i]:
                checked = st.checkbox(
                    vlabel, value=(vkey in active_filters),
                    key=f"{key_prefix}_filt_{vkey}",
                )
                if checked:
                    active_filters.add(vkey)
                else:
                    active_filters.discard(vkey)
        st.session_state[filt_key] = active_filters

        # Assign verdict to each paper and filter
        verdict_order = {'relevant': 0, 'marginal': 1, 'off_topic': 2, 'unscreened': 3}
        for p in papers:
            pmid_int = int(p.get('pmid', 0)) if str(p.get('pmid', '')).isdigit() else 0
            sr = screening_results.get(pmid_int, screening_results.get(str(pmid_int)))
            p['_verdict'] = sr['verdict'] if sr else 'unscreened'
            p['_verdict_reason'] = sr['reason'] if sr else ''

        papers = [p for p in papers if p.get('_verdict', 'unscreened') in active_filters]
        papers.sort(key=lambda p: verdict_order.get(p.get('_verdict', 'unscreened'), 3))

        if not papers:
            st.info("No papers match the selected verdict filters.")
            return

    # Full-text cache
    ft_cache_key = '_fulltext_pmids_cache'
    if ft_cache_key not in st.session_state:
        try:
            with db_connect() as conn:
                with conn.cursor() as cur:
                    cur.execute("""
                        SELECT DISTINCT p.pmid
                        FROM docs.files df
                        JOIN pubmed.papers p ON df.paper_id::bigint = p.paper_id
                        WHERE df.path IS NOT NULL
                          AND (df.status IS NULL OR df.status NOT IN
                               ('unchunkable','error_read','error_extract','misnamed_pdf','landing_page_pending'))
                    """)
                    st.session_state[ft_cache_key] = {str(row[0]) for row in cur.fetchall()}
        except Exception:
            st.session_state[ft_cache_key] = set()
    ft_pmids = st.session_state[ft_cache_key]

    # Selection state
    sel_key = f'{key_prefix}_selected'
    if sel_key not in st.session_state:
        st.session_state[sel_key] = set()

    # Pagination
    page_key = f'{key_prefix}_page'
    if page_key not in st.session_state:
        st.session_state[page_key] = 0
    current_page = st.session_state[page_key]
    total = len(papers)
    total_pages = max(1, (total + max_rows - 1) // max_rows)
    start = current_page * max_rows
    end = min(start + max_rows, total)
    display = papers[start:end]

    # Top controls
    if has_screening:
        ctrl = st.columns([2.5, 1.5, 1.5, 1, 2])
    else:
        ctrl = st.columns([3, 1.5, 1.5, 2])
    with ctrl[0]:
        if total > max_rows:
            st.caption(f"Showing {start+1}-{end} of {total} papers (page {current_page+1}/{total_pages})")
        else:
            st.caption(f"{total} papers")

    if has_screening:
        # Verdict-specific selection buttons
        with ctrl[1]:
            n_rel = sum(1 for p in papers if p.get('_verdict') == 'relevant')
            if n_rel and st.button(f"Select all RELEVANT ({n_rel})", key=f"{key_prefix}_sel_rel"):
                for p in papers:
                    if p.get('_verdict') == 'relevant':
                        st.session_state[sel_key].add(str(p['pmid']))
                st.rerun()
        with ctrl[2]:
            n_mar = sum(1 for p in papers if p.get('_verdict') == 'marginal')
            if n_mar and st.button(f"Select all MARGINAL ({n_mar})", key=f"{key_prefix}_sel_mar"):
                for p in papers:
                    if p.get('_verdict') == 'marginal':
                        st.session_state[sel_key].add(str(p['pmid']))
                st.rerun()
        with ctrl[3]:
            if st.session_state[sel_key]:
                if st.button("Deselect all", key=f"{key_prefix}_desel_all"):
                    st.session_state[sel_key].clear()
                    for j in range(len(papers)):
                        st.session_state.pop(f"{key_prefix}_chk_{j}", None)
                    st.rerun()
        with ctrl[4]:
            if total > max_rows:
                nc = st.columns(3)
                with nc[0]:
                    if current_page > 0 and st.button("◀", key=f"{key_prefix}_prev"):
                        st.session_state[page_key] = current_page - 1
                        st.rerun()
                with nc[1]:
                    st.caption(f"{current_page+1}/{total_pages}")
                with nc[2]:
                    if current_page < total_pages - 1 and st.button("▶", key=f"{key_prefix}_next"):
                        st.session_state[page_key] = current_page + 1
                        st.rerun()
    else:
        # Generic selection buttons (no screening)
        with ctrl[1]:
            all_pmids = set(str(p.get('pmid', '')) for p in papers)
            not_sel = all_pmids - st.session_state[sel_key]
            if not_sel:
                if st.button(f"Select All ({len(all_pmids)})", key=f"{key_prefix}_sel_all"):
                    st.session_state[sel_key] = all_pmids.copy()
                    for j in range(len(papers)):
                        st.session_state[f"{key_prefix}_chk_{j}"] = True
                    st.rerun()
            else:
                st.caption("All selected")
        with ctrl[2]:
            if st.session_state[sel_key]:
                if st.button("Deselect All", key=f"{key_prefix}_desel_all"):
                    st.session_state[sel_key] = set()
                    for j in range(len(papers)):
                        st.session_state.pop(f"{key_prefix}_chk_{j}", None)
                    st.rerun()
        with ctrl[3]:
            if total > max_rows:
                nc = st.columns(3)
                with nc[0]:
                    if current_page > 0 and st.button("◀", key=f"{key_prefix}_prev"):
                        st.session_state[page_key] = current_page - 1
                        st.rerun()
                with nc[1]:
                    st.caption(f"{current_page+1}/{total_pages}")
                with nc[2]:
                    if current_page < total_pages - 1 and st.button("▶", key=f"{key_prefix}_next"):
                        st.session_state[page_key] = current_page + 1
                        st.rerun()

    # Header — add AI column when screening results present
    if has_screening:
        col_spec = [0.3, 0.4, 0.9, 0.5, 3.9, 0.6, 0.3]
        hdr = st.columns(col_spec)
        hdr[0].markdown("**#**")
        hdr[1].markdown("**☐**")
        hdr[2].markdown("**PMID**")
        hdr[3].markdown("**AI**")
        hdr[4].markdown("**Title**")
        hdr[5].markdown("**Year**")
        hdr[6].markdown("**FT**")
    else:
        col_spec = [0.3, 0.4, 0.9, 4.5, 0.6, 0.3]
        hdr = st.columns(col_spec)
        hdr[0].markdown("**#**")
        hdr[1].markdown("**☐**")
        hdr[2].markdown("**PMID**")
        hdr[3].markdown("**Title**")
        hdr[4].markdown("**Year**")
        hdr[5].markdown("**FT**")

    verdict_icons = {
        'relevant': ':green[**R**]',
        'marginal': ':orange[**M**]',
        'off_topic': ':red[**X**]',
        'unscreened': '?',
    }

    selected = st.session_state[sel_key]

    # Rows
    for i, paper in enumerate(display):
        row_num = start + i + 1
        pmid = str(paper.get('pmid', ''))
        is_selected = pmid in selected
        has_ft = pmid in ft_pmids
        title = paper.get('title', 'No title')
        if len(title) > 75:
            title = title[:75] + "..."

        row = st.columns(col_spec)
        with row[0]:
            st.caption(str(row_num))
        with row[1]:
            checked = st.checkbox("", value=is_selected, key=f"{key_prefix}_chk_{start+i}",
                                  label_visibility="collapsed")
            if checked and not is_selected:
                selected.add(pmid)
            elif not checked and is_selected:
                selected.discard(pmid)
        with row[2]:
            if st.button(pmid, key=f"{key_prefix}_pmid_{start+i}", help="View details"):
                _show_paper_dialog(pmid)

        if has_screening:
            verdict = paper.get('_verdict', 'unscreened')
            reason = paper.get('_verdict_reason', '')
            with row[3]:
                st.markdown(verdict_icons.get(verdict, '?'), help=reason or None)
            with row[4]:
                st.caption(title)
            with row[5]:
                st.caption(str(paper.get('year', '')))
            with row[6]:
                st.caption("FT" if has_ft else "")
        else:
            with row[3]:
                st.caption(title)
            with row[4]:
                st.caption(str(paper.get('year', '')))
            with row[5]:
                st.caption("FT" if has_ft else "")

    # Update selection state
    st.session_state[sel_key] = selected

    # --- Action buttons ---
    sel_count = len(selected)

    if show_add and corpus_id is not None and sel_count > 0:
        if st.button(f"Add Selected to Corpus ({sel_count})", key=f"{key_prefix}_add_btn",
                     type="primary", use_container_width=True):
            mgr = CorpusManager(db_connect)
            pmid_list = [int(p) for p in selected]
            mgr.add_papers(corpus_id, pmid_list, reason='manual')
            # Clear selection
            st.session_state[sel_key] = set()
            # Refresh corpus PMIDs
            st.session_state['corpus_pmids'] = mgr.get_corpus_papers(corpus_id)
            # Invalidate fulltext cache to re-read counts
            st.session_state.pop('_fulltext_pmids_cache', None)
            st.success(f"Added {sel_count} papers to corpus.")
            # Switch to Current Corpus tab
            st.session_state[f'{key_prefix}_page'] = 0
            st.rerun()

    # --- Bulk-add buttons for screened results ---
    if has_screening and show_add and corpus_id is not None:
        relevant_pmids = [
            str(p.get('pmid', '')) for p in papers
            if p.get('_verdict') == 'relevant'
        ]
        marginal_pmids = [
            str(p.get('pmid', '')) for p in papers
            if p.get('_verdict') == 'marginal'
        ]
        bulk_cols = st.columns(2)
        with bulk_cols[0]:
            if relevant_pmids:
                if st.button(
                    f"Add All Relevant ({len(relevant_pmids)})",
                    key=f"{key_prefix}_bulk_rel",
                    use_container_width=True,
                ):
                    mgr = CorpusManager(db_connect)
                    mgr.add_papers(corpus_id, [int(p) for p in relevant_pmids], reason='ai_screen')
                    st.session_state['corpus_pmids'] = mgr.get_corpus_papers(corpus_id)
                    st.session_state.pop('_fulltext_pmids_cache', None)
                    st.success(f"Added {len(relevant_pmids)} relevant papers to corpus.")
                    st.rerun()
        with bulk_cols[1]:
            if relevant_pmids or marginal_pmids:
                combined = relevant_pmids + marginal_pmids
                if st.button(
                    f"Add Relevant + Marginal ({len(combined)})",
                    key=f"{key_prefix}_bulk_rel_mar",
                    use_container_width=True,
                ):
                    mgr = CorpusManager(db_connect)
                    mgr.add_papers(corpus_id, [int(p) for p in combined], reason='ai_screen')
                    st.session_state['corpus_pmids'] = mgr.get_corpus_papers(corpus_id)
                    st.session_state.pop('_fulltext_pmids_cache', None)
                    st.success(f"Added {len(combined)} papers (relevant + marginal) to corpus.")
                    st.rerun()

    if show_remove and corpus_id is not None and sel_count > 0:
        # Distinct style (secondary) for remove
        if st.session_state.get(f'{key_prefix}_confirm_remove'):
            st.warning(f"Remove {sel_count} papers from corpus? This is permanent.")
            rc1, rc2 = st.columns(2)
            with rc1:
                if st.button("Yes, remove", key=f"{key_prefix}_rm_yes", type="primary"):
                    mgr = CorpusManager(db_connect)
                    pmid_list = [int(p) for p in selected]
                    mgr.remove_papers(corpus_id, pmid_list)
                    st.session_state[sel_key] = set()
                    st.session_state['corpus_pmids'] = mgr.get_corpus_papers(corpus_id)
                    st.session_state.pop(f'{key_prefix}_confirm_remove', None)
                    st.success(f"Removed {sel_count} papers.")
                    st.rerun()
            with rc2:
                if st.button("Cancel", key=f"{key_prefix}_rm_no"):
                    st.session_state.pop(f'{key_prefix}_confirm_remove', None)
                    st.rerun()
        else:
            if st.button(f"Remove Selected from Corpus ({sel_count})", key=f"{key_prefix}_rm_btn",
                         type="secondary", use_container_width=True):
                st.session_state[f'{key_prefix}_confirm_remove'] = True
                st.rerun()


# =============================================================================
# Section 4: Mapping Panel
# =============================================================================

def _render_mapping_panel(corpus_id: int, manager: CorpusManager):
    """UMAP cluster visualization — preserved from existing, output list aligned to Section 3b."""
    corpus_pmids = manager.get_corpus_papers(corpus_id)
    if len(corpus_pmids) < 20:
        st.info("Need at least 20 papers in corpus for mapping.")
        return

    if st.button("Generate Map", key="cb_gen_map"):
        with st.spinner("Computing UMAP clusters..."):
            import traceback
            try:
                clusters = cluster_corpus_papers(corpus_pmids)
            except Exception as e:
                st.error(f"Clustering error: {e}")
                st.code(traceback.format_exc())
                clusters = None
            st.session_state['cb_corpus_clusters'] = clusters

    clusters = st.session_state.get('cb_corpus_clusters')
    if not clusters:
        st.caption("Click 'Generate Map' to visualize the corpus in semantic space.")
        return

    import plotly.graph_objects as go

    # Get paper titles
    all_pmids = list(clusters.get('coordinates', {}).keys())
    adjacent_pmids_list = list(clusters.get('adjacent_coordinates', {}).keys())
    all_for_titles = [str(p) for p in all_pmids + adjacent_pmids_list]
    paper_titles = {}
    if all_for_titles:
        with db_connect() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT pmid, title, year FROM pubmed.papers
                    WHERE pmid = ANY(%s::text[])
                """, (all_for_titles,))
                for row in cur.fetchall():
                    paper_titles[str(row[0])] = {
                        'title': (row[1][:80] + '...') if row[1] and len(row[1]) > 80 else (row[1] or ''),
                        'year': row[2]
                    }

    # Build cluster label map
    pmid_to_cluster = {}
    for c in clusters.get('clusters', []):
        for pmid in c['pmids']:
            pmid_to_cluster[pmid] = c['label']
    for pmid in clusters.get('noise_pmids', []):
        pmid_to_cluster[pmid] = 'Unclustered'

    # Plot data
    plot_data = []
    for pmid, (x, y) in clusters.get('coordinates', {}).items():
        pmid_str = str(pmid)
        plot_data.append({
            'pmid': pmid_str, 'x': x, 'y': y,
            'cluster': pmid_to_cluster.get(pmid, 'Unknown'),
            'title': paper_titles.get(pmid_str, {}).get('title', f'PMID {pmid}'),
            'year': paper_titles.get(pmid_str, {}).get('year', ''),
            'source': 'corpus'
        })
    for pmid, (x, y) in clusters.get('adjacent_coordinates', {}).items():
        pmid_str = str(pmid)
        plot_data.append({
            'pmid': pmid_str, 'x': x, 'y': y,
            'cluster': 'Adjacent',
            'title': paper_titles.get(pmid_str, {}).get('title', f'PMID {pmid}'),
            'year': paper_titles.get(pmid_str, {}).get('year', ''),
            'source': 'adjacent'
        })

    df = pd.DataFrame(plot_data)
    fig = go.Figure()
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
              '#8c564b', '#e377c2', '#bcbd22', '#17becf', '#aec7e8']

    # Adjacent (gray background)
    df_adj = df[df['source'] == 'adjacent']
    if not df_adj.empty:
        fig.add_trace(go.Scatter(
            x=df_adj['x'], y=df_adj['y'], mode='markers',
            marker=dict(size=6, color='lightgray', opacity=0.4),
            name=f'Adjacent ({len(df_adj)})',
            hovertemplate='<b>%{customdata[0]}</b><br>%{customdata[1]}<extra>Adjacent</extra>',
            customdata=df_adj[['pmid', 'title']].values
        ))

    # Corpus by cluster
    df_corpus = df[df['source'] == 'corpus']
    for i, label in enumerate(df_corpus['cluster'].unique()):
        cdf = df_corpus[df_corpus['cluster'] == label]
        name = f'{label[:25]}... ({len(cdf)})' if len(label) > 25 else f'{label} ({len(cdf)})'
        fig.add_trace(go.Scatter(
            x=cdf['x'], y=cdf['y'], mode='markers',
            marker=dict(size=10, color=colors[i % len(colors)], opacity=0.85),
            name=name,
            hovertemplate='<b>%{customdata[0]}</b><br>%{customdata[1]}<extra></extra>',
            customdata=cdf[['pmid', 'title']].values
        ))

    fig.update_layout(
        title=f'Corpus: {len(df_corpus)} papers', xaxis_title='UMAP 1', yaxis_title='UMAP 2',
        height=600, hovermode='closest', dragmode='lasso',
        legend=dict(orientation='h', yanchor='top', y=-0.08, xanchor='center', x=0.5, font=dict(size=8)),
        margin=dict(b=100)
    )

    st.caption("Use lasso/box to select papers from the map.")

    selection = st.plotly_chart(
        fig, use_container_width=True, on_select="rerun",
        selection_mode=["points", "box", "lasso"],
        key="cb_map_chart", config={'scrollZoom': True}
    )

    # Process lasso selection → show as Section 3b paper list
    selected_pmids = []
    if selection and selection.selection and selection.selection.points:
        for point in selection.selection.points:
            if 'customdata' in point and point['customdata']:
                selected_pmids.append(point['customdata'][0])

    if selected_pmids:
        # Section 3g: filter out papers already in corpus
        corpus_pmids_set = set(str(p) for p in manager.get_corpus_papers(corpus_id))
        filtered_pmids = [p for p in selected_pmids if str(p) not in corpus_pmids_set]
        st.markdown(f"**Selected {len(selected_pmids)} papers from map** ({len(selected_pmids) - len(filtered_pmids)} already in corpus)")
        if filtered_pmids:
            papers = _get_paper_details_for_pmids(filtered_pmids)
            _cb_paper_list(papers, "cb_map_sel", corpus_id=corpus_id, show_add=True)
        else:
            st.info("All selected papers are already in the corpus.")
    else:
        st.caption("Select papers on the map using lasso or box select.")


# =============================================================================
# Section 5: MeSH Panel
# =============================================================================

def _render_mesh_panel(corpus_id: int, manager: CorpusManager):
    """MeSH analysis — delegates to preserved _render_mesh_analysis_tab."""
    corpus_pmids = manager.get_corpus_papers(corpus_id)
    if not corpus_pmids:
        st.info("Add papers to the corpus first to analyze MeSH terms.")
        return

    # Build a minimal preview dict that _render_mesh_analysis_tab expects
    preview = {
        'paper_count': len(corpus_pmids),
        'pmids': corpus_pmids,
        'all_results': {'keyword_pmids': corpus_pmids}
    }
    _render_mesh_analysis_tab_cb(preview, corpus_id, key_prefix="cb_mesh")


def _render_mesh_analysis_tab_cb(preview: Dict[str, Any], corpus_id: int, key_prefix: str = "cb_mesh"):
    """
    MeSH analysis tab for corpus builder — adapted to use Section 3b paper list
    and "Add Selected to Corpus" instead of deferred add.

    Preserves: frequency analysis, network visualization, co-occurrence, filtering.
    Changes: paper list output uses _cb_paper_list with immediate add.
    """
    if preview['paper_count'] == 0:
        st.info("No papers to analyze.")
        return

    all_results = preview.get('all_results', {})
    keyword_pmids = [str(p) for p in all_results.get('keyword_pmids', preview.get('pmids', []))]

    st.markdown("**MeSH Analysis** — Use MeSH terms to find related papers")

    # Step 1: Analyze frequencies
    st.markdown("#### Step 1: Analyze MeSH Terms")
    col_min, col_excl = st.columns(2)
    with col_min:
        min_count = st.number_input("Min occurrences", min_value=1, max_value=100, value=10,
                                    key=f"{key_prefix}_min_count")
    with col_excl:
        exclude_generic = st.checkbox("Exclude generic terms", value=True, key=f"{key_prefix}_exclude_generic")

    if st.button("Analyze MeSH Terms", key=f"{key_prefix}_analyze_btn", type="primary"):
        with st.spinner(f"Analyzing MeSH terms for {len(keyword_pmids)} papers..."):
            mesh_freq = get_mesh_frequencies(keyword_pmids, min_count=min_count, exclude_generic=exclude_generic)
            st.session_state[f'{key_prefix}_frequencies'] = mesh_freq
            all_descriptors = {item['descriptor'] for item in mesh_freq}
            st.session_state[f'{key_prefix}_network_terms'] = all_descriptors
            st.session_state[f'{key_prefix}_filter_terms'] = set()
            st.session_state[f'{key_prefix}_cooccurrence'] = None
            st.session_state[f'{key_prefix}_filtered_papers'] = None

    # Step 2: Build network
    if st.session_state.get(f'{key_prefix}_frequencies'):
        mesh_freq = st.session_state[f'{key_prefix}_frequencies']
        network_terms = st.session_state.get(f'{key_prefix}_network_terms', set())

        st.markdown("---")
        st.markdown("#### Step 2: Build Network")
        st.caption(f"{len(network_terms)} terms selected")

        hierarchy = build_mesh_hierarchy_graph(keyword_pmids, list(network_terms), mesh_freq)
        categories = hierarchy.get('categories', {})
        col1, col2 = st.columns(2)
        cols_list = [col1, col2]

        for idx, cat_name in enumerate(sorted(categories.keys())):
            cat_descriptors = categories[cat_name][:20]
            if not cat_descriptors:
                continue
            with cols_list[idx % 2]:
                with st.expander(f"**{cat_name}** ({len(categories[cat_name])} terms)", expanded=False):
                    for desc_info in cat_descriptors:
                        desc = desc_info['descriptor']
                        count = desc_info['count']
                        pct = desc_info['percentage']
                        is_in = st.checkbox(f"{desc} ({count}, {pct}%)", value=desc in network_terms,
                                           key=f"{key_prefix}_net_{desc}")
                        if is_in and desc not in network_terms:
                            network_terms.add(desc)
                            st.session_state[f'{key_prefix}_network_terms'] = network_terms
                            st.session_state[f'{key_prefix}_cooccurrence'] = None
                        elif not is_in and desc in network_terms:
                            network_terms.discard(desc)
                            st.session_state[f'{key_prefix}_network_terms'] = network_terms
                            st.session_state[f'{key_prefix}_cooccurrence'] = None

        # Step 3: Network visualization
        if len(network_terms) >= 2:
            st.markdown("---")
            st.markdown("#### Step 3: Network & Filter")

            if st.button("Generate/Update Network", key=f"{key_prefix}_gen_network"):
                with st.spinner("Computing co-occurrence..."):
                    cooccur = get_mesh_cooccurrence(keyword_pmids, list(network_terms), min_cooccurrence=2)
                    st.session_state[f'{key_prefix}_cooccurrence'] = cooccur

            cooccur = st.session_state.get(f'{key_prefix}_cooccurrence')
            if cooccur:
                nodes = cooccur['nodes']
                edges = cooccur['edges']

                if nodes:
                    import plotly.graph_objects as go
                    import networkx as nx

                    G = nx.Graph()
                    for n in nodes:
                        G.add_node(n['descriptor'], count=n['count'])
                    for e in edges:
                        G.add_edge(e['source'], e['target'], weight=e['weight'])

                    pos = nx.spring_layout(G, k=2, iterations=50, seed=42)

                    edge_x, edge_y = [], []
                    for edge in G.edges():
                        x0, y0 = pos[edge[0]]
                        x1, y1 = pos[edge[1]]
                        edge_x.extend([x0, x1, None])
                        edge_y.extend([y0, y1, None])

                    filter_terms = st.session_state.get(f'{key_prefix}_filter_terms', set())
                    filter_terms = set(t for t in filter_terms if t in [n['descriptor'] for n in nodes])
                    st.session_state[f'{key_prefix}_filter_terms'] = filter_terms

                    if filter_terms:
                        st.markdown(f"**Selected:** {', '.join(sorted(filter_terms))}")
                    else:
                        st.markdown("**Click nodes to select terms for filtering**")

                    node_names = list(G.nodes())
                    node_x = [pos[n][0] for n in G.nodes()]
                    node_y = [pos[n][1] for n in G.nodes()]
                    node_colors = ['#28a745' if n in filter_terms else '#6c757d' for n in G.nodes()]
                    node_size = [min(50, 15 + G.nodes[n]['count'] / 5) for n in G.nodes()]

                    edge_trace = go.Scatter(x=edge_x, y=edge_y, line=dict(width=1, color='#ccc'),
                                           hoverinfo='none', mode='lines')
                    node_trace = go.Scatter(
                        x=node_x, y=node_y, mode='markers+text', hoverinfo='text',
                        text=[n[:18]+'..' if len(n)>18 else n for n in G.nodes()],
                        textposition='bottom center', textfont=dict(size=8),
                        hovertext=[f"{n}<br>{G.nodes[n]['count']} papers" for n in G.nodes()],
                        marker=dict(size=node_size, color=node_colors, line=dict(width=2, color='white'))
                    )

                    fig = go.Figure(data=[edge_trace, node_trace], layout=go.Layout(
                        showlegend=False, hovermode='closest', dragmode='zoom',
                        margin=dict(b=40, l=10, r=10, t=30),
                        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                        height=400
                    ))

                    mc1, mc2 = st.columns([1, 5])
                    with mc1:
                        if st.button("Clear Selection", key=f"{key_prefix}_mesh_clear"):
                            st.session_state[f'{key_prefix}_filter_terms'] = set()
                            st.session_state.pop(f'{key_prefix}_last_mesh_sel', None)
                            st.rerun()

                    mesh_sel = st.plotly_chart(fig, use_container_width=True, on_select="rerun",
                                              selection_mode=["points"], key=f"{key_prefix}_mesh_chart")

                    # Handle node clicks
                    sel_hash_key = f'{key_prefix}_last_mesh_sel'
                    if mesh_sel and mesh_sel.selection and mesh_sel.selection.points:
                        clicked = [p.get('point_index') for p in mesh_sel.selection.points
                                   if p.get('curve_number') == 1]
                        sel_hash = str(sorted(clicked))
                        if clicked and sel_hash != st.session_state.get(sel_hash_key):
                            st.session_state[sel_hash_key] = sel_hash
                            for idx in clicked:
                                if idx is not None and idx < len(node_names):
                                    term = node_names[idx]
                                    if term in filter_terms:
                                        filter_terms.discard(term)
                                    else:
                                        filter_terms.add(term)
                            st.session_state[f'{key_prefix}_filter_terms'] = filter_terms
                    else:
                        st.session_state.pop(sel_hash_key, None)

                    # Step 4: Filter papers
                    if filter_terms:
                        st.markdown("---")
                        st.markdown("#### Step 4: Filtered Papers")

                        filter_mode = st.radio("Filter mode", ["any (OR)", "all (AND)"], index=0,
                                              key=f"{key_prefix}_filter_mode", horizontal=True)
                        mode = "any" if "any" in filter_mode else "all"

                        if st.button("Filter Papers", key=f"{key_prefix}_filter_btn", type="primary"):
                            with st.spinner("Filtering..."):
                                filtered = filter_papers_by_mesh(keyword_pmids, list(filter_terms), mode=mode)
                                papers = _get_paper_details_for_pmids(filtered)
                                st.session_state[f'{key_prefix}_filtered_papers'] = papers
                                st.session_state[f'{key_prefix}_filtered_pmids'] = filtered

                        if st.session_state.get(f'{key_prefix}_filtered_papers'):
                            all_papers = st.session_state[f'{key_prefix}_filtered_papers']
                            all_filtered_pmids = st.session_state.get(f'{key_prefix}_filtered_pmids', [])
                            # Section 3g: filter out papers already in corpus
                            with db_connect() as _conn, _conn.cursor() as _cur:
                                _cur.execute("""
                                    SELECT pmid FROM reviews.corpus_papers
                                    WHERE corpus_id = %s AND NOT COALESCE(manually_excluded, FALSE)
                                """, (corpus_id,))
                                corpus_pmids_set = set(str(r[0]) for r in _cur.fetchall())
                            papers = [p for p in all_papers if str(p.get('pmid', '')) not in corpus_pmids_set]
                            already_count = len(all_papers) - len(papers)
                            st.markdown(f"**{len(all_filtered_pmids)} papers** match: {', '.join(sorted(filter_terms))}"
                                        + (f" ({already_count} already in corpus)" if already_count else ""))
                            if papers:
                                _cb_paper_list(papers, f"{key_prefix}_filt", corpus_id=corpus_id, show_add=True)
                            else:
                                st.info("All filtered papers are already in the corpus.")

                    if edges:
                        with st.expander("Co-occurrence details"):
                            edge_data = [{'Term 1': e['source'], 'Term 2': e['target'], 'Papers': e['weight']}
                                        for e in sorted(edges, key=lambda x: -x['weight'])[:15]]
                            st.dataframe(pd.DataFrame(edge_data), use_container_width=True, hide_index=True)
                else:
                    st.info("Add more terms to build the network.")
        elif len(network_terms) == 1:
            st.info("Select at least 2 MeSH terms to build a network.")


# =============================================================================
# Helpers
# =============================================================================

def _corpus_data_to_definition(corpus_data: dict) -> CorpusDefinition:
    """Convert a DB row dict to CorpusDefinition."""
    return CorpusDefinition(
        name=corpus_data.get('name', ''),
        description=corpus_data.get('description'),
        semantic_query=corpus_data.get('semantic_query'),
        keyword_query=corpus_data.get('keyword_query'),
        keyword_title=corpus_data.get('keyword_title') or [],
        keyword_abstract=corpus_data.get('keyword_abstract') or [],
        keyword_any=corpus_data.get('keyword_any') or [],
        keyword_exclude=corpus_data.get('keyword_exclude') or [],
        year_from=corpus_data.get('year_from'),
        year_to=corpus_data.get('year_to'),
        combine_mode=corpus_data.get('combine_mode') or 'intersection',
        semantic_threshold=corpus_data.get('semantic_threshold') or 0.5,
        research_question=corpus_data.get('research_question'),
        parent_corpus_id=corpus_data.get('parent_corpus_id'),
    )
# =============================================================================
# Panel: Quick Question
# =============================================================================

def render_quick_question_panel():
    """Render the Quick Question panel."""
    st.markdown("## Quick Question")
    st.caption("Fast single-query answers from your corpus or all papers")

    # Corpus selection
    use_corpus = st.checkbox(
        "Search within active corpus only",
        value=st.session_state.get('active_corpus_id') is not None,
        key="quick_use_corpus"
    )

    if use_corpus and not st.session_state.get('active_corpus_id'):
        st.info("Build a corpus using Research → Systematic Review (B3 mode).")
        return

    # Query input
    query = st.text_area(
        "Your question",
        height=100,
        key="quick_query",
        placeholder="e.g., What are the neuroprotective mechanisms of GLP-1 agonists?"
    )

    # LLM & Search Settings (editable before request)
    llm_settings = render_llm_settings(key_prefix="quick")

    if st.button("Ask", key="quick_ask", type="primary"):
        if not query:
            st.error("Please enter a question")
            return

        with st.spinner("Searching both Fulltext and Metadata collections..."):
            try:
                # Get papers to search
                if use_corpus:
                    corpus_pmids = st.session_state.get('corpus_pmids', [])
                else:
                    corpus_pmids = None  # Search all

                # Extract settings
                k_papers = llm_settings['k_papers']
                provider = llm_settings['provider']
                similarity_threshold = llm_settings['similarity_threshold']
                max_tokens = llm_settings['max_tokens']

                # Use dual-collection search with ranking bonus for papers in both collections
                paper_results = search_both_collections(
                    query=query,
                    k=k_papers * 2,  # Oversample for filtering
                    min_similarity=similarity_threshold,
                    cross_collection_bonus=0.15,  # +0.15 for papers in BOTH collections
                    max_chunks_per_paper=3
                )

                # Filter by corpus if needed
                if corpus_pmids:
                    corpus_pmid_set = set(str(p) for p in corpus_pmids)
                    paper_results = [r for r in paper_results if r.pmid in corpus_pmid_set]

                # Collect all chunks for context building
                all_chunks = []
                source_info = {}  # pmid -> source_label, ranking_score
                for paper in paper_results[:k_papers]:
                    source_info[paper.pmid] = {
                        'source_label': paper.source_label,
                        'ranking_score': paper.ranking_score
                    }
                    for chunk in paper.chunks[:2]:  # Top 2 chunks per paper
                        # Ensure chunk has paper_id for context building
                        chunk_copy = dict(chunk)
                        chunk_copy['pmid'] = paper.pmid
                        if 'paper_id' not in chunk_copy:
                            chunk_copy['paper_id'] = paper.pmid
                        all_chunks.append(chunk_copy)

                # Use build_sciai_context for proper PMID-tagged context
                context, sources_list, valid_pmids = build_sciai_context(all_chunks, max_chars=15000)

                # Use prompt template with citation rules
                prompt = make_prompt(query, context)

                # Generate answer
                llm = LLMClient(provider=provider)
                answer = llm.chat(prompt, temperature=0.3, max_tokens=max_tokens)

                # Estimate token counts (rough approximation)
                context_tokens = len(context) // 4  # ~4 chars per token
                output_tokens = len(answer) // 4

                # Validate citations
                validation_result = process_llm_response(answer, valid_pmids)

                # Fetch complete bibliography metadata by PMID
                pmid_list = [str(s['pmid']) for s in sources_list if s.get('pmid')]
                bibliography = fetch_paper_metadata_as_dict(pmid_list) if pmid_list else {}

                # Enrich sources with source_label and full metadata
                for src in sources_list:
                    pmid = str(src.get('pmid', ''))
                    if pmid in source_info:
                        src['source_label'] = source_info[pmid]['source_label']
                        src['ranking_score'] = source_info[pmid]['ranking_score']

                st.session_state['last_answer'] = {
                    'query': query,
                    'answer': answer,
                    'sources': sources_list,
                    'bibliography': bibliography,
                    'valid_pmids': valid_pmids,
                    'validation': validation_result['validation'],
                    'citation_warning': validation_result['warning'],
                    'settings': llm_settings,
                    'context_tokens': context_tokens,
                    'output_tokens': output_tokens
                }

            except Exception as e:
                st.error(f"Error: {e}")

    # Display answer
    if st.session_state.get('last_answer'):
        result = st.session_state['last_answer']
        st.markdown("---")

        # Show metadata section first
        render_output_metadata(
            settings=result.get('settings', {}),
            context_tokens=result.get('context_tokens', 0),
            output_tokens=result.get('output_tokens', 0),
            key_prefix="quick_output"
        )

        st.markdown("---")

        # Show citation validation warning if any
        if result.get('citation_warning'):
            st.warning(result['citation_warning'])

        st.markdown("### Answer")
        st.markdown(result['answer'])

        # Citation validation summary
        validation = result.get('validation', {})
        if validation:
            cited_count = validation.get('citation_count', 0)
            valid_count = len(result.get('valid_pmids', set()))
            if cited_count > 0:
                st.caption(f"Citations: {cited_count} PMIDs cited from {valid_count} available sources")

        st.markdown("---")

        # Bibliography section using the new component
        bibliography = result.get('bibliography', {})
        sources = result.get('sources', [])

        if bibliography:
            # Convert bibliography dict to list format for the component
            papers_list = []
            for paper_id, meta in bibliography.items():
                papers_list.append({
                    'pmid': meta.get('pmid', ''),
                    'title': meta.get('title', 'Unknown title'),
                    'authors': meta.get('authors', ''),
                    'journal': meta.get('journal', ''),
                    'year': meta.get('year', ''),
                    'doi': meta.get('doi', '')
                })
            render_bibliography_cards(papers_list, key_prefix="quick_biblio")

            # Save button
            st.markdown("---")
            render_save_button(
                query=result.get('query', ''),
                answer=result.get('answer', ''),
                settings=result.get('settings', {}),
                papers=papers_list,
                output_type="quick_question",
                context_tokens=result.get('context_tokens', 0),
                output_tokens=result.get('output_tokens', 0),
                key_prefix="quick"
            )
        elif sources:
            # Convert sources to papers_list format and use same display
            papers_list = []
            for src in sources:
                papers_list.append({
                    'pmid': src.get('pmid', ''),
                    'title': src.get('title', 'Unknown title'),
                    'authors': src.get('authors', ''),
                    'journal': src.get('journal', ''),
                    'year': src.get('year', ''),
                    'doi': src.get('doi', '')
                })
            render_bibliography_cards(papers_list, key_prefix="quick_biblio_fallback")

            # Save button
            st.markdown("---")
            render_save_button(
                query=result.get('query', ''),
                answer=result.get('answer', ''),
                settings=result.get('settings', {}),
                papers=papers_list,
                output_type="quick_question",
                context_tokens=result.get('context_tokens', 0),
                output_tokens=result.get('output_tokens', 0),
                key_prefix="quick_fallback"
            )


# =============================================================================
# Panel: Research Question
# =============================================================================

def render_research_question_panel():
    """Render the Research Question panel."""
    st.markdown("## Research Question")
    st.caption("Multi-paper synthesis with full citation tracking")

    if not st.session_state.get('active_corpus_id'):
        st.info("Please select a corpus first. Use Research → Systematic Review to build one.")
        return

    corpus_name = st.session_state.get('active_corpus_name', 'Unknown')
    corpus_pmids = st.session_state.get('corpus_pmids', [])
    st.info(f"Active Corpus: **{corpus_name}** ({len(corpus_pmids)} papers)")

    # Research question input
    question = st.text_area(
        "Research Question",
        height=120,
        key="research_question",
        placeholder="e.g., What is the evidence for GLP-1 receptor agonists providing neuroprotection through mitochondrial pathways in PD models?"
    )

    # LLM & Search Settings (editable before request)
    llm_settings = render_llm_settings(key_prefix="research")

    if st.button("Find Relevant Papers", key="research_find", type="primary"):
        if not question:
            st.error("Please enter a research question")
            return

        with st.spinner("Searching both Fulltext and Metadata collections..."):
            try:
                # Extract settings
                n_papers = llm_settings['k_papers']
                similarity_threshold = llm_settings['similarity_threshold']

                # Use dual-collection search with ranking bonus
                paper_results = search_both_collections(
                    query=question,
                    k=n_papers * 2,  # Oversample for corpus filtering
                    min_similarity=similarity_threshold,
                    cross_collection_bonus=0.15,  # +0.15 for papers in BOTH collections
                    max_chunks_per_paper=3
                )

                # Filter by corpus
                corpus_pmid_set = set(str(p) for p in corpus_pmids)
                filtered = []

                for paper in paper_results:
                    if paper.pmid in corpus_pmid_set:
                        filtered.append({
                            'pmid': paper.pmid,
                            'title': paper.title,
                            'score': paper.ranking_score,  # Includes cross-collection bonus
                            'source_label': paper.source_label,  # FT, MD, or BOTH
                            'best_similarity': paper.best_similarity,
                            'selected': paper.ranking_score >= 0.5,  # Auto-select high-scoring papers
                            'chunks': paper.chunks  # Keep chunks for later analysis
                        })
                        if len(filtered) >= n_papers:
                            break

                st.session_state['research_papers'] = filtered

                # Show summary
                both_count = sum(1 for p in filtered if p.get('source_label') == 'BOTH')
                if both_count > 0:
                    st.success(f"Found {len(filtered)} papers ({both_count} appear in BOTH collections, ranked higher)")

            except Exception as e:
                st.error(f"Error: {e}")

    # Paper selection
    if st.session_state.get('research_papers'):
        papers = st.session_state['research_papers']
        st.markdown("---")
        st.markdown("### Step 1: Review Retrieved Papers")

        # Show papers with checkboxes and source labels
        for i, paper in enumerate(papers):
            col_check, col_info = st.columns([1, 10])
            with col_check:
                papers[i]['selected'] = st.checkbox(
                    "",
                    value=paper['selected'],
                    key=f"research_paper_{i}"
                )
            with col_info:
                score_str = f"({paper['score']:.2f})" if paper.get('score') else ""
                # Show source label badge
                source_label = paper.get('source_label', '')
                if source_label == 'BOTH':
                    badge = "🔗"  # Papers in both collections
                elif source_label == 'FT':
                    badge = "📄"
                elif source_label == 'MD':
                    badge = "📋"
                else:
                    badge = ""
                st.markdown(f"{badge} **PMID {paper['pmid']}** {score_str} - {paper['title'][:80]}...")

        selected_papers = [p for p in papers if p['selected']]
        st.markdown(f"**Selected: {len(selected_papers)}/{len(papers)} papers**")

        # Cost estimate
        provider = llm_settings['provider']
        cost = estimate_extraction_cost(len(selected_papers), provider)
        st.caption(f"Estimated cost: ${cost['estimated_cost_usd']:.2f} ({provider})")

        if st.button("Proceed with Analysis", key="research_analyze", type="primary"):
            if not selected_papers:
                st.error("Please select at least one paper")
                return

            st.session_state['research_selected'] = selected_papers
            st.session_state['research_settings'] = llm_settings
            st.session_state['research_step'] = 'analyze'

    # Analysis phase
    if st.session_state.get('research_step') == 'analyze':
        selected_papers = st.session_state.get('research_selected', [])
        research_settings = st.session_state.get('research_settings', {})
        st.markdown("---")
        st.markdown("### Step 2: Analysis")

        progress_bar = st.progress(0)
        status_text = st.empty()

        try:
            provider = research_settings.get('provider', 'deepseek')
            max_tokens = research_settings.get('max_tokens', 2000)
            llm = LLMClient(provider=provider)

            # Stage 1: Extract claims from each paper
            claims = []
            for i, paper in enumerate(selected_papers):
                status_text.text(f"Extracting claims from PMID {paper['pmid']}...")
                progress_bar.progress((i + 1) / len(selected_papers) / 2)

                # Get paper content - join with pubmed.papers to get paper_id from pmid
                with db_connect() as conn:
                    with conn.cursor() as cur:
                        cur.execute("""
                            SELECT c.text
                            FROM ops.chunks c
                            JOIN pubmed.papers p ON p.paper_id = c.paper_id
                            WHERE p.pmid = %s
                            ORDER BY c.chunk_id
                            LIMIT 5
                        """, (str(paper['pmid']),))
                        chunks = [row[0] for row in cur.fetchall()]

                        # Fallback to abstract if no fulltext chunks
                        if not chunks:
                            cur.execute("""
                                SELECT abstract FROM pubmed.papers WHERE pmid = %s
                            """, (str(paper['pmid']),))
                            row = cur.fetchone()
                            if row and row[0]:
                                chunks = [row[0]]

                if chunks:
                    content = "\n\n".join(chunks[:3])
                    extract_prompt = f"""Extract the key claims relevant to this question from the paper:

Question: {question}

Paper (PMID {paper['pmid']}):
{content[:3000]}

List 2-3 key claims with evidence."""

                    claim_response = llm.chat(extract_prompt, temperature=0.2, max_tokens=500)
                    claims.append({
                        'pmid': paper['pmid'],
                        'title': paper['title'],
                        'claims': claim_response
                    })

            # Stage 2: Synthesize with citation rules
            status_text.text("Synthesizing across papers...")
            progress_bar.progress(0.75)

            # Build list of valid PMIDs for validation
            valid_pmids = set(str(c['pmid']) for c in claims)

            claims_text = "\n\n".join([
                f"[PMID:{c['pmid']}]: {c['claims']}" for c in claims
            ])

            synthesis_prompt = f"""Synthesize the following research findings to answer the question.

CITATION RULES (MANDATORY):
1. When referencing information, cite as (PMID: XXXXXXXX)
2. ONLY cite PMIDs from the papers below - NEVER invent PMID numbers
3. Every factual claim must have a citation

Question: {question}

Findings from {len(claims)} papers:
{claims_text}

Provide a comprehensive synthesis that:
1. Answers the question directly
2. Cites specific PMIDs for each claim
3. Notes any contradictions or gaps
4. Suggests future research directions"""

            synthesis = llm.chat(synthesis_prompt, temperature=0.3, max_tokens=max_tokens)

            # Validate citations
            validation_result = process_llm_response(synthesis, valid_pmids)

            # Fetch complete bibliography metadata by PMID
            pmid_list = [str(c['pmid']) for c in claims]
            bibliography = fetch_paper_metadata_as_dict(pmid_list)

            progress_bar.progress(1.0)
            status_text.text("Complete!")

            # Estimate token counts
            context_tokens = len(claims_text) // 4
            output_tokens = len(synthesis) // 4

            st.session_state['research_result'] = {
                'question': question,
                'synthesis': synthesis,
                'claims': claims,
                'paper_count': len(claims),
                'bibliography': bibliography,
                'valid_pmids': valid_pmids,
                'validation': validation_result['validation'],
                'citation_warning': validation_result['warning'],
                'settings': research_settings,
                'context_tokens': context_tokens,
                'output_tokens': output_tokens
            }

        except Exception as e:
            st.error(f"Analysis error: {e}")

    # Display results
    if st.session_state.get('research_result'):
        result = st.session_state['research_result']
        st.markdown("---")

        # Show metadata section first
        render_output_metadata(
            settings=result.get('settings', {}),
            context_tokens=result.get('context_tokens', 0),
            output_tokens=result.get('output_tokens', 0),
            key_prefix="research_output"
        )

        st.markdown("---")

        # Show citation validation warning if any
        if result.get('citation_warning'):
            st.warning(result['citation_warning'])

        st.markdown("### Synthesis")
        st.markdown(result['synthesis'])

        # Citation validation summary
        validation = result.get('validation', {})
        if validation:
            cited_count = validation.get('citation_count', 0)
            valid_count = len(result.get('valid_pmids', set()))
            st.caption(f"Citations validated: {cited_count} PMIDs cited from {valid_count} source papers")

        # Individual paper claims
        with st.expander("Individual Paper Claims", expanded=False):
            for c in result.get('claims', []):
                st.markdown(f"**PMID {c['pmid']}** - {c['title']}")
                st.markdown(c['claims'])
                st.markdown("---")

        st.markdown("---")

        # Bibliography section using the new component
        bibliography = result.get('bibliography', {})
        claims = result.get('claims', [])

        if bibliography:
            # Convert bibliography dict to list format for the component
            papers_list = []
            for paper_id, meta in bibliography.items():
                papers_list.append({
                    'pmid': meta.get('pmid', ''),
                    'title': meta.get('title', 'Unknown title'),
                    'authors': meta.get('authors', ''),
                    'journal': meta.get('journal', ''),
                    'year': meta.get('year', ''),
                    'doi': meta.get('doi', '')
                })
            render_bibliography_cards(papers_list, key_prefix="research_biblio")

            # Save button
            st.markdown("---")
            render_save_button(
                query=result.get('question', ''),
                answer=result.get('synthesis', ''),
                settings=result.get('settings', {}),
                papers=papers_list,
                output_type="research_question",
                context_tokens=result.get('context_tokens', 0),
                output_tokens=result.get('output_tokens', 0),
                key_prefix="research"
            )
        elif claims:
            # Fallback
            st.markdown("#### Bibliography")
            for c in claims:
                pmid = c.get('pmid', '')
                pubmed_link = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
                st.markdown(f"- [{c.get('title', 'Unknown')[:70]}...]({pubmed_link}) (PMID: {pmid})")


# =============================================================================
# Panel: Systematic Review
# =============================================================================

def render_systematic_review_panel():
    """Render the Systematic Review panel with ad-hoc field configuration."""
    st.markdown("## Systematic Review")
    st.caption("Extract structured data from corpus papers")

    if not st.session_state.get('active_corpus_id'):
        st.info("Use Research → Systematic Review (B3) to build and select a corpus.")
        return

    corpus_id = st.session_state['active_corpus_id']
    corpus_name = st.session_state.get('active_corpus_name', 'Unknown')

    st.info(f"Active Corpus: **{corpus_name}**")

    tab_run, tab_results, tab_synthesis = st.tabs(["Configure & Run Extraction", "View Results", "Generate Report"])

    # -------------------------------------------------------------------------
    # Tab: Configure & Run Extraction (with inline field configuration)
    # -------------------------------------------------------------------------
    with tab_run:
        manager = ExtractionManager()

        # Get corpus papers for selection
        corpus_papers = manager.get_corpus_papers(corpus_id)
        corpus_pmid_set = set(str(p['pmid']) for p in corpus_papers)

        if not corpus_papers:
            st.warning("No papers in corpus. Add papers first using the Corpus Definition panel.")
            return

        # Get existing extractions to check for orphans
        existing_extractions = manager.get_extractions(corpus_id, limit=10000)
        extraction_pmid_set = set(str(ext['pmid']) for ext in existing_extractions)
        orphan_extractions = extraction_pmid_set - corpus_pmid_set

        # Status
        status = manager.get_extraction_status(corpus_id)
        col1, col2, col3, col4 = st.columns([1, 1, 1, 1])
        with col1:
            st.metric("Total Papers", status['total_papers'])
        with col2:
            st.metric("Extracted", status['extracted'])
        with col3:
            st.metric("Pending", status['pending'])
        with col4:
            if status['extracted'] > 0:
                if st.button("🗑️ Clear All", key="clear_extractions_run_tab", help="Delete all extractions for this corpus"):
                    st.session_state['confirm_clear_extractions'] = True

        # Confirmation dialog for clearing extractions
        if st.session_state.get('confirm_clear_extractions'):
            st.warning(f"⚠️ Delete all {status['extracted']} extractions? This cannot be undone.")
            col_confirm, col_cancel = st.columns(2)
            with col_confirm:
                if st.button("Yes, clear all extractions", key="confirm_clear_ext", type="primary"):
                    deleted = manager.delete_all_extractions(corpus_id)
                    st.session_state['confirm_clear_extractions'] = False
                    st.success(f"Deleted {deleted} extractions")
                    st.rerun()
            with col_cancel:
                if st.button("Cancel", key="cancel_clear_ext"):
                    st.session_state['confirm_clear_extractions'] = False
                    st.rerun()

        # Warning if there are orphan extractions (extractions for papers no longer in corpus)
        if orphan_extractions:
            st.warning(
                f"⚠️ **Corpus mismatch detected**: {len(orphan_extractions)} extraction(s) exist for papers "
                f"that are no longer in the corpus. Click 'Clear All' to remove stale extractions before re-running."
            )

        # Progress bar
        if status['total_papers'] > 0:
            progress = min(1.0, status['extracted'] / status['total_papers'])
            st.progress(progress)

        st.divider()

        # =====================================================================
        # Field Configuration (ad-hoc, inline)
        # =====================================================================
        # Auto-populate research question from corpus definition
        _corpus_mgr = CorpusManager(db_connect)
        corpus_def = _corpus_mgr.get_corpus(corpus_id)
        inherited_rq = (corpus_def or {}).get('research_question', '') or ''
        rq_key = "sr_research_question"
        if inherited_rq and rq_key not in st.session_state:
            st.session_state[rq_key] = inherited_rq

        research_question = st.text_area(
            "Research Question (for prompt generation)",
            placeholder="e.g., What is the therapeutic potential of GLP-1 receptor agonists for Parkinson's disease?",
            key=rq_key,
            height=80
        )

        if inherited_rq and research_question == inherited_rq:
            st.caption("Inherited from corpus definition.")
        elif inherited_rq and research_question != inherited_rq:
            st.caption("Edited — differs from corpus definition.")

        if not research_question.strip():
            st.warning("No research question set. The LLM will use generic context for relevance judgments. Consider setting a research question.")

        # Render the field configurator
        field_config = render_field_configurator(
            corpus_name=corpus_name,
            research_question=research_question,
            key_prefix="sr_field_config"
        )

        st.divider()
        # =====================================================================
        # Paper Selection
        # =====================================================================
        with st.expander(f"Paper Selection ({len(corpus_papers)} papers)", expanded=True):
            # Select all / none buttons
            col_all, col_none, col_pending = st.columns(3)

            # Helper to sync checkbox widget keys to match sr_selected_pmids
            def _sync_checkbox_keys(selected_pmids_set):
                for paper in corpus_papers[:100]:
                    pmid_str = str(paper['pmid'])
                    key = f"sr_paper_{pmid_str}"
                    st.session_state[key] = pmid_str in selected_pmids_set

            with col_all:
                if st.button("Select All", key="sr_select_all"):
                    all_pmids = [str(p['pmid']) for p in corpus_papers]
                    st.session_state['sr_selected_pmids'] = all_pmids
                    _sync_checkbox_keys(set(all_pmids))
                    st.rerun()
            with col_none:
                if st.button("Deselect All", key="sr_select_none"):
                    st.session_state['sr_selected_pmids'] = []
                    _sync_checkbox_keys(set())
                    st.rerun()
            with col_pending:
                if st.button("Select Pending Only", key="sr_select_pending"):
                    # Get already extracted PMIDs
                    extracted_pmids = set()
                    extractions = manager.get_extractions(corpus_id, limit=10000)
                    for ext in extractions:
                        extracted_pmids.add(str(ext['pmid']))
                    pending_pmids = [
                        str(p['pmid']) for p in corpus_papers
                        if str(p['pmid']) not in extracted_pmids
                    ]
                    st.session_state['sr_selected_pmids'] = pending_pmids
                    _sync_checkbox_keys(set(pending_pmids))
                    st.rerun()

            # Get already extracted PMIDs for status display
            extracted_pmids = set()
            extractions = manager.get_extractions(corpus_id, limit=10000)
            for ext in extractions:
                extracted_pmids.add(str(ext['pmid']))

            # Initialize selection state - both list and individual checkbox keys
            if 'sr_selected_pmids' not in st.session_state:
                st.session_state['sr_selected_pmids'] = [str(p['pmid']) for p in corpus_papers]

            # Initialize checkbox keys from the selection list
            for paper in corpus_papers[:100]:
                pmid_str = str(paper['pmid'])
                key = f"sr_paper_{pmid_str}"
                if key not in st.session_state:
                    st.session_state[key] = pmid_str in st.session_state['sr_selected_pmids']

            # Callback for checkbox changes - sync to pmid list
            def on_checkbox_change(pmid_str):
                key = f"sr_paper_{pmid_str}"
                if st.session_state.get(key, False):
                    if pmid_str not in st.session_state['sr_selected_pmids']:
                        st.session_state['sr_selected_pmids'].append(pmid_str)
                else:
                    if pmid_str in st.session_state['sr_selected_pmids']:
                        st.session_state['sr_selected_pmids'].remove(pmid_str)

            # Full-text cache
            ft_cache_key = '_fulltext_pmids_cache'
            ft_pmids = st.session_state.get(ft_cache_key, set())

            # Header
            hdr = st.columns([0.4, 0.3, 0.3, 0.8, 0.5, 5, 0.3])
            hdr[0].markdown("**Sel**")
            hdr[1].markdown("**#**")
            hdr[2].markdown("**St**")
            hdr[3].markdown("**PMID**")
            hdr[4].markdown("**Year**")
            hdr[5].markdown("**Title**")
            hdr[6].markdown("**FT**")

            # Paper list with checkboxes
            for idx, paper in enumerate(corpus_papers[:100], 1):  # Limit display for performance
                pmid_str = str(paper['pmid'])
                is_extracted = pmid_str in extracted_pmids
                status_icon = "✓" if is_extracted else "○"
                has_ft = pmid_str in ft_pmids

                row = st.columns([0.4, 0.3, 0.3, 0.8, 0.5, 5, 0.3])
                with row[0]:
                    st.checkbox(
                        "",
                        key=f"sr_paper_{pmid_str}",
                        on_change=on_checkbox_change,
                        args=(pmid_str,)
                    )
                row[1].caption(str(idx))
                row[2].caption(status_icon)
                row[3].caption(pmid_str)
                row[4].caption(str(paper.get('year', '')))
                title = paper.get('title', 'Unknown')[:70]
                row[5].caption(title)
                row[6].caption("FT" if has_ft else "")

            if len(corpus_papers) > 100:
                st.caption(f"Showing first 100 of {len(corpus_papers)} papers")

            selected_count = len(st.session_state['sr_selected_pmids'])
            already_extracted_count = len([p for p in st.session_state['sr_selected_pmids'] if p in extracted_pmids])
            st.markdown(f"**Selected for extraction: {selected_count} papers** ({already_extracted_count} already extracted, will be re-extracted)")

        # =====================================================================
        # Provider and Cost
        # =====================================================================
        provider = st.selectbox("LLM Provider", ["deepseek", "anthropic", "openai", "kimi"], key="systematic_provider")

        # Cost estimate
        selected_count = len(st.session_state.get('sr_selected_pmids', []))
        cost = estimate_extraction_cost(selected_count, provider)
        st.caption(f"Estimated cost for selected: ${cost['estimated_cost_usd']:.2f}")

        # =====================================================================
        # Start Extraction / Export
        # =====================================================================
        col_start, col_export, col_reset = st.columns(3)

        with col_start:
            if st.button("Start Extraction", key="start_extraction", type="primary", use_container_width=True):
                # Validate field configuration
                if not field_config:
                    st.error("Field configuration is incomplete")
                else:
                    selected_pmids = list(st.session_state.get('sr_selected_pmids', []))
                    if not selected_pmids:
                        st.warning("No papers selected for extraction")
                    else:
                        progress_bar = st.progress(0)
                        status_text = st.empty()

                        def update_progress(current, total, pmid):
                            progress_bar.progress(current / total)
                            status_text.text(f"Processing PMID {pmid} ({current}/{total})")

                        # Use ad-hoc extraction (no saved schema required)
                        result = manager.run_extraction_adhoc(
                            corpus_id=corpus_id,
                            prompt_template=field_config['prompt_template'],
                            common_fields=field_config['common_fields'],
                            specific_fields=field_config['specific_fields'],
                            provider=provider,
                            progress_callback=update_progress,
                            pmid_filter=selected_pmids,
                            skip_existing=False  # Allow re-extraction of papers
                        )

                        st.success(f"Processed: {result['processed']}, Errors: {result['errors']}")

                        # Show error details if any
                        if result.get('error_details'):
                            with st.expander(f"Error Details ({len(result['error_details'])} errors)", expanded=True):
                                for err in result['error_details'][:10]:  # Show first 10
                                    st.error(f"PMID {err['pmid']}: {err['error']}")

        with col_export:
            if st.button("Export Results", key="export_extraction", use_container_width=True):
                data = manager.export_extractions(corpus_id, format='json')
                st.download_button(
                    "Download JSON",
                    data=data,
                    file_name=f"extractions_{corpus_name}.json",
                    mime="application/json"
                )

        with col_reset:
            if st.button("Reset Fields", key="reset_field_config", use_container_width=True):
                clear_field_configuration("sr_field_config")
                st.rerun()

    # -------------------------------------------------------------------------
    # Tab: View Results
    # -------------------------------------------------------------------------
    with tab_results:
        manager = ExtractionManager()
        extractions = manager.get_extractions(corpus_id, limit=100)

        if not extractions:
            st.info("No extractions yet. Run extraction first.")
        else:
            st.markdown(f"**{len(extractions)} extractions**")

            # Summary statistics
            status = manager.get_extraction_status(corpus_id)
            col1, col2, col3, col4 = st.columns([1, 1, 1, 1])
            with col1:
                st.metric("High confidence", status['by_confidence'].get('high', 0))
            with col2:
                st.metric("Medium confidence", status['by_confidence'].get('medium', 0))
            with col3:
                st.metric("Low confidence", status['by_confidence'].get('low', 0))
            with col4:
                # Delete all extractions button
                if st.button("🗑️ Delete All", key="delete_all_extractions", type="secondary"):
                    st.session_state['confirm_delete_all_extractions'] = True

            # Confirmation dialog for deleting all extractions
            if st.session_state.get('confirm_delete_all_extractions'):
                st.warning(f"⚠️ Are you sure you want to delete all {len(extractions)} extractions?")
                col_confirm, col_cancel = st.columns(2)
                with col_confirm:
                    if st.button("Yes, delete all", key="confirm_delete_all", type="primary"):
                        deleted = manager.delete_all_extractions(corpus_id)
                        st.session_state['confirm_delete_all_extractions'] = False
                        st.success(f"Deleted {deleted} extractions")
                        st.rerun()
                with col_cancel:
                    if st.button("Cancel", key="cancel_delete_all"):
                        st.session_state['confirm_delete_all_extractions'] = False
                        st.rerun()

            st.divider()

            # Display extractions
            for ext in extractions[:20]:
                pmid = ext['pmid']
                title_preview = ext.get('title', '')[:50] if ext.get('title') else 'No title'
                with st.expander(f"PMID {pmid} - {title_preview}..."):
                    # Delete single extraction button
                    col_content, col_delete = st.columns([5, 1])
                    with col_delete:
                        if st.button("🗑️", key=f"delete_ext_{pmid}", help="Delete this extraction"):
                            if manager.delete_extraction(corpus_id, str(pmid)):
                                st.success(f"Deleted extraction for PMID {pmid}")
                                st.rerun()
                            else:
                                st.error("Failed to delete extraction")

                    with col_content:
                        extraction_data = ext.get('extraction', {})
                        if isinstance(extraction_data, str):
                            extraction_data = json.loads(extraction_data)

                        for key, value in extraction_data.items():
                            if isinstance(value, dict):
                                st.json(value)
                            else:
                                st.markdown(f"**{key}**: {value}")

    # -------------------------------------------------------------------------
    # Tab: Generate Report (Synthesis)
    # -------------------------------------------------------------------------
    with tab_synthesis:
        render_synthesis_tab(corpus_id, corpus_name)

# =============================================================================
# Panel: Bibliometrics
# =============================================================================

def render_bibliometrics_panel():
    """Render the Bibliometrics panel."""
    st.markdown("## Bibliometrics")
    st.caption("Publication analytics for your corpus")

    if not st.session_state.get('active_corpus_id'):
        st.info("Select a corpus to view bibliometrics, or analyze all papers")
        use_all = st.checkbox("Analyze all papers in database", value=True)
    else:
        corpus_name = st.session_state.get('active_corpus_name', 'Unknown')
        st.info(f"Analyzing corpus: **{corpus_name}**")
        use_all = False

    # Get papers to analyze
    if use_all:
        with db_connect() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT pmid FROM pubmed.papers LIMIT 10000")
                pmids = [row[0] for row in cur.fetchall()]
    else:
        pmids = st.session_state.get('corpus_pmids', [])

    if not pmids:
        st.warning("No papers to analyze")
        return

    st.markdown(f"**Analyzing {len(pmids)} papers**")

    # Year distribution
    st.markdown("### Publication Years")
    with db_connect() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT year, COUNT(*) FROM pubmed.papers
                WHERE pmid = ANY(%s::text[]) AND year IS NOT NULL
                GROUP BY year ORDER BY year
            """, (pmids,))
            year_data = cur.fetchall()

    if year_data:
        df_years = pd.DataFrame(year_data, columns=['Year', 'Count'])
        st.bar_chart(df_years.set_index('Year'))

    # Top journals
    st.markdown("### Top Journals")
    with db_connect() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT journal, COUNT(*) as cnt FROM pubmed.papers
                WHERE pmid = ANY(%s::text[]) AND journal IS NOT NULL
                GROUP BY journal ORDER BY cnt DESC LIMIT 15
            """, (pmids,))
            journal_data = cur.fetchall()

    if journal_data:
        df_journals = pd.DataFrame(journal_data, columns=['Journal', 'Count'])
        st.dataframe(df_journals, width='stretch', hide_index=True)

    # MeSH analysis
    st.markdown("### Top MeSH Terms")
    mesh_terms = get_mesh_frequencies(pmids[:1000], min_count=5, exclude_generic=True)

    if mesh_terms:
        df_mesh = pd.DataFrame(mesh_terms[:20])  # Top 20
        df_mesh.columns = ['MeSH Term', 'Count', '%']
        st.dataframe(df_mesh, width='stretch', hide_index=True)


# =============================================================================
# Main App Logic
# =============================================================================

# Show paper detail dialog if a paper is selected (appears at top of content)
render_paper_detail_dialog()

if panel == "Knowledge Map":
    with db_connect() as conn:
        render_knowledge_map_panel(conn)

elif panel == "Research":
    with db_connect() as conn:
        render_research_panel(conn)

elif panel == "Legacy":
    # Legacy panels for backward compatibility
    legacy_panel = st.radio(
        "Legacy panel",
        ["Corpus Definition", "Quick Question", "Research Question",
         "Systematic Review", "Bibliometrics"],
        horizontal=True,
        label_visibility="collapsed",
    )
    if legacy_panel == "Corpus Definition":
        render_corpus_definition_panel()
    elif legacy_panel == "Quick Question":
        render_quick_question_panel()
    elif legacy_panel == "Research Question":
        render_research_question_panel()
    elif legacy_panel == "Systematic Review":
        render_systematic_review_panel()
    elif legacy_panel == "Bibliometrics":
        render_bibliometrics_panel()
