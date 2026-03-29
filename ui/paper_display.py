"""
ui/paper_display.py — Paper display components extracted from app_r.py.

Provides:
- _show_paper_dialog: Modal paper detail with authors, abstract, MeSH
- _cb_paper_list: Tabular paper list with selection, filtering, pagination
- render_bibliography_cards: Numbered bibliography with author/DOI formatting
- render_paper_detail_dialog: Top-level dialog trigger check
"""

from __future__ import annotations

from typing import Any, Dict, List

import streamlit as st

from corpus.paper_biblio import get_paper_biblio, get_pubmed_url, get_doi_url
from corpus.corpus_manager import CorpusManager
from store.db import connect as db_connect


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


def render_bibliography_cards(
    papers: List[Dict[str, Any]],
    key_prefix: str = "biblio_cards",
    show_fulltext_link: bool = True,
):
    """
    Render bibliography in format: [N] Authors (Year). Title. Journal. PMID:link
    Title links to fulltext (DOI), PMID links to PubMed.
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
        journal_year = (
            f"*{journal}*, {year}" if journal and year
            else (f"*{journal}*" if journal else str(year) or "")
        )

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


def _cb_paper_list(
    papers: List[Dict[str, Any]],
    key_prefix: str,
    corpus_id: int = None,
    show_add: bool = False,
    show_remove: bool = False,
    max_rows: int = 50,
    screening_results: Dict[int, Dict] = None,
):
    """
    Paper list with columns: # | checkbox | PMID (popup) | [AI] | Title | Year | FT
    When screening_results is provided, adds AI verdict column and sorting.
    """
    if not papers:
        st.info("No papers to display.")
        return

    has_screening = bool(screening_results)

    # --- Verdict filtering and sorting ---
    if has_screening:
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
                               ('unchunkable','error_read','error_extract',
                                'misnamed_pdf','landing_page_pending'))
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
            st.caption(
                f"Showing {start+1}-{end} of {total} papers "
                f"(page {current_page+1}/{total_pages})"
            )
        else:
            st.caption(f"{total} papers")

    epoch_key = f'{key_prefix}_sel_epoch'

    if has_screening:
        # Verdict-specific selection buttons
        with ctrl[1]:
            n_rel = sum(1 for p in papers if p.get('_verdict') == 'relevant')
            if n_rel and st.button(
                f"Select all RELEVANT ({n_rel})", key=f"{key_prefix}_sel_rel"
            ):
                for p in papers:
                    if p.get('_verdict') == 'relevant':
                        st.session_state[sel_key].add(str(p['pmid']))
                st.session_state[epoch_key] = st.session_state.get(epoch_key, 0) + 1
                st.rerun()
        with ctrl[2]:
            n_mar = sum(1 for p in papers if p.get('_verdict') == 'marginal')
            if n_mar and st.button(
                f"Select all MARGINAL ({n_mar})", key=f"{key_prefix}_sel_mar"
            ):
                for p in papers:
                    if p.get('_verdict') == 'marginal':
                        st.session_state[sel_key].add(str(p['pmid']))
                st.session_state[epoch_key] = st.session_state.get(epoch_key, 0) + 1
                st.rerun()
        with ctrl[3]:
            if st.session_state[sel_key]:
                if st.button("Deselect all", key=f"{key_prefix}_desel_all"):
                    st.session_state[sel_key] = set()
                    st.session_state[epoch_key] = st.session_state.get(epoch_key, 0) + 1
                    st.rerun()
        with ctrl[4]:
            if total > max_rows:
                nc = st.columns(3)
                with nc[0]:
                    if current_page > 0 and st.button(
                        "\u25c0", key=f"{key_prefix}_prev"
                    ):
                        st.session_state[page_key] = current_page - 1
                        st.rerun()
                with nc[1]:
                    st.caption(f"{current_page+1}/{total_pages}")
                with nc[2]:
                    if current_page < total_pages - 1 and st.button(
                        "\u25b6", key=f"{key_prefix}_next"
                    ):
                        st.session_state[page_key] = current_page + 1
                        st.rerun()
    else:
        # Generic selection buttons (no screening)
        with ctrl[1]:
            all_pmids = set(str(p.get('pmid', '')) for p in papers)
            not_sel = all_pmids - st.session_state[sel_key]
            if not_sel:
                if st.button(
                    f"Select All ({len(all_pmids)})", key=f"{key_prefix}_sel_all"
                ):
                    st.session_state[sel_key] = all_pmids.copy()
                    st.session_state[epoch_key] = st.session_state.get(epoch_key, 0) + 1
                    st.rerun()
            else:
                st.caption("All selected")
        with ctrl[2]:
            if st.session_state[sel_key]:
                if st.button("Deselect All", key=f"{key_prefix}_desel_all"):
                    st.session_state[sel_key] = set()
                    st.session_state[epoch_key] = st.session_state.get(epoch_key, 0) + 1
                    st.rerun()
        with ctrl[3]:
            if total > max_rows:
                nc = st.columns(3)
                with nc[0]:
                    if current_page > 0 and st.button(
                        "\u25c0", key=f"{key_prefix}_prev"
                    ):
                        st.session_state[page_key] = current_page - 1
                        st.rerun()
                with nc[1]:
                    st.caption(f"{current_page+1}/{total_pages}")
                with nc[2]:
                    if current_page < total_pages - 1 and st.button(
                        "\u25b6", key=f"{key_prefix}_next"
                    ):
                        st.session_state[page_key] = current_page + 1
                        st.rerun()

    # Header — add AI column when screening results present
    if has_screening:
        col_spec = [0.3, 0.4, 0.9, 0.5, 3.9, 0.6, 0.3]
        hdr = st.columns(col_spec)
        hdr[0].markdown("**#**")
        hdr[1].markdown("**\u2610**")
        hdr[2].markdown("**PMID**")
        hdr[3].markdown("**AI**")
        hdr[4].markdown("**Title**")
        hdr[5].markdown("**Year**")
        hdr[6].markdown("**FT**")
    else:
        col_spec = [0.3, 0.4, 0.9, 4.5, 0.6, 0.3]
        hdr = st.columns(col_spec)
        hdr[0].markdown("**#**")
        hdr[1].markdown("**\u2610**")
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

    # Selection epoch — incremented on bulk select/deselect to force
    # Streamlit to treat checkbox keys as new widgets.
    epoch_key = f'{key_prefix}_sel_epoch'
    if epoch_key not in st.session_state:
        st.session_state[epoch_key] = 0
    epoch = st.session_state[epoch_key]

    # Rows
    for i, paper in enumerate(display):
        row_num = start + i + 1
        pmid = str(paper.get('pmid', ''))
        is_selected = pmid in selected
        has_ft = pmid in ft_pmids
        title = paper.get('title') or 'No title'
        if len(title) > 75:
            title = title[:75] + "..."

        row = st.columns(col_spec)
        with row[0]:
            st.caption(str(row_num))
        with row[1]:
            # Key includes epoch so bulk operations create fresh widgets
            chk_key = f"{key_prefix}_chk_{pmid}_e{epoch}"
            checked = st.checkbox(
                "", value=is_selected, key=chk_key,
                label_visibility="collapsed",
            )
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
        if st.button(
            f"Add Selected to Corpus ({sel_count})",
            key=f"{key_prefix}_add_btn",
            type="primary",
            use_container_width=True,
        ):
            mgr = CorpusManager(db_connect)
            pmid_list = [int(p) for p in selected]
            mgr.add_papers(corpus_id, pmid_list, reason='manual')
            st.session_state[sel_key] = set()
            st.session_state['corpus_pmids'] = mgr.get_corpus_papers(corpus_id)
            st.session_state.pop('_fulltext_pmids_cache', None)
            st.success(f"Added {sel_count} papers to corpus.")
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
                    mgr.add_papers(
                        corpus_id, [int(p) for p in relevant_pmids],
                        reason='ai_screen',
                    )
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
                    mgr.add_papers(
                        corpus_id, [int(p) for p in combined],
                        reason='ai_screen',
                    )
                    st.session_state['corpus_pmids'] = mgr.get_corpus_papers(corpus_id)
                    st.session_state.pop('_fulltext_pmids_cache', None)
                    st.success(
                        f"Added {len(combined)} papers (relevant + marginal) to corpus."
                    )
                    st.rerun()

    if show_remove and corpus_id is not None and sel_count > 0:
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
            if st.button(
                f"Remove Selected from Corpus ({sel_count})",
                key=f"{key_prefix}_rm_btn",
                type="secondary",
                use_container_width=True,
            ):
                st.session_state[f'{key_prefix}_confirm_remove'] = True
                st.rerun()
