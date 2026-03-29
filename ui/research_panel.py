"""
ui/research_panel.py - Research panel for Streamlit.

Provides the unified research interface with:
- Persistent research question (shared across B1/B2/B3)
- Collection scope display
- B1: Quick Answer (transient, ~15-20 papers)
- B2: Research Analysis (transient, ~40-50 papers, MeSH boost)
- B3: Systematic Review (persistent, triggers corpus builder)
"""

import streamlit as st

from reviews.question_manager import (
    save_question, load_questions, get_question,
    update_question_mode, update_question_scope,
    delete_question,
)
from corpus.knowledge_map import get_scope_paper_count
from rag.dual_search import search_with_scope
from rag.pipeline import (
    build_sciai_context, make_prompt, process_llm_response,
)
from ui.components import fetch_paper_metadata_as_dict
from rag.llm import LLMClient


def render_research_panel(conn):
    """Main entry point for the Research panel."""
    st.header("Research")

    # --- Question persistence ---
    _render_question_section(conn)

    question = st.session_state.get('research_question_text', '')
    cluster_ids = list(st.session_state.get('selected_cluster_ids', set()))
    question_id = st.session_state.get('research_question_id')

    # Auto-persist scope to DB when it differs from what's stored
    if question_id and cluster_ids:
        q = get_question(conn, question_id)
        if q and sorted(cluster_ids) != sorted(q.get('cluster_ids') or []):
            update_question_scope(conn, question_id, cluster_ids)

    if not question:
        st.caption("Enter a research question above to begin.")
        return

    # --- Scope display ---
    if cluster_ids:
        n_papers = get_scope_paper_count(conn, cluster_ids)
        with conn.cursor() as cur:
            # Bug 6.6: show cluster labels with top MeSH terms, not just IDs
            cur.execute("""
                SELECT cluster_id, label
                FROM ops.mesh_clusters
                WHERE cluster_id = ANY(%s)
                ORDER BY cluster_id
            """, (cluster_ids,))
            rows = cur.fetchall()
            scope_label = ", ".join(
                f"C{r[0]} ({r[1]})" for r in rows
            )
        col_scope, col_clear = st.columns([6, 1])
        with col_scope:
            st.info(f"**Scope:** {scope_label} — ~{n_papers:,} papers in scope")
        with col_clear:
            if st.button("Clear scope", key="research_clear_scope"):
                st.session_state['selected_cluster_ids'] = set()
                if question_id:
                    update_question_scope(conn, question_id, None)
                st.rerun()
    else:
        st.caption("No scope set — searching all ~180K papers.")

    # --- Depth mode tabs (B3 first, as default) ---
    tab_b3, tab_b2, tab_b1 = st.tabs([
        "B3: Systematic Review",
        "B2: Research Analysis",
        "B1: Quick Answer",
    ])

    with tab_b3:
        _render_b3_systematic(conn, question, cluster_ids, question_id)

    with tab_b2:
        _render_b2_research(conn, question, cluster_ids, question_id)

    with tab_b1:
        _render_b1_quick(conn, question, cluster_ids, question_id)


def _render_question_section(conn):
    """Render the question input + save/load dropdown."""

    # Load saved questions for dropdown
    saved = load_questions(conn)
    options = ["(New question)"] + [
        f"[{q['question_id']}] {q['question_text'][:80]}"
        for q in saved
    ]

    # Compute default index: if a question is loaded, select it in dropdown
    default_idx = 0
    current_qid = st.session_state.get('research_question_id')
    if current_qid:
        for i, q in enumerate(saved):
            if q['question_id'] == current_qid:
                default_idx = i + 1  # +1 for "(New question)" at index 0
                break
        # Ensure selectbox widget value matches the expected selection.
        # Streamlit caches widget values by key and ignores `index` if the
        # key already exists. Force sync when session state says a question
        # is active but the widget would show something else.
        expected_option = options[default_idx] if default_idx < len(options) else None
        stored_widget = st.session_state.get('research_question_selector')
        if expected_option and stored_widget != expected_option:
            st.session_state['research_question_selector'] = expected_option

    col_dd, col_del = st.columns([6, 1])
    with col_dd:
        selected = st.selectbox(
            "Saved questions",
            options,
            index=default_idx,
            key="research_question_selector",
        )
    with col_del:
        st.markdown("")  # spacer to align with selectbox
        if current_qid and st.button("Delete", key="research_delete_q"):
            delete_question(conn, current_qid)
            # Clear loaded state
            for k in ['research_question_id', 'research_question_text',
                       '_research_loaded_qid', 'b3_corpus_id',
                       'b3_corpus_builder_open', 'b3_step']:
                st.session_state.pop(k, None)
            st.rerun()

    # If user selected a saved question, load it
    prev_qid = st.session_state.get('_research_loaded_qid')
    loaded_qid = None
    if selected != "(New question)":
        loaded_qid = int(selected.split(']')[0].strip('['))

    if loaded_qid and loaded_qid != prev_qid:
        # Switching to a different question (or first-time sync)
        q = get_question(conn, loaded_qid)
        if q:
            st.session_state['research_question_id'] = q['question_id']
            st.session_state['research_question_text'] = q['question_text']
            st.session_state['research_question_input'] = q['question_text']
            st.session_state['_research_loaded_qid'] = loaded_qid
            if q['cluster_ids']:
                st.session_state['selected_cluster_ids'] = set(q['cluster_ids'])
            # Only reset B3 state if genuinely switching questions
            # (prev_qid exists AND differs from loaded_qid)
            if prev_qid and prev_qid != loaded_qid:
                for k in ['b3_corpus_id', 'b3_step', 'b3_tiers',
                           'b3_current_tier']:
                    st.session_state.pop(k, None)
            # Sync corpus link from DB
            if q.get('corpus_id'):
                st.session_state['b3_corpus_id'] = q['corpus_id']
            st.rerun()

    # Question text input
    question_text = st.text_area(
        "Research Question",
        value=st.session_state.get('research_question_text', ''),
        height=80,
        key="research_question_input",
        placeholder="e.g., What is the genetic architecture of Parkinson's disease?",
    )
    st.session_state['research_question_text'] = question_text

    # Save button
    col_save, col_info = st.columns([1, 3])
    with col_save:
        if st.button("Save question", key="research_save_q"):
            if question_text.strip():
                clean_text = question_text.strip().strip('"').strip("'").strip()
                # Bug 6.1: detect if question text changed from a previously
                # saved question — clear scope only when switching questions,
                # not on first save of a new question
                prev_qid = st.session_state.get('research_question_id')
                text_changed = False
                if prev_qid:
                    prev_q = get_question(conn, prev_qid)
                    if prev_q and prev_q['question_text'] != clean_text:
                        text_changed = True
                if text_changed:
                    # Question text changed — clear scope so old scope
                    # doesn't bleed into a different research question
                    st.session_state['selected_cluster_ids'] = set()
                    cluster_ids = None
                else:
                    cluster_ids = list(
                        st.session_state.get('selected_cluster_ids', set())
                    ) or None
                qid = save_question(conn, clean_text, cluster_ids)
                st.session_state['research_question_id'] = qid
                st.session_state['_research_loaded_qid'] = qid
                st.session_state['research_question_text'] = clean_text
                if text_changed:
                    # Reset B3 state for new question
                    for k in ['b3_corpus_id', 'b3_corpus_builder_open',
                              'b3_step', 'b3_tiers', 'b3_current_tier']:
                        st.session_state.pop(k, None)
                st.success(f"Question saved (ID: {qid})")
                st.rerun()
            else:
                st.error("Enter a question first")
    with col_info:
        if st.session_state.get('research_question_id'):
            st.caption(f"Question ID: {st.session_state['research_question_id']}")


def _render_b1_quick(conn, question, cluster_ids, question_id):
    """
    B1: Quick Answer — identical to current Quick Question but with scope.
    K=15-20 papers, 1 LLM call, transient.
    """
    st.caption("Fast single-query answer. No corpus created.")

    # Settings
    col1, col2 = st.columns(2)
    with col1:
        provider = st.selectbox(
            "LLM Provider", ["deepseek", "anthropic", "openai", "kimi"],
            key="b1_provider",
        )
    with col2:
        k_papers = st.slider(
            "Papers to retrieve", 5, 30, 20, key="b1_k",
        )

    if st.button("Run Quick Answer", key="b1_run", type="primary"):
        if question_id:
            update_question_mode(conn, question_id, 'quick')

        with st.spinner("Searching..."):
            _run_search_and_answer(
                conn, question, cluster_ids,
                k=k_papers, provider=provider, mesh_boost=False,
                max_tokens=2000, result_key='b1_result',
            )

    # Display result
    _display_answer(st.session_state.get('b1_result'), key_prefix="b1")


def _render_b2_research(conn, question, cluster_ids, question_id):
    """
    B2: Research Analysis — enhanced version with MeSH boost.
    K=40-50 papers, structured output, transient.
    """
    st.caption("Multi-paper synthesis with MeSH boost. No corpus created.")

    col1, col2, col3 = st.columns(3)
    with col1:
        provider = st.selectbox(
            "LLM Provider", ["anthropic", "deepseek", "openai", "kimi"],
            key="b2_provider",
        )
    with col2:
        k_papers = st.slider(
            "Papers to retrieve", 20, 80, 40, key="b2_k",
        )
    with col3:
        b2_threshold = st.slider(
            "Similarity threshold", 0.0, 0.9, 0.30, step=0.05,
            key="b2_threshold",
        )

    if st.button("Run Research Analysis", key="b2_run", type="primary"):
        if question_id:
            update_question_mode(conn, question_id, 'research')

        with st.spinner("Searching with MeSH boost..."):
            _run_search_and_answer(
                conn, question, cluster_ids,
                k=k_papers, provider=provider, mesh_boost=True,
                max_tokens=4000, result_key='b2_result',
                min_similarity=b2_threshold,
            )

    # Display result
    _display_answer(st.session_state.get('b2_result'), key_prefix="b2")


def _render_b3_systematic(conn, question, cluster_ids, question_id):
    """
    B3: Systematic Review — corpus builder panel.
    Requires collection scope.
    """
    if not cluster_ids:
        st.warning(
            "B3 requires a collection scope. "
            "Go to the **Knowledge Map** panel and select at least one collection."
        )
        return

    # Auto-activate corpus if question has one
    if question_id:
        q = get_question(conn, question_id)
        if q and q.get('corpus_id'):
            corpus_id = q['corpus_id']
            if st.session_state.get('b3_corpus_id') != corpus_id:
                st.session_state['b3_corpus_id'] = corpus_id
                from ui.corpus_builder import _activate_corpus
                _activate_corpus(corpus_id)

    # Always render corpus builder directly — no intermediate state
    from ui.corpus_builder import render_corpus_builder
    render_corpus_builder(conn, question_id, question, cluster_ids)


# ---------------------------------------------------------------------------
# Shared search + answer helpers
# ---------------------------------------------------------------------------

def _run_search_and_answer(
    conn, question, cluster_ids,
    k, provider, mesh_boost, max_tokens, result_key,
    min_similarity=0.30,
):
    """Run scoped search, build context, call LLM, store result."""
    try:
        # Scope-aware search
        paper_results = search_with_scope(
            query=question,
            k=k,
            cluster_ids=cluster_ids or None,
            conn=conn,
            mesh_boost=mesh_boost,
            min_similarity=min_similarity,
        )

        # Build context from chunks
        all_chunks = []
        for paper in paper_results:
            for chunk in paper.chunks[:2]:
                chunk_copy = dict(chunk)
                chunk_copy['pmid'] = paper.pmid
                if 'paper_id' not in chunk_copy:
                    chunk_copy['paper_id'] = paper.pmid
                all_chunks.append(chunk_copy)

        context, sources_list, valid_pmids = build_sciai_context(
            all_chunks, max_chars=15000 if k <= 20 else 30000
        )
        prompt = make_prompt(question, context)

        # LLM call
        llm = LLMClient(provider=provider)
        answer = llm.chat(prompt, temperature=0.3, max_tokens=max_tokens)

        # Validate citations
        validation_result = process_llm_response(answer, valid_pmids)

        # Fetch bibliography
        pmid_list = [str(s['pmid']) for s in sources_list if s.get('pmid')]
        bibliography = fetch_paper_metadata_as_dict(pmid_list) if pmid_list else {}

        st.session_state[result_key] = {
            'query': question,
            'answer': answer,
            'sources': sources_list,
            'bibliography': bibliography,
            'valid_pmids': valid_pmids,
            'validation': validation_result['validation'],
            'citation_warning': validation_result.get('warning'),
            'provider': provider,
            'k': k,
            'n_papers': len(paper_results),
        }

    except Exception as e:
        st.error(f"Error: {e}")


def _display_answer(result, key_prefix="res"):
    """Display a search+answer result."""
    if not result:
        return

    st.markdown("---")

    # Metadata
    st.caption(
        f"Provider: {result.get('provider', '?')} | "
        f"Papers found: {result.get('n_papers', 0)} | "
        f"K: {result.get('k', 0)}"
    )

    # Citation warning
    if result.get('citation_warning'):
        st.warning(result['citation_warning'])

    # Answer
    st.markdown("### Answer")
    st.markdown(result['answer'])

    # Citation stats
    validation = result.get('validation', {})
    if validation:
        cited = validation.get('citation_count', 0)
        available = len(result.get('valid_pmids', set()))
        if cited > 0:
            st.caption(f"Citations: {cited} PMIDs cited from {available} available")

    # Bibliography — numbered format: [N] Authors (Year). Title. Journal. PMID:link
    bibliography = result.get('bibliography', {})
    biblio_lines = []
    if bibliography:
        st.markdown("---")
        st.markdown("### Bibliography")
        for i, (pid, meta) in enumerate(bibliography.items(), 1):
            pmid = meta.get('pmid', pid)
            title = meta.get('title', 'Unknown title')
            year = meta.get('year', '')
            journal = meta.get('journal', '')
            doi = meta.get('doi', '')
            authors = meta.get('authors', '')

            # Truncate author list
            author_list = authors.split(', ') if authors else []
            if len(author_list) > 3:
                author_str = ', '.join(author_list[:3]) + ' et al.'
            else:
                author_str = authors or ''

            # Links
            pubmed_url = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
            pmid_display = f"[PMID:{pmid}]({pubmed_url})"
            if doi:
                title_display = f"[{title}](https://doi.org/{doi})"
            else:
                title_display = title

            # Journal/year
            journal_year = f"*{journal}*" if journal else ""

            parts = [f"[{i}]"]
            if author_str:
                parts.append(f"{author_str} ({year}).")
            parts.append(f"{title_display}.")
            if journal_year:
                parts.append(f"{journal_year}.")
            parts.append(pmid_display)

            line = " ".join(parts)
            st.markdown(line)
            # Plain text version for download
            biblio_lines.append(
                f"[{i}] {author_str} ({year}). {title}. "
                f"{journal or ''}. PMID:{pmid}"
            )

    # Download button
    answer_text = result.get('answer', '')
    query = result.get('query', '')
    download_md = f"# Research Analysis\n\n"
    download_md += f"**Question:** {query}\n\n"
    download_md += f"---\n\n{answer_text}\n\n"
    if biblio_lines:
        download_md += "---\n\n## Bibliography\n\n"
        download_md += "\n\n".join(biblio_lines)
        download_md += "\n"

    st.markdown("---")
    st.download_button(
        label="Download as Markdown",
        data=download_md,
        file_name=f"{key_prefix}_analysis.md",
        mime="text/markdown",
        key=f"{key_prefix}_download",
    )
