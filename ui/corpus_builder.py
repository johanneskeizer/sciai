"""
ui/corpus_builder.py - B3 Corpus Builder UI for Streamlit.

Four sequential steps:
1. BUILD CORPUS (four-tier retrieval + LLM screening + curation)
2. EXTRACT (reuse existing extraction machinery)
3. SYNTHESIZE (batch synthesis)
4. REPORT (meta-synthesis + download)
"""

import streamlit as st
import pandas as pd

from corpus.corpus_manager import CorpusManager, CorpusDefinition
from corpus.tiered_retrieval import (
    run_tiered_retrieval, run_delta_retrieval,
    enrich_papers_with_metadata, enrich_papers_with_collections,
    screen_tier_llm, add_papers_to_corpus, get_mesh_coverage,
)
from corpus.knowledge_map import get_scope_paper_count
from reviews.question_manager import link_corpus
from store.db import connect as db_connect


def _activate_corpus(corpus_id: int, name: str = None):
    """Bridge b3_corpus_id to active_corpus_id so sidebar and other panels see it."""
    st.session_state['active_corpus_id'] = corpus_id
    if name:
        st.session_state['active_corpus_name'] = name
    else:
        cm = CorpusManager(db_connect)
        info = cm.get_corpus(corpus_id)
        st.session_state['active_corpus_name'] = info['name'] if info else f"Corpus {corpus_id}"
    cm = CorpusManager(db_connect)
    st.session_state['corpus_pmids'] = cm.get_corpus_papers(corpus_id)


def _compute_current_step(conn, corpus_id: int | None) -> int:
    """Compute the current step from DB state, not just session state."""
    if not corpus_id:
        return 1

    with conn.cursor() as cur:
        cur.execute("""
            SELECT
                cd.corpus_complete,
                (SELECT COUNT(*)
                 FROM reviews.extractions e
                 WHERE e.corpus_id = cd.corpus_id
                   AND (e.extraction_failed IS NULL OR e.extraction_failed = false)
                ) AS extracted_count,
                (SELECT COUNT(*)
                 FROM reviews.corpus_papers cp
                 WHERE cp.corpus_id = cd.corpus_id
                   AND NOT COALESCE(cp.manually_excluded, false)
                ) AS eligible_count,
                (SELECT COUNT(*)
                 FROM reviews.batch_syntheses bs
                 WHERE bs.corpus_id = cd.corpus_id
                ) AS batch_count,
                (SELECT report_markdown IS NOT NULL
                 FROM reviews.meta_syntheses ms
                 WHERE ms.corpus_id = cd.corpus_id
                 ORDER BY ms.created_at DESC LIMIT 1
                ) AS report_done
            FROM reviews.corpus_definitions cd
            WHERE cd.corpus_id = %s
        """, (corpus_id,))
        row = cur.fetchone()

    if not row:
        return 1

    corpus_complete, extracted_count, eligible_count, batch_count, report_done = row

    if not corpus_complete:
        return 1

    # 80% extraction threshold
    if eligible_count > 0 and extracted_count / eligible_count < 0.80:
        return 2

    if batch_count == 0:
        return 3

    if not report_done:
        return 4

    return 4  # all done


def render_corpus_builder(conn, question_id, question, cluster_ids):
    """
    Main entry point for B3 corpus builder.

    Renders 4 sequential steps with progress tracking.
    """
    st.markdown("---")

    # Check for existing corpus linked to this question
    corpus_id = st.session_state.get('b3_corpus_id')

    if not corpus_id:
        # Check if question already has a corpus
        if question_id:
            from reviews.question_manager import get_question
            q = get_question(conn, question_id)
            if q and q.get('corpus_id'):
                corpus_id = q['corpus_id']
                st.session_state['b3_corpus_id'] = corpus_id
                _activate_corpus(corpus_id)

    # Compute max reachable step from DB (for the step indicator)
    max_step = _compute_current_step(conn, corpus_id)

    # Allow manual navigation: if user clicked "Back to ...", honour it
    # as long as the requested step is reachable (≤ max_step).
    requested = st.session_state.get('b3_step')
    if requested is not None and 1 <= requested <= max_step:
        step = requested
    else:
        step = max_step
        st.session_state['b3_step'] = step

    # Step indicator row — clickable so user can navigate freely
    steps_display = ["Build Corpus", "Extract", "Synthesize", "Report"]
    step_cols = st.columns(4)
    for i, (col, label) in enumerate(zip(step_cols, steps_display), 1):
        if i <= max_step:
            if i == step:
                col.info(f"**{label}**")
            elif i < max_step:
                if col.button(f"\u2713 {label}", key=f"b3_step_nav_{i}"):
                    st.session_state['b3_step'] = i
                    st.rerun()
            else:
                if col.button(label, key=f"b3_step_nav_{i}"):
                    st.session_state['b3_step'] = i
                    st.rerun()
        else:
            col.caption(f"\U0001F512 {label}")

    st.markdown("---")

    if step == 1:
        _render_step1_build(conn, question_id, question, cluster_ids, corpus_id)
    elif step == 2:
        from ui.step2_extract import render_step2_extract
        render_step2_extract(conn, corpus_id, question)
    elif step == 3:
        from ui.step3_synthesize import render_step3_synthesize
        render_step3_synthesize(conn, corpus_id, question)
    elif step == 4:
        from ui.step4_report import render_step4_report
        render_step4_report(conn, corpus_id, question)


# ---------------------------------------------------------------------------
# Step 1: Build Corpus
# ---------------------------------------------------------------------------

def _render_step1_build(conn, question_id, question, cluster_ids, corpus_id):
    """Render the corpus building step with four-tier retrieval."""

    # Create corpus if not exists
    if not corpus_id:
        st.markdown("### Create Corpus")
        corpus_name = st.text_input(
            "Corpus name",
            value=question[:60] if question else "Systematic Review",
            key="b3_corpus_name",
        )
        if st.button("Create Corpus", key="b3_create_corpus"):
            cm = CorpusManager(db_connect)
            definition = CorpusDefinition(
                name=corpus_name,
                description=f"B3 systematic review corpus for: {question}",
                semantic_query=question,
                research_question=question,
            )
            corpus_id = cm.create_corpus(definition)

            # Link to question and set scope
            if question_id:
                link_corpus(conn, question_id, corpus_id)

            # Set cluster_ids on corpus
            with conn.cursor() as cur:
                cur.execute("""
                    UPDATE reviews.corpus_definitions
                    SET cluster_ids = %s, knowledge_scope = %s
                    WHERE corpus_id = %s
                """, (cluster_ids, f"Collections: {cluster_ids}", corpus_id))
                conn.commit()

            st.session_state['b3_corpus_id'] = corpus_id
            _activate_corpus(corpus_id, name=corpus_name)
            st.success(f"Corpus created (ID: {corpus_id})")
            st.rerun()
        return

    # ==================================================================
    # SECTION 1: Corpus Builder — Search
    # ==================================================================
    st.subheader("Corpus Builder")

    # Load search params from DB
    with conn.cursor() as cur:
        cur.execute("""
            SELECT semantic_query, keyword_query, semantic_threshold
            FROM reviews.corpus_definitions
            WHERE corpus_id = %s
        """, (corpus_id,))
        sq_row = cur.fetchone()
    db_semantic = sq_row[0] or question if sq_row else question
    db_keyword = sq_row[1] or '' if sq_row else ''
    db_threshold = sq_row[2] if sq_row and sq_row[2] is not None else 0.3

    # Search parameters — always visible
    semantic_query = st.text_area(
        "Semantic query",
        value=db_semantic,
        height=120,
        key="b3_semantic_query",
    )
    keyword_query = st.text_area(
        "Keyword query (Boolean: AND, OR, NOT)",
        value=db_keyword,
        height=80,
        key="b3_keyword_query",
    )

    # MeSH term lookup
    with st.expander("MeSH Term Lookup"):
        mesh_search = st.text_input(
            "Search MeSH terms",
            key="b3_mesh_search",
            placeholder="e.g. mitochondria, oxidative stress...",
        )
        if mesh_search and len(mesh_search) >= 2:
            from corpus.mesh_analysis import search_mesh_terms
            mesh_results = search_mesh_terms(mesh_search, limit=15)
            if mesh_results:
                for m in mesh_results:
                    st.caption(
                        f"**{m['descriptor']}** — {m['paper_count']:,} papers "
                        f"({m['category']})"
                    )
            else:
                st.caption("No MeSH terms found.")

    similarity_threshold = st.slider(
        "Semantic similarity threshold",
        min_value=0.0, max_value=0.9, value=db_threshold, step=0.05,
        key="b3_similarity_threshold",
        help="Minimum similarity for the semantic search component. "
             "Keyword search results are always included.",
    )

    # Delta update — collapsible
    with st.expander("Update corpus with new literature"):
        _render_delta_update_inline(conn, corpus_id, question, cluster_ids)

    # Combined mode toggle + three search buttons
    btn_c1, btn_c2, btn_c3, btn_c4 = st.columns([1, 1, 1, 1])
    with btn_c1:
        run_semantic = st.button(
            "Semantic Search", key="b3_run_semantic", type="secondary")
    with btn_c2:
        run_keyword = st.button(
            "Keyword Search", key="b3_run_keyword", type="secondary")
    with btn_c3:
        combine_mode = st.radio(
            "Combined mode", ["Union", "Intersection"],
            key="b3_combine_mode", horizontal=True,
            label_visibility="collapsed",
            help="Union: papers from either search. "
                 "Intersection: only papers found by both searches.",
        )
    with btn_c4:
        run_combined = st.button(
            "Combined Search", key="b3_run_combined", type="primary")

    search_clicked = run_semantic or run_keyword or run_combined
    if search_clicked:
        sem_q = semantic_query.strip() if (run_semantic or run_combined) else None
        kw_q = keyword_query.strip() or None if (run_keyword or run_combined) else None

        if not sem_q and not kw_q:
            st.warning("Enter a semantic query or keyword query first.")
        else:
            # Save updated search params to DB
            with conn.cursor() as cur:
                cur.execute("""
                    UPDATE reviews.corpus_definitions
                    SET semantic_query = %s, keyword_query = %s,
                        semantic_threshold = %s
                    WHERE corpus_id = %s
                """, (semantic_query.strip(),
                      keyword_query.strip() or None,
                      similarity_threshold, corpus_id))
                conn.commit()

            search_label = (
                "semantic" if run_semantic
                else "keyword" if run_keyword
                else "combined"
            )
            with st.spinner(f"Running {search_label} retrieval..."):
                cm = CorpusManager(db_connect)
                tiers = run_tiered_retrieval(
                    conn=conn,
                    corpus_manager=cm,
                    question=sem_q,
                    cluster_ids=cluster_ids,
                    corpus_id=corpus_id,
                    keyword_query=kw_q,
                    min_similarity=similarity_threshold,
                    combine_mode=combine_mode.lower() if run_combined else 'union',
                )
            for tier_num, papers in tiers.items():
                enrich_papers_with_metadata(conn, papers)
                enrich_papers_with_collections(conn, papers)
            st.session_state['b3_tiers'] = tiers
            st.session_state['b3_current_tier'] = 1
            # Clear stale screening/selection state
            for k in list(st.session_state.keys()):
                if (k.startswith('b3_screened_tier_')
                        or k.startswith('b3_tier_')
                        or k == 'b3_delta_mode'):
                    del st.session_state[k]
            # Force step 1 so tiers are displayed
            with conn.cursor() as cur2:
                cur2.execute("""
                    UPDATE reviews.corpus_definitions
                    SET corpus_complete = FALSE, completed_at = NULL
                    WHERE corpus_id = %s
                """, (corpus_id,))
                conn.commit()
            st.rerun()

    # ==================================================================
    # SECTION 2: Search Results — immediately after search buttons
    # ==================================================================
    tiers = st.session_state.get('b3_tiers')
    if tiers:
        st.markdown("---")
        st.markdown("### Search Results")
        current_tier = st.session_state.get('b3_current_tier', 1)
        _render_tier_review(conn, corpus_id, tiers, current_tier, question, cluster_ids)

    # ==================================================================
    # SECTION 3: Current Corpus
    # ==================================================================
    st.markdown("---")
    _render_corpus_paper_list(conn, corpus_id)

    # ==================================================================
    # SECTION 4: Corpus Statistics + MeSH Coverage
    # ==================================================================
    _show_corpus_status(conn, corpus_id, cluster_ids)

    # MeSH coverage summary
    coverage = get_mesh_coverage(conn, corpus_id, cluster_ids)
    if coverage:
        st.markdown("**MeSH Coverage (top anchor terms)**")
        for c in coverage[:10]:
            icon = {'good': 'green', 'moderate': 'orange', 'thin': 'red'}[c['level']]
            st.markdown(
                f":{icon}_circle: **{c['term']}**: {c['count']} papers ({c['level']})"
            )

    # Check corpus state for action buttons
    with conn.cursor() as cur:
        cur.execute("""
            SELECT built_at, last_updated_at, corpus_complete
            FROM reviews.corpus_definitions
            WHERE corpus_id = %s
        """, (corpus_id,))
        ts = cur.fetchone()
    corpus_complete = ts and ts[2]

    # Corpus complete / proceed button
    st.markdown("---")
    c1, c2 = st.columns(2)
    with c1:
        if corpus_complete:
            if st.button("Proceed to Extract", key="b3_complete"):
                st.session_state['b3_step'] = 2
                st.rerun()
        else:
            if st.button("Corpus complete — proceed to Extract", key="b3_complete"):
                with conn.cursor() as cur:
                    cur.execute("""
                        UPDATE reviews.corpus_definitions
                        SET built_at = COALESCE(built_at, NOW()),
                            last_updated_at = NOW(),
                            corpus_complete = TRUE,
                            completed_at = NOW()
                        WHERE corpus_id = %s
                    """, (corpus_id,))
                    conn.commit()
                st.session_state['b3_step'] = 2
                st.rerun()
    with c2:
        if st.button("View corpus on map (optional)", key="b3_view_map"):
            st.session_state['b3_show_map'] = True

    # Optional map view
    if st.session_state.get('b3_show_map') and corpus_id:
        _render_map_view(conn, corpus_id)


def _show_corpus_status(conn, corpus_id, cluster_ids):
    """Show current corpus paper count, scope info, and timestamps."""
    with conn.cursor() as cur:
        cur.execute("""
            SELECT COUNT(*) FROM reviews.corpus_papers
            WHERE corpus_id = %s AND NOT COALESCE(manually_excluded, FALSE)
        """, (corpus_id,))
        n_papers = cur.fetchone()[0]

        # Count by discovery tier
        cur.execute("""
            SELECT discovery_tier, COUNT(*)
            FROM reviews.corpus_papers
            WHERE corpus_id = %s AND NOT COALESCE(manually_excluded, FALSE)
            GROUP BY discovery_tier
            ORDER BY discovery_tier
        """, (corpus_id,))
        tier_counts = {r[0]: r[1] for r in cur.fetchall()}

        # Get timestamps
        cur.execute("""
            SELECT built_at, last_updated_at
            FROM reviews.corpus_definitions
            WHERE corpus_id = %s
        """, (corpus_id,))
        ts_row = cur.fetchone()

    n_scope = get_scope_paper_count(conn, cluster_ids) if cluster_ids else 0

    col1, col2, col3 = st.columns(3)
    col1.metric("Papers in Corpus", n_papers)
    col2.metric("Papers in Scope", f"{n_scope:,}")
    col3.metric("Collections", len(cluster_ids))

    if tier_counts:
        tier_str = " | ".join(
            f"T{t}: {c}" for t, c in sorted(
                ((t, c) for t, c in tier_counts.items() if t is not None),
                key=lambda x: x[0]
            )
        )
        st.caption(f"By tier: {tier_str}")

    # Show lifecycle timestamps
    if ts_row:
        built_at, last_updated_at = ts_row
        if built_at:
            ts_parts = []
            ts_parts.append(f"Built: {built_at:%Y-%m-%d %H:%M}")
            if last_updated_at and last_updated_at != built_at:
                ts_parts.append(f"Last updated: {last_updated_at:%Y-%m-%d %H:%M}")
            st.caption(" | ".join(ts_parts))


def _render_corpus_paper_list(conn, corpus_id):
    """Show the current corpus papers using _cb_paper_list with remove support."""
    from ui.paper_display import _cb_paper_list

    st.markdown("### Current Corpus Papers")

    with conn.cursor() as cur:
        cur.execute("""
            SELECT p.pmid, p.title, p.year, p.journal,
                   cp.methodology, cp.discovery_tier
            FROM reviews.corpus_papers cp
            JOIN pubmed.papers p ON cp.pmid::text = p.pmid
            WHERE cp.corpus_id = %s
              AND NOT COALESCE(cp.manually_excluded, FALSE)
            ORDER BY p.year DESC, p.pmid DESC
        """, (corpus_id,))
        rows = cur.fetchall()

    if not rows:
        st.caption("Corpus is empty.")
        return

    # Convert DB rows to paper dicts expected by _cb_paper_list
    papers = []
    for row in rows:
        papers.append({
            'pmid': str(row[0]),
            'title': row[1] or 'No title',
            'year': row[2] or '',
            'journal': row[3] or '',
            'methodology': row[4] or 'primary',
            'discovery_tier': row[5],
        })

    n_review = sum(1 for p in papers if p['methodology'] == 'review')
    n_primary = len(papers) - n_review

    with st.expander(
        f"Current Corpus — {len(papers)} papers "
        f"({n_primary} primary, {n_review} review)",
        expanded=False,
    ):
        _cb_paper_list(
            papers=papers,
            key_prefix=f"b3_corpus_{corpus_id}",
            corpus_id=corpus_id,
            show_add=False,
            show_remove=True,
            max_rows=50,
        )


def _render_tier_review(conn, corpus_id, tiers, current_tier, question, cluster_ids):
    """Render tier-by-tier paper review using legacy _cb_paper_list."""
    from ui.paper_display import _cb_paper_list

    tier_tabs = st.tabs([
        f"Tier {t} ({len(papers)} papers)"
        for t, papers in sorted(tiers.items())
    ])

    for (tier_num, papers), tab in zip(sorted(tiers.items()), tier_tabs):
        with tab:
            if not papers:
                st.caption("No papers in this tier")
                continue

            # Screen with LLM if not done
            screen_key = f'b3_screened_tier_{tier_num}'
            if not st.session_state.get(screen_key):
                if st.button(
                    f"Screen Tier {tier_num} with LLM ({len(papers)} papers)",
                    key=f"b3_screen_{tier_num}",
                ):
                    with st.spinner(f"LLM screening tier {tier_num}..."):
                        screen_tier_llm(conn, papers, question, provider='deepseek')
                        st.session_state[screen_key] = True
                        st.rerun()

            # Build screening_results dict for _cb_paper_list
            screening_results = None
            if st.session_state.get(screen_key):
                screening_results = {}
                for p in papers:
                    pmid_int = int(p['pmid']) if str(p.get('pmid', '')).isdigit() else 0
                    verdict = p.get('llm_relevance', 'unscreened')
                    if verdict == 'not_relevant':
                        verdict = 'off_topic'
                    screening_results[pmid_int] = {
                        'verdict': verdict,
                        'reason': p.get('llm_reason', ''),
                    }

            # Count by verdict for expander label
            relevant = [p for p in papers if p.get('llm_relevance') == 'relevant']
            marginal = [p for p in papers if p.get('llm_relevance') == 'marginal']
            unscreened = [p for p in papers if 'llm_relevance' not in p]
            expander_label = (
                f"Tier {tier_num} — {len(papers)} papers"
            )
            if st.session_state.get(screen_key):
                expander_label += (
                    f" ({len(relevant)} relevant, {len(marginal)} marginal, "
                    f"{len(unscreened)} unscreened)"
                )

            with st.expander(expander_label, expanded=False):
                # Render paper list using legacy component
                key_prefix = f"b3_tier_{tier_num}"
                _cb_paper_list(
                    papers=papers,
                    key_prefix=key_prefix,
                    corpus_id=None,   # Don't use built-in add (need tier tracking)
                    show_add=False,
                    show_remove=False,
                    max_rows=50,
                    screening_results=screening_results,
                )

            # Add selected papers to corpus (with discovery_tier tracking)
            key_prefix = f"b3_tier_{tier_num}"
            sel_key = f'{key_prefix}_selected'
            selected_pmids = st.session_state.get(sel_key, set())
            if selected_pmids:
                if st.button(
                    f"Add {len(selected_pmids)} selected papers to corpus",
                    key=f"b3_add_{tier_num}",
                    type="primary",
                ):
                    selected_papers = [
                        p for p in papers
                        if str(p['pmid']) in selected_pmids
                    ]
                    added = add_papers_to_corpus(
                        conn, corpus_id, selected_papers, tier=tier_num
                    )
                    st.success(f"Added {added} papers from Tier {tier_num}")

                    # Remove added papers from tiers display
                    tiers[tier_num] = [
                        p for p in papers
                        if str(p['pmid']) not in selected_pmids
                    ]
                    st.session_state[sel_key] = set()
                    st.rerun()



def _render_map_view(conn, corpus_id):
    """UMAP map visualization with adjacent papers and lasso selection."""
    st.markdown("---")
    st.markdown("### Corpus Map")

    cm = CorpusManager(db_connect)
    corpus_pmids = cm.get_corpus_papers(corpus_id)
    if len(corpus_pmids) < 5:
        st.info("Corpus map requires at least 5 papers.")
        return

    from corpus.corpus_clustering import cluster_corpus_papers

    if st.button("Generate Map", key="b3_gen_map"):
        with st.spinner("Computing UMAP clusters..."):
            import traceback as tb
            try:
                result = cluster_corpus_papers(corpus_pmids, include_adjacent=True)
            except Exception as e:
                st.error(f"Clustering error: {e}")
                st.code(tb.format_exc())
                result = None
            st.session_state['b3_corpus_clusters'] = result

    clusters = st.session_state.get('b3_corpus_clusters')
    if not clusters:
        st.caption("Click 'Generate Map' to visualize the corpus in semantic space.")
        return

    # Diagnostic: show what the clustering returned
    n_coords = len(clusters.get('coordinates', {}))
    n_adj = len(clusters.get('adjacent_coordinates', {}))
    n_noise = len(clusters.get('noise_pmids', []))
    n_clusters = len(clusters.get('clusters', []))
    st.caption(
        f"Mapped {n_coords}/{len(corpus_pmids)} corpus papers "
        f"({len(corpus_pmids) - n_coords} missing embeddings) · "
        f"{n_adj} adjacent · {n_clusters} clusters · {n_noise} noise"
    )

    import plotly.graph_objects as go

    # Fetch titles for all papers
    all_pmids = list(clusters.get('coordinates', {}).keys())
    adj_pmids = list(clusters.get('adjacent_coordinates', {}).keys())
    all_for_titles = [str(p) for p in all_pmids + adj_pmids]
    paper_titles = {}
    if all_for_titles:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT pmid, title, year FROM pubmed.papers
                WHERE pmid = ANY(%s::text[])
            """, (all_for_titles,))
            for row in cur.fetchall():
                paper_titles[str(row[0])] = {
                    'title': (row[1][:80] + '...') if row[1] and len(row[1] or '') > 80 else (row[1] or ''),
                    'year': row[2],
                }

    # Build cluster label map
    pmid_to_cluster = {}
    for c in clusters.get('clusters', []):
        for pmid in c['pmids']:
            pmid_to_cluster[pmid] = c['label']
    for pmid in clusters.get('noise_pmids', []):
        pmid_to_cluster[pmid] = 'Unclustered'

    # Build plot data
    plot_data = []
    for pmid, (x, y) in clusters.get('coordinates', {}).items():
        ps = str(pmid)
        plot_data.append({
            'pmid': ps, 'x': x, 'y': y,
            'cluster': pmid_to_cluster.get(pmid, 'Unknown'),
            'title': paper_titles.get(ps, {}).get('title', f'PMID {pmid}'),
            'source': 'corpus',
        })
    for pmid, (x, y) in clusters.get('adjacent_coordinates', {}).items():
        ps = str(pmid)
        plot_data.append({
            'pmid': ps, 'x': x, 'y': y,
            'cluster': 'Adjacent',
            'title': paper_titles.get(ps, {}).get('title', f'PMID {pmid}'),
            'source': 'adjacent',
        })

    df = pd.DataFrame(plot_data)
    fig = go.Figure()
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
              '#8c564b', '#e377c2', '#bcbd22', '#17becf', '#aec7e8']

    # Adjacent papers (visible but distinct from corpus)
    df_adj = df[df['source'] == 'adjacent']
    if not df_adj.empty:
        fig.add_trace(go.Scatter(
            x=df_adj['x'], y=df_adj['y'], mode='markers',
            marker=dict(size=7, color='#a0a0a0', opacity=0.6,
                        line=dict(width=0.5, color='#666')),
            name=f'Adjacent ({len(df_adj)})',
            hovertemplate='<b>%{customdata[0]}</b><br>%{customdata[1]}<extra>Adjacent — select to add</extra>',
            customdata=df_adj[['pmid', 'title']].values,
        ))

    # Corpus papers by cluster
    df_corpus = df[df['source'] == 'corpus']
    for i, label in enumerate(df_corpus['cluster'].unique()):
        cdf = df_corpus[df_corpus['cluster'] == label]
        name = f'{label[:25]}... ({len(cdf)})' if len(label) > 25 else f'{label} ({len(cdf)})'
        fig.add_trace(go.Scatter(
            x=cdf['x'], y=cdf['y'], mode='markers',
            marker=dict(size=10, color=colors[i % len(colors)], opacity=0.85),
            name=name,
            hovertemplate='<b>%{customdata[0]}</b><br>%{customdata[1]}<extra></extra>',
            customdata=cdf[['pmid', 'title']].values,
        ))

    fig.update_layout(
        title=f'Corpus: {len(df_corpus)} papers',
        xaxis_title='UMAP 1', yaxis_title='UMAP 2',
        height=600, hovermode='closest', dragmode='lasso',
        legend=dict(orientation='h', yanchor='top', y=-0.08, xanchor='center', x=0.5, font=dict(size=8)),
        margin=dict(b=100),
    )

    st.caption("Use lasso/box to select adjacent papers to add to corpus.")
    selection = st.plotly_chart(
        fig, use_container_width=True, on_select="rerun",
        selection_mode=["points", "box", "lasso"],
        key="b3_map_chart", config={'scrollZoom': True},
    )

    # Process lasso selection
    selected_pmids = []
    if selection and selection.selection and selection.selection.points:
        for point in selection.selection.points:
            if 'customdata' in point and point['customdata']:
                selected_pmids.append(point['customdata'][0])

    if selected_pmids:
        corpus_set = set(str(p) for p in corpus_pmids)
        new_pmids = [p for p in selected_pmids if str(p) not in corpus_set]
        st.markdown(
            f"**Lasso captured {len(selected_pmids)} papers** "
            f"({len(selected_pmids) - len(new_pmids)} already in corpus)"
        )
        if new_pmids:
            # Fetch paper details for checkbox display
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT pmid, title, year, journal
                    FROM pubmed.papers WHERE pmid = ANY(%s::text[])
                    ORDER BY year DESC
                """, ([str(p) for p in new_pmids],))
                sel_rows = cur.fetchall()

            # Selection state for map papers
            map_sel_key = 'b3_map_selected'
            if map_sel_key not in st.session_state:
                st.session_state[map_sel_key] = set()

            # Select all / Clear buttons
            c1, c2 = st.columns(2)
            with c1:
                if st.button(f"Select all ({len(sel_rows)})", key="b3_map_sel_all"):
                    st.session_state[map_sel_key] = {str(r[0]) for r in sel_rows}
                    st.rerun()
            with c2:
                if st.session_state[map_sel_key]:
                    if st.button("Clear selection", key="b3_map_sel_clear"):
                        st.session_state[map_sel_key] = set()
                        st.rerun()

            # Individual paper checkboxes with clickable titles
            for row in sel_rows:
                pmid_str = str(row[0])
                title = (row[1][:80] + '...') if row[1] and len(row[1]) > 80 else (row[1] or 'No title')
                is_selected = pmid_str in st.session_state.get(map_sel_key, set())

                cb_col, title_col = st.columns([0.4, 5])
                with cb_col:
                    if st.checkbox(
                        "", value=is_selected,
                        key=f"b3_map_p_{pmid_str}",
                        label_visibility="collapsed",
                    ):
                        st.session_state.setdefault(map_sel_key, set()).add(pmid_str)
                    else:
                        st.session_state.get(map_sel_key, set()).discard(pmid_str)
                with title_col:
                    if st.button(
                        f"PMID:{row[0]} ({row[2] or '?'}) {title}",
                        key=f"b3_map_detail_{pmid_str}",
                        use_container_width=True,
                    ):
                        from ui.paper_display import _show_paper_dialog
                        _show_paper_dialog(pmid_str)

                journal = row[3] or ''
                if journal:
                    st.caption(f"  {journal}")

            # Add selected button
            to_add = st.session_state.get(map_sel_key, set())
            if to_add:
                if st.button(
                    f"Add {len(to_add)} selected papers to corpus",
                    key="b3_map_add", type="primary",
                ):
                    cm.add_papers(corpus_id, [int(p) for p in to_add], reason='map_adjacent')
                    _activate_corpus(corpus_id)
                    st.success(f"Added {len(to_add)} papers.")
                    st.session_state.pop('b3_corpus_clusters', None)
                    st.session_state.pop(map_sel_key, None)
                    st.rerun()
        else:
            st.info("All selected papers are already in the corpus.")
    else:
        st.caption("Draw a lasso or box on the map to select adjacent papers (gray dots) to add.")


# ---------------------------------------------------------------------------
# Delta Update Workflow
# ---------------------------------------------------------------------------

def _render_delta_update_inline(conn, corpus_id, question, cluster_ids):
    """Compact delta update section for inside the Search Parameters expander."""
    st.markdown("**Update Corpus with New Literature**")

    with conn.cursor() as cur:
        cur.execute("""
            SELECT COALESCE(last_updated_at, built_at)
            FROM reviews.corpus_definitions WHERE corpus_id = %s
        """, (corpus_id,))
        cutoff_row = cur.fetchone()
        cutoff = cutoff_row[0] if cutoff_row else None

        # Always get the database harvest date
        cur.execute("SELECT MAX(created_at) FROM pubmed.papers")
        max_date = cur.fetchone()[0]

        if cutoff:
            cur.execute(
                "SELECT COUNT(*) FROM pubmed.papers WHERE created_at > %s",
                (cutoff,),
            )
            n_new = cur.fetchone()[0]
        else:
            n_new = 0

    harvest_date = f"{max_date:%Y-%m-%d}" if max_date else "unknown"
    st.caption(f"Database harvested through: {harvest_date}")

    if n_new == 0:
        st.success("Corpus is up to date.")
    else:
        st.info(f"**{n_new:,} new papers** since last update ({cutoff:%Y-%m-%d}).")
        if st.button(
            f"Run Delta Retrieval ({n_new:,} papers)",
            key="b3_run_delta_inline",
        ):
            with st.spinner("Running delta retrieval..."):
                cm = CorpusManager(db_connect)
                tiers = run_delta_retrieval(
                    conn=conn,
                    corpus_manager=cm,
                    corpus_id=corpus_id,
                    question=question,
                    cluster_ids=cluster_ids,
                )
                for tier_num, papers in tiers.items():
                    enrich_papers_with_metadata(conn, papers)
                    enrich_papers_with_collections(conn, papers)
                total_found = sum(len(p) for p in tiers.values())
                if total_found == 0:
                    st.info("No new relevant papers found.")
                else:
                    st.session_state['b3_tiers'] = tiers
                    st.session_state['b3_current_tier'] = 1
                    # Clear stale screening/selection state
                    for k in list(st.session_state.keys()):
                        if (k.startswith('b3_screened_tier_')
                                or k.startswith('b3_tier_')):
                            del st.session_state[k]
                    # Reopen corpus for editing
                    with conn.cursor() as cur2:
                        cur2.execute("""
                            UPDATE reviews.corpus_definitions
                            SET corpus_complete = FALSE, completed_at = NULL
                            WHERE corpus_id = %s
                        """, (corpus_id,))
                        conn.commit()
                st.rerun()


def _render_delta_update(conn, corpus_id, question, cluster_ids):
    """Render the delta update workflow for existing corpora."""
    st.markdown("### Update Corpus with New Literature")

    # Check how many new papers exist since last update
    with conn.cursor() as cur:
        cur.execute("""
            SELECT COALESCE(last_updated_at, built_at)
            FROM reviews.corpus_definitions
            WHERE corpus_id = %s
        """, (corpus_id,))
        cutoff_row = cur.fetchone()
        cutoff = cutoff_row[0] if cutoff_row else None

        if cutoff:
            cur.execute("""
                SELECT COUNT(*) FROM pubmed.papers
                WHERE created_at > %s
            """, (cutoff,))
            n_new = cur.fetchone()[0]

            # Database harvest date
            cur.execute("SELECT MAX(created_at) FROM pubmed.papers")
            max_date = cur.fetchone()[0]
        else:
            n_new = 0
            max_date = None

    harvest_date = f"{max_date:%Y-%m-%d}" if max_date else "unknown"
    st.caption(f"Database harvested through: {harvest_date}")

    if n_new == 0:
        st.success("Corpus is up to date — no new papers in the database since last update.")
        return

    st.info(
        f"**{n_new:,} new papers** entered the database since the last update "
        f"({cutoff:%Y-%m-%d %H:%M} cutoff). Run delta retrieval to find relevant ones."
    )

    if st.button(
        f"Run Delta Retrieval ({n_new:,} candidate papers)",
        key="b3_run_delta",
        type="primary",
    ):
        with st.spinner("Running delta retrieval on new papers..."):
            cm = CorpusManager(db_connect)
            tiers = run_delta_retrieval(
                conn=conn,
                corpus_manager=cm,
                corpus_id=corpus_id,
                question=question,
                cluster_ids=cluster_ids,
            )

            # Enrich with metadata
            for tier_num, papers in tiers.items():
                enrich_papers_with_metadata(conn, papers)
                enrich_papers_with_collections(conn, papers)

            total_found = sum(len(p) for p in tiers.values())
            if total_found == 0:
                st.info("No new relevant papers found in delta retrieval.")
            else:
                st.success(f"Found {total_found} new candidate papers across 4 tiers.")

            st.session_state['b3_tiers'] = tiers
            st.session_state['b3_current_tier'] = 1
            st.session_state['b3_delta_mode'] = True
            # Clear stale screening/selection state
            for k in list(st.session_state.keys()):
                if (k.startswith('b3_screened_tier_')
                        or k.startswith('b3_tier_')):
                    del st.session_state[k]
            st.rerun()

    # After delta papers are added, offer re-synthesis
    if st.session_state.get('b3_delta_mode') and not st.session_state.get('b3_tiers'):
        _render_delta_resynthesize(conn, corpus_id, question)


def _render_delta_resynthesize(conn, corpus_id, question):
    """Offer to re-synthesize affected batches after delta update."""
    st.markdown("---")
    st.markdown("### Re-Synthesis after Update")

    # Check for newly added papers (since last update)
    with conn.cursor() as cur:
        cur.execute("""
            SELECT COALESCE(last_updated_at, built_at)
            FROM reviews.corpus_definitions
            WHERE corpus_id = %s
        """, (corpus_id,))
        cutoff_row = cur.fetchone()
        cutoff = cutoff_row[0] if cutoff_row else None

        # Count papers added after cutoff
        if cutoff:
            cur.execute("""
                SELECT pmid::text FROM reviews.corpus_papers
                WHERE corpus_id = %s
                  AND NOT COALESCE(manually_excluded, FALSE)
                  AND created_at > %s
            """, (corpus_id, cutoff))
            new_pmids = {r[0] for r in cur.fetchall()}
        else:
            new_pmids = set()

    if not new_pmids:
        st.caption("No new papers to re-synthesize.")
        return

    st.info(f"**{len(new_pmids)} new papers** were added. Affected batches need re-synthesis.")

    try:
        from reviews.batch_synthesis import get_affected_batches, resynthesize_affected
    except ImportError:
        st.warning("batch_synthesis module not yet available")
        return

    affected = get_affected_batches(conn, corpus_id, new_pmids)
    if affected:
        st.markdown(f"**{len(affected)} batch(es) affected:**")
        for batch_id in affected:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT batch_label FROM reviews.batch_syntheses
                    WHERE batch_id = %s
                """, (batch_id,))
                row = cur.fetchone()
                label = row[0] if row else f"Batch {batch_id}"
            st.text(f"  - {label}")

    resynth_col1, resynth_col2 = st.columns(2)
    with resynth_col1:
        if st.button(
            "Re-synthesize affected batches only",
            key="b3_resynth_affected",
            type="primary",
        ):
            with st.spinner("Re-synthesizing affected batches..."):
                resynthesize_affected(
                    conn, corpus_id,
                    affected_batch_ids=affected,
                    question=question,
                )
                # Update the last_updated_at timestamp
                with conn.cursor() as cur:
                    cur.execute("""
                        UPDATE reviews.corpus_definitions
                        SET last_updated_at = NOW()
                        WHERE corpus_id = %s
                    """, (corpus_id,))
                    conn.commit()
            st.success("Re-synthesis complete!")
            st.session_state.pop('b3_delta_mode', None)
            st.rerun()
    with resynth_col2:
        if st.button("Full re-synthesis (all batches)", key="b3_resynth_full"):
            with st.spinner("Running full re-synthesis..."):
                # Get all batch IDs
                with conn.cursor() as cur:
                    cur.execute("""
                        SELECT batch_id FROM reviews.batch_syntheses
                        WHERE corpus_id = %s
                    """, (corpus_id,))
                    all_batch_ids = [r[0] for r in cur.fetchall()]
                resynthesize_affected(
                    conn, corpus_id,
                    affected_batch_ids=all_batch_ids,
                    question=question,
                )
                # Update timestamp
                with conn.cursor() as cur:
                    cur.execute("""
                        UPDATE reviews.corpus_definitions
                        SET last_updated_at = NOW()
                        WHERE corpus_id = %s
                    """, (corpus_id,))
                    conn.commit()
            st.success("Full re-synthesis complete!")
            st.session_state.pop('b3_delta_mode', None)
            st.rerun()


# ---------------------------------------------------------------------------
# Step 2: Extract — moved to ui/step2_extract.py
# ---------------------------------------------------------------------------




# Step 4: Report — moved to ui/step4_report.py
