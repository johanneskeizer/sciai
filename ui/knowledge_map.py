"""
ui/knowledge_map.py - Knowledge Map panel for Streamlit.

Displays 15 Areas → 85 Collections as a browsable tree.
Provides scope selection (checkboxes) for the Research panel.
"""

import streamlit as st
from corpus.knowledge_map import (
    get_all_areas,
    get_collections_for_area,
    get_collection_detail,
    get_scope_paper_count,
)


# Quadrant badge colors
QUADRANT_COLORS = {
    'BASIC': '#4A90D9',
    'MOTOR': '#E67E22',
    'NICHE': '#27AE60',
    'EMERGING': '#9B59B6',
}


def render_knowledge_map_panel(conn):
    """Main entry point for the Knowledge Map panel."""
    st.header("Knowledge Map")
    st.caption("Browse the PD research landscape: 15 Areas, 85 Collections, ~180K papers")

    # Initialize session state for scope selection
    if 'selected_cluster_ids' not in st.session_state:
        st.session_state['selected_cluster_ids'] = set()

    # Scope summary bar
    selected = st.session_state['selected_cluster_ids']
    if selected:
        n_papers = get_scope_paper_count(conn, list(selected))
        st.info(
            f"**Scope selected**: {len(selected)} collection(s), "
            f"~{n_papers:,} papers in scope."
        )
        c1, c2 = st.columns(2)
        with c1:
            if st.button("→ Use this scope in Research panel", key="km_go_research"):
                st.session_state['_nav_request'] = 'Research'
                st.rerun()
        with c2:
            if st.button("Clear scope selection", key="km_clear_scope"):
                st.session_state['selected_cluster_ids'] = set()
                st.rerun()

    # Load all areas
    areas = get_all_areas(conn)

    # Two-column layout: area tree + detail view
    col_tree, col_detail = st.columns([1, 1])

    with col_tree:
        _render_area_tree(conn, areas)

    with col_detail:
        _render_detail_view(conn)


def _render_area_tree(conn, areas):
    """Render the area/collection tree with scope checkboxes."""
    for area in areas:
        area_id = area['area_id']
        color = area['color'] or '#666'
        label = f"**Area {area['display_order']}: {area['name']}**"
        desc = area['description'] or ''

        with st.expander(f"{area['name']}  ({desc})", expanded=False):
            # Area-level select all
            area_clusters = set(area['cluster_ids'])
            all_selected = area_clusters.issubset(
                st.session_state['selected_cluster_ids']
            )

            if st.checkbox(
                "Select all collections",
                value=all_selected,
                key=f"km_area_all_{area_id}",
            ):
                st.session_state['selected_cluster_ids'] |= area_clusters
            else:
                if all_selected:
                    st.session_state['selected_cluster_ids'] -= area_clusters

            # Load collections for this area
            collections = get_collections_for_area(conn, area['cluster_ids'])

            for coll in collections:
                cid = coll['cluster_id']
                papers = coll['estimated_papers']
                quadrant = coll['quadrant'] or 'BASIC'
                q_color = QUADRANT_COLORS.get(quadrant, '#666')

                # Collection row
                c1, c2, c3, c4 = st.columns([0.3, 3, 1, 1])

                with c1:
                    is_selected = cid in st.session_state['selected_cluster_ids']
                    if st.checkbox(
                        "", value=is_selected,
                        key=f"km_coll_{cid}",
                        label_visibility="collapsed",
                    ):
                        st.session_state['selected_cluster_ids'].add(cid)
                    else:
                        st.session_state['selected_cluster_ids'].discard(cid)

                with c2:
                    if st.button(
                        f"C{cid} {coll['label'][:50]}",
                        key=f"km_detail_{cid}",
                        use_container_width=True,
                    ):
                        st.session_state['km_detail_cluster'] = cid

                with c3:
                    st.caption(f"{papers:,} papers")

                with c4:
                    st.markdown(
                        f"<span style='background:{q_color};color:white;"
                        f"padding:2px 6px;border-radius:3px;font-size:0.75em'>"
                        f"{quadrant}</span>",
                        unsafe_allow_html=True,
                    )


def _render_detail_view(conn):
    """Render the collection detail view (right column)."""
    cluster_id = st.session_state.get('km_detail_cluster')
    if not cluster_id:
        st.caption("Click a collection to see details")
        return

    detail = get_collection_detail(conn, cluster_id)
    if not detail:
        st.warning(f"Collection C{cluster_id} not found")
        return

    st.subheader(f"C{cluster_id}: {detail['label']}")

    # Key metrics
    m1, m2, m3 = st.columns(3)
    m1.metric("Papers", f"{detail['estimated_papers']:,}")
    m2.metric("Quadrant", detail['quadrant'])
    if detail['growth_rate']:
        m3.metric("Growth (2020-25 vs 2015-19)", f"{detail['growth_rate']}x")
    else:
        m3.metric("Growth", "N/A")

    st.caption(
        f"{detail['n_terms']} MeSH terms | "
        f"Density: {detail['density']:.3f} | "
        f"Centrality: {detail['centrality']:.3f}"
    )

    # Tabs for detail sections
    tab_terms, tab_papers, tab_adjacent, tab_hist = st.tabs([
        "MeSH Terms", "Top Papers", "Adjacent Collections", "Year Histogram"
    ])

    with tab_terms:
        if detail['mesh_terms']:
            for t in detail['mesh_terms'][:30]:
                st.text(f"  {t['paper_count']:>6,}  {t['term']}")
            if len(detail['mesh_terms']) > 30:
                st.caption(f"... and {len(detail['mesh_terms']) - 30} more terms")
        else:
            st.caption("No MeSH term stats available")

    with tab_papers:
        if detail['top_papers']:
            for p in detail['top_papers']:
                st.markdown(
                    f"**PMID:{p['pmid']}** ({p['year']}) "
                    f"{p['title'][:100]}{'...' if len(p['title'] or '') > 100 else ''}"
                )
                st.caption(
                    f"{p['journal'] or 'Unknown journal'} | "
                    f"MeSH overlap: {p['term_overlap']}"
                )
        else:
            st.caption("No papers found")

    with tab_adjacent:
        if detail['adjacent_collections']:
            for a in detail['adjacent_collections']:
                st.text(
                    f"  C{a['cluster_id']:02d}  {a['label'][:40]:40s}  "
                    f"{a['shared_papers']:>5,} shared ({a['overlap_pct']:.1f}%)"
                )
        else:
            st.caption("No adjacent collections (>5% overlap)")

    with tab_hist:
        if detail['year_histogram']:
            import pandas as pd
            df = pd.DataFrame(detail['year_histogram'])
            st.bar_chart(df.set_index('year_bin')['count'])
        else:
            st.caption("No year data available")

    # Existing corpora using this collection
    if detail['existing_corpora']:
        st.divider()
        st.caption("Corpora using this collection:")
        for c in detail['existing_corpora']:
            st.text(f"  [{c['corpus_id']}] {c['name']}")
