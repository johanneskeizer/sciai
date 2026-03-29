"""
ui/step3_synthesize.py — B3 Pipeline Step 3: Synthesis.

Proposes batches from extracted papers, lets the user edit/merge/split,
then runs per-batch synthesis with citation validation.
"""

import json
import streamlit as st

from rag.llm import LLMClient
from rag.pipeline import validate_citations
from ui.batch_proposer import propose_batches, save_batches_to_db, analyze_grouping_fields
from ui.components import render_llm_selector


# ======================================================================
# Prompt builders
# ======================================================================

def _build_review_synthesis_prompt(extractions, research_question, batch_label):
    """Build synthesis prompt for a batch of review papers."""
    paper_blocks = []
    for ext in extractions:
        data = ext['extraction'] if isinstance(ext['extraction'], dict) else {}
        paper_blocks.append(
            f"---\n"
            f"PMID: {ext['pmid']}\n"
            f"Title: {ext.get('title', 'N/A')}\n"
            f"Year: {ext.get('year', '?')}\n"
            f"Review Type: {data.get('review_type', 'N/A')}\n"
            f"Key Findings: {data.get('key_findings', 'N/A')}\n"
            f"Consensus Claims: {data.get('consensus_claims', 'N/A')}\n"
            f"Contested Areas: {data.get('contested_areas', 'N/A')}\n"
            f"Explicit Gaps: {data.get('explicit_gaps', 'N/A')}\n"
            f"---"
        )

    return (
        f"You are synthesizing {len(extractions)} review articles for a systematic review.\n\n"
        f"## Research Question\n{research_question}\n\n"
        f"## Batch\n{batch_label}\n\n"
        f"## Instructions\n"
        f"1. Identify the main consensus across these reviews.\n"
        f"2. Identify contradictions between reviews.\n"
        f"3. Identify gaps highlighted by the reviewers.\n"
        f"4. Produce a structured narrative synthesis (2-4 pages).\n"
        f"5. You MUST reference every PMID at least once using [PMID:XXXXXXXX] format.\n"
        f"6. Every factual claim requires a citation [PMID:XXXXXXXX].\n"
        f"7. Format your response as flowing prose with ### subheadings only "
        f"(three hash marks). Do NOT use # or ## headings. "
        f"Do NOT include a title. Do NOT include section numbers.\n"
        f"8. Begin with a brief orientation paragraph (2-3 sentences) that tells "
        f"the reader what this section covers: how many papers, what time period, "
        f"what the main themes are. Do not reference internal terms like 'batch' "
        f"or 'extraction' — describe the evidence, not the process.\n\n"
        f"## Extracted Review Data\n\n"
        + "\n\n".join(paper_blocks)
    )


def _build_primary_synthesis_prompt(extractions, research_question, batch_label):
    """Build synthesis prompt for a batch of primary research papers."""
    paper_blocks = []
    for ext in extractions:
        data = ext['extraction'] if isinstance(ext['extraction'], dict) else {}
        paper_blocks.append(
            f"---\n"
            f"PMID: {ext['pmid']}\n"
            f"Title: {ext.get('title', 'N/A')}\n"
            f"Year: {ext.get('year', '?')}\n"
            f"Study Design: {data.get('study_design', 'N/A')}\n"
            f"Main Findings: {data.get('main_findings', 'N/A')}\n"
            f"Methodology Types: {data.get('methodology_types', 'N/A')}\n"
            f"Relevance: {data.get('relevance', 'N/A')}\n"
            f"Limitations: {data.get('limitations', 'N/A')}\n"
            f"---"
        )

    return (
        f"You are synthesizing {len(extractions)} primary research papers for a systematic review.\n\n"
        f"## Research Question\n{research_question}\n\n"
        f"## Batch\n{batch_label}\n\n"
        f"## Instructions\n"
        f"1. Identify converging findings across the studies.\n"
        f"2. Identify contradictory results, noting study designs and sample sizes.\n"
        f"3. Assess the overall strength of evidence.\n"
        f"4. Produce a structured narrative synthesis (2-4 pages).\n"
        f"5. You MUST reference every PMID at least once using [PMID:XXXXXXXX] format.\n"
        f"6. Every factual claim requires a citation [PMID:XXXXXXXX].\n"
        f"7. Format your response as flowing prose with ### subheadings only "
        f"(three hash marks). Do NOT use # or ## headings. "
        f"Do NOT include a title. Do NOT include section numbers.\n"
        f"8. Begin with a brief orientation paragraph (2-3 sentences) that tells "
        f"the reader what this section covers: how many papers, what time period, "
        f"what the main themes are. Do not reference internal terms like 'batch' "
        f"or 'extraction' — describe the evidence, not the process.\n\n"
        f"## Extracted Research Data\n\n"
        + "\n\n".join(paper_blocks)
    )


def _build_citation_fill_prompt(synthesis_text, uncited_pmids_with_titles):
    """Build a prompt to fill in missing citations."""
    pmid_list = "\n".join(
        f"- PMID:{pmid} — {title}" for pmid, title in uncited_pmids_with_titles
    )
    return (
        f"The following synthesis text has uncited papers. "
        f"Integrate each of the following PMIDs into the existing text "
        f"where their findings are relevant. Add [PMID:XXXXXXXX] citations.\n\n"
        f"## Uncited PMIDs\n{pmid_list}\n\n"
        f"## Current Synthesis\n{synthesis_text}\n\n"
        f"Return the complete updated synthesis text with all citations integrated."
    )


# ======================================================================
# Main renderer
# ======================================================================

def render_step3_synthesize(conn, corpus_id: int, question: str) -> None:
    """Render the full Step 3 synthesis UI."""
    st.markdown("### Step 3: Synthesis")

    if not corpus_id:
        st.warning("No corpus created yet.")
        return

    # -----------------------------------------------------------------
    # 1. STATUS HEADER
    # -----------------------------------------------------------------
    with conn.cursor() as cur:
        cur.execute("""
            SELECT
                COUNT(*) FILTER (
                    WHERE NOT COALESCE(e.extraction_failed, FALSE)
                ) AS extracted,
                COUNT(*) FILTER (WHERE COALESCE(cp.methodology, 'primary') = 'review'
                    AND NOT COALESCE(e.extraction_failed, FALSE)) AS review_ext,
                COUNT(*) FILTER (WHERE COALESCE(cp.methodology, 'primary') = 'primary'
                    AND NOT COALESCE(e.extraction_failed, FALSE)) AS primary_ext
            FROM reviews.extractions e
            JOIN reviews.corpus_papers cp
                ON cp.pmid = e.pmid AND cp.corpus_id = e.corpus_id
            WHERE e.corpus_id = %s
              AND NOT COALESCE(cp.manually_excluded, FALSE)
        """, (corpus_id,))
        ext_row = cur.fetchone()
        extracted_count, review_ext, primary_ext = ext_row

    c1, c2, c3 = st.columns(3)
    c1.metric("Extracted Papers", extracted_count)
    c2.metric("Reviews", review_ext)
    c3.metric("Primary", primary_ext)

    # Check existing batch syntheses
    with conn.cursor() as cur:
        cur.execute("""
            SELECT synthesis_id, batch_label, batch_method,
                   array_length(pmids, 1) AS paper_count,
                   array_length(uncited_pmids, 1) AS uncited_count,
                   created_at
            FROM reviews.batch_syntheses
            WHERE corpus_id = %s
            ORDER BY created_at
        """, (corpus_id,))
        existing_syntheses = cur.fetchall()

    # Staleness check: compare paper counts AND timestamps
    is_stale = False
    stale_reason = ""
    if existing_syntheses:
        synthesized_count = sum(s[3] or 0 for s in existing_syntheses)
        oldest_synthesis = min(s[5] for s in existing_syntheses)

        if synthesized_count < extracted_count:
            is_stale = True
            new_papers = extracted_count - synthesized_count
            stale_reason = (
                f"{new_papers} new papers extracted "
                f"since last synthesis ({synthesized_count} synthesized, "
                f"{extracted_count} total)."
            )
        else:
            # Check if any extraction is newer than the oldest synthesis
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT MAX(extracted_at)
                    FROM reviews.extractions
                    WHERE corpus_id = %s
                      AND NOT COALESCE(extraction_failed, FALSE)
                """, (corpus_id,))
                latest_extraction = cur.fetchone()[0]
            # Normalize timezone awareness for comparison
            if latest_extraction and oldest_synthesis:
                le = latest_extraction.replace(tzinfo=None) if hasattr(latest_extraction, 'tzinfo') and latest_extraction.tzinfo else latest_extraction
                os_ = oldest_synthesis.replace(tzinfo=None) if hasattr(oldest_synthesis, 'tzinfo') and oldest_synthesis.tzinfo else oldest_synthesis
            else:
                le, os_ = None, None
            if le and os_ and le > os_:
                is_stale = True
                stale_reason = (
                    f"Extractions were updated ({latest_extraction:%Y-%m-%d %H:%M}) "
                    f"after synthesis was last run ({oldest_synthesis:%Y-%m-%d %H:%M})."
                )

        if is_stale:
            st.warning(
                f"Synthesis is outdated — {stale_reason} "
                f"Delete old batches and re-propose to include all papers."
            )
            if st.button(
                "Delete old syntheses and re-propose batches",
                key="b3_delete_stale", type="primary",
            ):
                with conn.cursor() as cur:
                    cur.execute(
                        "DELETE FROM reviews.batch_syntheses WHERE corpus_id = %s",
                        (corpus_id,))
                    cur.execute(
                        "DELETE FROM reviews.synthesis_batches WHERE corpus_id = %s",
                        (corpus_id,))
                    cur.execute(
                        "DELETE FROM reviews.meta_syntheses WHERE corpus_id = %s",
                        (corpus_id,))
                    conn.commit()
                st.session_state.pop('b3_proposed_batches', None)
                st.success("Old syntheses deleted. Propose new batches below.")
                st.rerun()

    if existing_syntheses and not is_stale:
        st.markdown("**Existing batch syntheses:**")
        for syn in existing_syntheses:
            uncited = syn[4] or 0
            syn_id, syn_label, syn_method = syn[0], syn[1], syn[2]
            col_info, col_btn = st.columns([4, 1])
            with col_info:
                st.caption(
                    f"  {syn_label} ({syn_method}) — {syn[3]} papers, "
                    f"{uncited} uncited — {syn[5]:%Y-%m-%d %H:%M}"
                )
            with col_btn:
                if st.button("Re-synthesize", key=f"b3_resynth_{syn_id}"):
                    st.session_state[f'b3_resynth_target_{syn_id}'] = True
                    st.rerun()

        # Handle re-synthesis for any targeted batch
        for syn in existing_syntheses:
            syn_id = syn[0]
            if st.session_state.pop(f'b3_resynth_target_{syn_id}', False):
                _resynthesize_batch(conn, corpus_id, question, syn_id)

    # -----------------------------------------------------------------
    # 6. COMPLETION CHECK
    # -----------------------------------------------------------------
    all_synthesized = not is_stale and len(existing_syntheses) > 0
    if all_synthesized:
        # Check if we have batch proposals in session that are NOT yet synthesized
        proposed = st.session_state.get('b3_proposed_batches')
        if proposed:
            existing_labels = {s[1] for s in existing_syntheses}
            unsynthesized = [b for b in proposed if b['label'] not in existing_labels]
            if unsynthesized:
                all_synthesized = False

    if all_synthesized and existing_syntheses:
        total_synth = sum(s[3] or 0 for s in existing_syntheses)
        st.success(f"Synthesis complete — {len(existing_syntheses)} batches, {total_synth} papers synthesized")
        if st.button("Proceed to Report", key="b3_to_report", type="primary"):
            st.session_state['b3_step'] = 4
            st.rerun()

    # -----------------------------------------------------------------
    # 2/3. FAST PATH vs FULL PATH
    # -----------------------------------------------------------------
    st.markdown("---")

    is_fast_path = extracted_count < 70

    if is_fast_path:
        _render_fast_path(conn, corpus_id, question, extracted_count,
                          review_ext, primary_ext, existing_syntheses)
    else:
        _render_full_path(conn, corpus_id, question, existing_syntheses)

    # -----------------------------------------------------------------
    # 7. BACK NAVIGATION
    # -----------------------------------------------------------------
    st.markdown("---")
    if st.button("Back to extraction", key="b3_back_to_extract"):
        st.session_state['b3_step'] = 2
        st.rerun()


# ======================================================================
# Fast path (< 70 extracted papers)
# ======================================================================

def _render_fast_path(conn, corpus_id, question, extracted_count,
                      review_ext, primary_ext, existing_syntheses):
    """Small corpus: automatic batches (reviews + primary if present), no editing."""

    # Build fast-path batches
    batches = []
    if review_ext > 0:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT e.pmid FROM reviews.extractions e
                JOIN reviews.corpus_papers cp
                    ON cp.pmid = e.pmid AND cp.corpus_id = e.corpus_id
                WHERE e.corpus_id = %s
                  AND NOT COALESCE(e.extraction_failed, FALSE)
                  AND NOT COALESCE(cp.manually_excluded, FALSE)
                  AND COALESCE(cp.methodology, 'primary') = 'review'
            """, (corpus_id,))
            review_pmids = [r[0] for r in cur.fetchall()]
        batches.append({
            'label': 'Reviews',
            'method': 'review',
            'pmids': review_pmids,
            'cluster_id': None,
        })
        st.caption(f"  Batch A: Reviews ({len(review_pmids)} papers)")

    if primary_ext > 0:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT e.pmid FROM reviews.extractions e
                JOIN reviews.corpus_papers cp
                    ON cp.pmid = e.pmid AND cp.corpus_id = e.corpus_id
                WHERE e.corpus_id = %s
                  AND NOT COALESCE(e.extraction_failed, FALSE)
                  AND NOT COALESCE(cp.manually_excluded, FALSE)
                  AND COALESCE(cp.methodology, 'primary') = 'primary'
            """, (corpus_id,))
            primary_pmids = [r[0] for r in cur.fetchall()]
        batches.append({
            'label': 'Primary Research',
            'method': 'primary',
            'pmids': primary_pmids,
            'cluster_id': None,
        })
        st.caption(f"  Batch B: Primary Research ({len(primary_pmids)} papers)")

    n = len(batches)
    st.info(
        f"Small corpus ({extracted_count} papers) — "
        f"{n} batch{'es' if n != 1 else ''} created automatically."
    )

    # Skip batches that already have syntheses
    existing_labels = {s[1] for s in existing_syntheses}
    batches = [b for b in batches if b['label'] not in existing_labels]

    if not batches:
        return  # all done

    # LLM selector + Run
    st.markdown("---")
    provider, model = render_llm_selector(
        key="b3_synthesize",
        default_provider="anthropic",
        default_model="claude-sonnet-4-5",
        label="Synthesis model",
    )

    n_remaining = len(batches)
    if st.button(
        f"Run Synthesis — {n_remaining} batch{'es' if n_remaining != 1 else ''}",
        key="b3_run_synth_fast", type="primary",
    ):
        _run_synthesis(conn, corpus_id, question, batches, provider, model)
        st.rerun()


# ======================================================================
# Full path (>= 70 extracted papers)
# ======================================================================

def _render_full_path(conn, corpus_id, question, existing_syntheses):
    """Full batching with proposal, editing, approval."""

    # A. BATCH PROPOSAL
    proposed = st.session_state.get('b3_proposed_batches')

    if not proposed and not existing_syntheses:
        if st.button("Propose Batches", key="b3_propose", type="primary"):
            with st.spinner("Analyzing corpus for batch assignment..."):
                proposed = propose_batches(conn, corpus_id)
                st.session_state['b3_proposed_batches'] = proposed
            st.rerun()
        return

    if not proposed:
        # Syntheses exist but no active proposal
        if st.button("Re-propose Batches", key="b3_repropose"):
            with st.spinner("Analyzing corpus for batch assignment..."):
                proposed = propose_batches(conn, corpus_id)
                st.session_state['b3_proposed_batches'] = proposed
            st.rerun()
        return

    # B. BATCH DISPLAY + C. BATCH ACTIONS
    st.markdown("**Proposed Batches**")

    existing_labels = {s[1] for s in existing_syntheses}
    batches_to_edit = list(proposed)

    for idx, batch in enumerate(batches_to_edit):
        already_done = batch['label'] in existing_labels
        icon = " done" if already_done else ""

        with st.expander(
            f"Batch {idx + 1}: {batch['label']}  "
            f"({len(batch['pmids'])} papers | {batch.get('year_range', '?')})"
            f"{icon}",
            expanded=not already_done,
        ):
            mesh_str = ', '.join(batch.get('top_mesh', []))
            if mesh_str:
                st.caption(f"MeSH: {mesh_str}")
            fc = batch.get('finding_counts', {})
            if fc:
                parts = [f"{v} {k}" for k, v in fc.items() if v > 0]
                if parts:
                    st.caption(f"Findings: {', '.join(parts)}")

            if already_done:
                st.caption("Already synthesized.")
                continue

            # Rename
            new_label = st.text_input(
                "Rename", value=batch['label'],
                key=f"b3_batch_rename_{idx}",
                label_visibility="collapsed",
            )
            if new_label != batch['label']:
                batches_to_edit[idx]['label'] = new_label
                st.session_state['b3_proposed_batches'] = batches_to_edit

            # Split by year
            if len(batch['pmids']) > 24:
                if st.button("Split by year", key=f"b3_split_{idx}"):
                    _split_batch_by_year(batches_to_edit, idx)
                    st.session_state['b3_proposed_batches'] = batches_to_edit
                    st.rerun()

            # Merge with another batch
            other_labels = [
                f"{j}: {b['label']}"
                for j, b in enumerate(batches_to_edit)
                if j != idx and b['label'] not in existing_labels
            ]
            if other_labels:
                merge_target = st.selectbox(
                    "Merge with", ["(none)"] + other_labels,
                    key=f"b3_merge_{idx}",
                )
                if merge_target != "(none)":
                    target_idx = int(merge_target.split(":")[0])
                    combined_size = len(batch['pmids']) + len(batches_to_edit[target_idx]['pmids'])
                    if combined_size > 60:
                        st.error(
                            f"Merge would create a batch of {combined_size} papers "
                            f"(max 60). Split first."
                        )
                    else:
                        if st.button("Confirm merge", key=f"b3_merge_confirm_{idx}"):
                            _merge_batches(batches_to_edit, idx, target_idx)
                            st.session_state['b3_proposed_batches'] = batches_to_edit
                            st.rerun()

    # D. APPROVE + RUN
    st.markdown("---")

    # Filter to un-synthesized batches
    pending_batches = [b for b in batches_to_edit if b['label'] not in existing_labels]
    total_pending_papers = sum(len(b['pmids']) for b in pending_batches)

    if not pending_batches:
        st.info("All proposed batches have been synthesized.")
        return

    provider, model = render_llm_selector(
        key="b3_synthesize",
        default_provider="anthropic",
        default_model="claude-sonnet-4-5",
        label="Synthesis model",
    )

    st.caption(
        f"{len(pending_batches)} batches, {total_pending_papers} papers pending synthesis"
    )
    if st.button(
        f"Approve Batches and Run Synthesis ({len(pending_batches)} batches)",
        key="b3_run_synth_full", type="primary",
    ):
        # Save confirmed batches to synthesis_batches + batch_papers
        save_batches_to_db(conn, corpus_id, pending_batches)
        _run_synthesis(conn, corpus_id, question, pending_batches, provider, model)
        st.session_state.pop('b3_proposed_batches', None)
        st.rerun()


# ======================================================================
# Batch editing helpers
# ======================================================================

def _split_batch_by_year(batches, idx):
    """Split a batch at the midpoint year into two."""
    batch = batches[idx]
    pmids = batch['pmids']
    # We don't have year data in the batch dict, so split at midpoint
    mid = len(pmids) // 2
    first_half = pmids[:mid]
    second_half = pmids[mid:]
    base_label = batch['label']
    batches[idx] = {**batch, 'pmids': first_half, 'label': f"{base_label} (A)"}
    batches.insert(idx + 1, {
        **batch, 'pmids': second_half, 'label': f"{base_label} (B)",
    })


def _merge_batches(batches, src_idx, dst_idx):
    """Merge src batch into dst batch, remove src."""
    src = batches[src_idx]
    dst = batches[dst_idx]
    dst['pmids'] = dst['pmids'] + src['pmids']
    dst['label'] = f"{dst['label']} + {src['label']}"
    if len(dst['label']) > 80:
        dst['label'] = f"{dst['label'].split(' + ')[0]} (merged)"
    batches.pop(src_idx)


# ======================================================================
# Text cleaning
# ======================================================================

def _clean_synthesis_text(text: str) -> str:
    """Remove # and ## headings from LLM output, keep ### subheadings."""
    lines = text.split('\n')
    cleaned = []
    for line in lines:
        stripped = line.lstrip()
        if stripped.startswith('## ') or (
            stripped.startswith('# ') and not stripped.startswith('### ')
        ):
            heading_text = stripped.lstrip('#').strip()
            cleaned.append(f'**{heading_text}**')
        else:
            cleaned.append(line)
    return '\n'.join(cleaned).strip()


# ======================================================================
# Synthesis execution
# ======================================================================

def _resynthesize_batch(conn, corpus_id, question, synthesis_id):
    """Re-synthesize a single existing batch, overwriting its row."""
    # Fetch existing batch info
    with conn.cursor() as cur:
        cur.execute("""
            SELECT synthesis_id, batch_label, batch_method, pmids
            FROM reviews.batch_syntheses
            WHERE synthesis_id = %s AND corpus_id = %s
        """, (synthesis_id, corpus_id))
        row = cur.fetchone()

    if not row:
        st.error(f"Batch synthesis {synthesis_id} not found.")
        return

    batch_label, batch_method, pmids = row[1], row[2], row[3]

    st.markdown("---")
    st.markdown(f"**Re-synthesize: {batch_label}** ({len(pmids)} papers)")

    provider, model = render_llm_selector(
        key=f"b3_resynth_model_{synthesis_id}",
        default_provider="anthropic",
        default_model="claude-sonnet-4-5",
        label="Model",
    )

    if st.button("Confirm Re-synthesize", key=f"b3_resynth_confirm_{synthesis_id}",
                  type="primary"):
        # Fetch extractions
        with conn.cursor() as cur:
            cur.execute("""
                SELECT e.pmid, e.extraction, p.title, p.year
                FROM reviews.extractions e
                JOIN pubmed.papers p ON p.pmid = e.pmid::text
                WHERE e.corpus_id = %s AND e.pmid = ANY(%s::bigint[])
            """, (corpus_id, pmids))
            ext_rows = cur.fetchall()

        extractions = [{
            'pmid': int(r[0]), 'extraction': r[1] if isinstance(r[1], dict) else {},
            'title': r[2], 'year': r[3],
        } for r in ext_rows]

        # Build prompt
        if batch_method == 'review':
            prompt = _build_review_synthesis_prompt(extractions, question, batch_label)
        else:
            prompt = _build_primary_synthesis_prompt(extractions, question, batch_label)

        # Call LLM
        with st.spinner(f"Re-synthesizing {batch_label}..."):
            client = LLMClient(provider=provider, model=model)
            synthesis_text = client.chat(prompt, max_tokens=8000)

        if not synthesis_text:
            st.error("LLM returned empty response.")
            return

        # Validate citations
        batch_pmid_set = {str(p) for p in pmids}
        validation = validate_citations(synthesis_text, batch_pmid_set)
        uncited = validation.get('uncited_pmids', set())

        # Citation fill if > 20% uncited
        if len(pmids) > 0 and len(uncited) / len(pmids) > 0.20:
            uncited_with_titles = [
                (ext['pmid'], ext.get('title', 'N/A'))
                for ext in extractions if str(ext['pmid']) in uncited
            ]
            if uncited_with_titles:
                fill_prompt = _build_citation_fill_prompt(synthesis_text, uncited_with_titles)
                try:
                    synthesis_text = client.chat(fill_prompt, max_tokens=2000)
                except Exception:
                    pass
                validation = validate_citations(synthesis_text, batch_pmid_set)
                uncited = validation.get('uncited_pmids', set())

        # Clean headers from LLM output
        synthesis_text = _clean_synthesis_text(synthesis_text)

        # UPDATE existing row
        uncited_ints = [int(p) for p in uncited] if uncited else None
        tmpl_name = 'batch_synthesis_review' if batch_method == 'review' else 'batch_synthesis_primary'
        with conn.cursor() as cur:
            cur.execute(
                "SELECT template_id FROM reviews.prompt_templates WHERE name = %s ORDER BY created_at DESC LIMIT 1",
                (tmpl_name,))
            tmpl_row = cur.fetchone()
            tmpl_id = tmpl_row[0] if tmpl_row else None
            cur.execute("""
                UPDATE reviews.batch_syntheses
                SET synthesis_text = %s, uncited_pmids = %s,
                    llm_provider = %s, llm_model = %s,
                    prompt_used = %s, template_id = %s,
                    created_at = NOW()
                WHERE synthesis_id = %s
            """, (synthesis_text, uncited_ints, provider, model,
                  prompt, tmpl_id, synthesis_id))
            conn.commit()

        st.success(f"Re-synthesized {batch_label} ({len(uncited) if uncited else 0} uncited)")
        st.rerun()


def _run_synthesis(conn, corpus_id, question, batches, provider, model):
    """Run synthesis for a list of batches."""
    total_batches = len(batches)
    progress = st.progress(0.0)

    for i, batch in enumerate(batches):
        batch_label = batch['label']
        status = st.empty()
        status.text(f"Synthesizing batch {i + 1} of {total_batches}: {batch_label}")

        # a. Fetch full extractions
        with conn.cursor() as cur:
            cur.execute("""
                SELECT e.pmid, e.extraction, p.title, p.year
                FROM reviews.extractions e
                JOIN pubmed.papers p ON p.pmid = e.pmid::text
                WHERE e.corpus_id = %s AND e.pmid = ANY(%s::bigint[])
            """, (corpus_id, batch['pmids']))
            ext_rows = cur.fetchall()

        extractions = []
        for row in ext_rows:
            extractions.append({
                'pmid': int(row[0]),
                'extraction': row[1] if isinstance(row[1], dict) else {},
                'title': row[2],
                'year': row[3],
            })

        # b. Build prompt
        if batch['method'] == 'review':
            prompt = _build_review_synthesis_prompt(
                extractions, question, batch_label)
        else:
            prompt = _build_primary_synthesis_prompt(
                extractions, question, batch_label)

        # c. Call LLM (with retry)
        client = LLMClient(provider=provider, model=model)
        synthesis_text = None
        for attempt in range(3):
            try:
                synthesis_text = client.chat(prompt, max_tokens=8000)
                break
            except Exception as e:
                if attempt < 2:
                    import time
                    status.text(f"LLM error on attempt {attempt + 1}, retrying in 5s: {e}")
                    time.sleep(5)
                else:
                    st.error(f"LLM failed after 3 attempts for {batch_label}: {e}")
                    continue
        if not synthesis_text:
            continue

        # d. Validate citations
        batch_pmid_set = {str(p) for p in batch['pmids']}
        validation = validate_citations(synthesis_text, batch_pmid_set)
        uncited = validation.get('uncited_pmids', set())

        # e. Citation fill pass if > 20% uncited
        if len(batch['pmids']) > 0 and len(uncited) / len(batch['pmids']) > 0.20:
            # Get titles for uncited PMIDs
            uncited_with_titles = []
            for ext in extractions:
                if str(ext['pmid']) in uncited:
                    uncited_with_titles.append((ext['pmid'], ext.get('title', 'N/A')))
            if uncited_with_titles:
                fill_prompt = _build_citation_fill_prompt(synthesis_text, uncited_with_titles)
                try:
                    synthesis_text = client.chat(fill_prompt, max_tokens=2000)
                except Exception:
                    pass  # keep original synthesis if fill fails
                # Re-validate
                validation = validate_citations(synthesis_text, batch_pmid_set)
                uncited = validation.get('uncited_pmids', set())

        # f. Clean headers from LLM output and store in DB
        synthesis_text = _clean_synthesis_text(synthesis_text)
        uncited_ints = [int(p) for p in uncited] if uncited else None
        # Determine template_id based on batch method
        tmpl_name = 'batch_synthesis_review' if batch['method'] == 'review' else 'batch_synthesis_primary'
        with conn.cursor() as cur:
            cur.execute(
                "SELECT template_id FROM reviews.prompt_templates WHERE name = %s ORDER BY created_at DESC LIMIT 1",
                (tmpl_name,))
            tmpl_row = cur.fetchone()
            tmpl_id = tmpl_row[0] if tmpl_row else None
            cur.execute("""
                INSERT INTO reviews.batch_syntheses
                    (corpus_id, batch_label, batch_method, batch_cluster_id,
                     pmids, synthesis_text, uncited_pmids, llm_provider, llm_model,
                     prompt_used, template_id)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """, (
                corpus_id, batch_label, batch['method'],
                batch.get('cluster_id'),
                batch['pmids'],
                synthesis_text,
                uncited_ints,
                provider, model,
                prompt, tmpl_id,
            ))
            conn.commit()

        uncited_count = len(uncited) if uncited else 0
        status.text(
            f"Batch {i + 1}/{total_batches}: {batch_label} "
            f"  done ({uncited_count} uncited)"
        )
        progress.progress((i + 1) / total_batches)

    progress.empty()
    st.success(f"Synthesis complete — {total_batches} batches synthesized")
