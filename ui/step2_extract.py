"""
ui/step2_extract.py — B3 Pipeline Step 2: Extraction.

Renders schema selection (Review / Primary), field configuration,
LLM model selector, run button with progress, and step advancement.
"""

import streamlit as st

from reviews.extraction_manager import ExtractionManager
from reviews.schema_editor import render_field_configurator, clear_field_configuration
from ui.components import render_llm_selector


def render_step2_extract(conn, corpus_id: int, question: str) -> None:
    """Render the full Step 2 extraction UI."""
    st.markdown("### Step 2: Extraction")

    if not corpus_id:
        st.warning("No corpus created yet.")
        return

    manager = ExtractionManager()

    # -----------------------------------------------------------------
    # 1. STATUS HEADER
    # -----------------------------------------------------------------
    with conn.cursor() as cur:
        cur.execute("""
            SELECT
                COUNT(*) AS total,
                COUNT(*) FILTER (WHERE COALESCE(methodology, 'primary') = 'review') AS reviews,
                COUNT(*) FILTER (WHERE COALESCE(methodology, 'primary') = 'primary') AS primary_count
            FROM reviews.corpus_papers
            WHERE corpus_id = %s AND NOT COALESCE(manually_excluded, FALSE)
        """, (corpus_id,))
        row = cur.fetchone()
        total, review_count, primary_count = row

        cur.execute("""
            SELECT
                COUNT(*) FILTER (
                    WHERE extraction_source IS NOT NULL
                      AND NOT COALESCE(extraction_failed, FALSE)
                ) AS extracted,
                COUNT(*) FILTER (WHERE extraction_failed = TRUE) AS failed
            FROM reviews.extractions
            WHERE corpus_id = %s
        """, (corpus_id,))
        ext_row = cur.fetchone()
        extracted, failed_count = ext_row

    eligible = total - failed_count
    pending_count = eligible - extracted
    if pending_count < 0:
        pending_count = 0
    pct = extracted / eligible if eligible > 0 else 0.0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Papers", total)
    c2.metric("Reviews", review_count)
    c3.metric("Primary", primary_count)
    c4.metric("Extracted", f"{extracted} / {total}")

    if total > 0:
        st.progress(min(extracted / total, 1.0))

    if failed_count > 0:
        st.warning(f"{failed_count} paper(s) failed extraction (excluded from synthesis)")

    # -----------------------------------------------------------------
    # STEP ADVANCEMENT (shown when threshold met)
    # -----------------------------------------------------------------
    if pct >= 0.80 and extracted > 0:
        fail_note = f" ({failed_count} failed, excluded)" if failed_count else ""
        st.success(f"Extraction complete — {extracted}/{eligible} papers extracted{fail_note}")
        if st.button("Proceed to Synthesis", key="b3_to_synth", type="primary"):
            st.session_state['b3_step'] = 3
            st.rerun()

    # -----------------------------------------------------------------
    # 2. SCHEMA SELECTION — clear choice first
    # -----------------------------------------------------------------
    st.markdown("---")

    corpus_name = st.session_state.get('active_corpus_name', f'Corpus {corpus_id}')

    # Build schema options based on corpus composition
    schema_options = []
    if review_count > 0 and primary_count > 0:
        schema_options = ["Primary Research", "Review / Meta-Analysis", "Both (run sequentially)"]
        default_schema = 2  # Both
    elif review_count > 0:
        schema_options = ["Review / Meta-Analysis"]
        default_schema = 0
    else:
        schema_options = ["Primary Research"]
        default_schema = 0

    selected_schema = st.radio(
        "Extraction schema",
        schema_options,
        index=default_schema,
        key="b3_schema_choice",
        horizontal=True,
    )

    do_review = selected_schema in ("Review / Meta-Analysis", "Both (run sequentially)")
    do_primary = selected_schema in ("Primary Research", "Both (run sequentially)")

    # -----------------------------------------------------------------
    # 3. FIELD CONFIGURATION — scoped to selected schema
    # -----------------------------------------------------------------
    review_config = None
    primary_config = None

    if do_review and review_count > 0:
        st.markdown("---")
        st.markdown(f"**Review / Meta-Analysis schema** — {review_count} papers")
        review_config = render_field_configurator(
            corpus_name=corpus_name,
            research_question=question,
            key_prefix="b3_review",
            forced_template="review",
        )
        # Prompt preview
        if review_config:
            with st.expander("Review extraction prompt (click to view / edit)"):
                edited = st.text_area(
                    "Prompt",
                    value=review_config['prompt_template'],
                    height=300,
                    key="b3_review_prompt_edit",
                )
                review_config['prompt_template'] = edited

    if do_primary and primary_count > 0:
        st.markdown("---")
        st.markdown(f"**Primary Research schema** — {primary_count} papers")
        primary_config = render_field_configurator(
            corpus_name=corpus_name,
            research_question=question,
            key_prefix="b3_primary",
            forced_template="primary_research",
        )
        # Prompt preview
        if primary_config:
            with st.expander("Primary extraction prompt (click to view / edit)"):
                edited = st.text_area(
                    "Prompt",
                    value=primary_config['prompt_template'],
                    height=300,
                    key="b3_primary_prompt_edit",
                )
                primary_config['prompt_template'] = edited

    # -----------------------------------------------------------------
    # 4. LLM SELECTOR + RUN
    # -----------------------------------------------------------------
    st.markdown("---")

    col_llm, col_test = st.columns([3, 1])
    with col_llm:
        provider, model = render_llm_selector(
            key="b3_extract_llm",
            default_provider="deepseek",
            default_model="deepseek-chat",
            label="Extraction model",
        )
    with col_test:
        st.write("")
        st.write("")
        if st.button("🔌 Test", key="test_llm_conn", help="Test API connection"):
            try:
                from rag.llm import LLMClient
                test_llm = LLMClient(provider=provider, model=model)
                result = test_llm.test_connection()
                if result['status'] == 'success':
                    st.success(f"✓ {provider} connected")
                else:
                    st.error(f"✗ {result['error'][:100]}")
            except Exception as e:
                st.error(f"✗ {str(e)[:100]}")

    has_any_config = (
        (review_config is not None and do_review and review_count > 0)
        or (primary_config is not None and do_primary and primary_count > 0)
    )

    # Count pending papers for selected schema only
    selected_total = 0
    if do_review:
        selected_total += review_count
    if do_primary:
        selected_total += primary_count

    with conn.cursor() as cur:
        # Count already-extracted papers matching the selected schema
        methodology_filter = []
        if do_review:
            methodology_filter.append('review')
        if do_primary:
            methodology_filter.append('primary')
        cur.execute("""
            SELECT COUNT(*)
            FROM reviews.extractions e
            JOIN reviews.corpus_papers cp
                ON cp.corpus_id = e.corpus_id AND cp.pmid = e.pmid
            WHERE e.corpus_id = %s
              AND NOT COALESCE(e.extraction_failed, FALSE)
              AND e.extraction_source IS NOT NULL
              AND COALESCE(cp.methodology, 'primary') = ANY(%s)
              AND NOT COALESCE(cp.manually_excluded, FALSE)
        """, (corpus_id, methodology_filter))
        selected_extracted = cur.fetchone()[0]

    selected_pending = max(0, selected_total - selected_extracted)
    run_disabled = not has_any_config or selected_pending <= 0

    run_label = (
        f"Run Extraction — {selected_pending} papers"
        if not run_disabled
        else "Configure schema above to enable extraction"
    )

    # Provider-aware cost estimation
    cost_per_paper = {
        'deepseek': 0.002,
        'kimi': 0.008,
        'openai': 0.015,
        'anthropic': 0.10,
    }.get(provider, 0.02)
    estimated_cost = selected_pending * cost_per_paper
    st.caption(f"Estimated cost: ~${estimated_cost:.2f} ({provider})")

    col_run, col_rerun, col_reset = st.columns([3, 2, 1])

    with col_run:
        run_clicked = st.button(
            run_label, key="b3_run_extraction",
            type="primary", disabled=run_disabled,
        )

    with col_rerun:
        rerun_disabled = not has_any_config or selected_total <= 0
        rerun_clicked = st.button(
            f"Re-extract all ({selected_total})",
            key="b3_rerun_extraction",
            disabled=rerun_disabled,
            help="Re-run extraction for ALL papers, overwriting existing extractions.",
        )

    with col_reset:
        if st.button("Reset Fields", key="b3_reset_fields", use_container_width=True):
            clear_field_configuration("b3_review")
            clear_field_configuration("b3_primary")
            st.rerun()

    # Resolve which mode
    force_reextract = rerun_clicked
    run_clicked = run_clicked or rerun_clicked

    # -----------------------------------------------------------------
    # 5. EXECUTION
    # -----------------------------------------------------------------
    if run_clicked:
        total_processed = 0
        total_skipped = 0
        total_errors = 0
        all_error_details = []

        # Pass A: Reviews
        if review_config and do_review and review_count > 0:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT pmid::text FROM reviews.corpus_papers
                    WHERE corpus_id = %s
                      AND NOT COALESCE(manually_excluded, FALSE)
                      AND COALESCE(methodology, 'primary') = 'review'
                """, (corpus_id,))
                review_pmids = [r[0] for r in cur.fetchall()]

            if review_pmids:
                st.markdown(f"**Extracting {len(review_pmids)} reviews...**")
                progress_a = st.progress(0.0)
                status_a = st.empty()

                def update_review_progress(current, total_p, pmid):
                    progress_a.progress(current / total_p if total_p > 0 else 1.0)
                    status_a.text(f"Reviews: {current}/{total_p} — PMID {pmid}")

                result_a = manager.run_extraction_adhoc(
                    corpus_id=corpus_id,
                    prompt_template=review_config['prompt_template'],
                    common_fields=review_config['common_fields'],
                    specific_fields=review_config['specific_fields'],
                    provider=provider,
                    model=model,
                    skip_existing=not force_reextract,
                    progress_callback=update_review_progress,
                    pmid_filter=review_pmids,
                )
                total_processed += result_a['processed']
                total_skipped += result_a['skipped']
                total_errors += result_a['errors']
                all_error_details.extend(result_a.get('error_details', []))
                progress_a.empty()
                status_a.empty()

        # Pass B: Primary research
        if primary_config and do_primary and primary_count > 0:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT pmid::text FROM reviews.corpus_papers
                    WHERE corpus_id = %s
                      AND NOT COALESCE(manually_excluded, FALSE)
                      AND COALESCE(methodology, 'primary') = 'primary'
                """, (corpus_id,))
                primary_pmids = [r[0] for r in cur.fetchall()]

            if primary_pmids:
                st.markdown(f"**Extracting {len(primary_pmids)} primary research papers...**")
                progress_b = st.progress(0.0)
                status_b = st.empty()

                def update_primary_progress(current, total_p, pmid):
                    progress_b.progress(current / total_p if total_p > 0 else 1.0)
                    status_b.text(f"Primary: {current}/{total_p} — PMID {pmid}")

                result_b = manager.run_extraction_adhoc(
                    corpus_id=corpus_id,
                    prompt_template=primary_config['prompt_template'],
                    common_fields=primary_config['common_fields'],
                    specific_fields=primary_config['specific_fields'],
                    provider=provider,
                    model=model,
                    skip_existing=not force_reextract,
                    progress_callback=update_primary_progress,
                    pmid_filter=primary_pmids,
                )
                total_processed += result_b['processed']
                total_skipped += result_b['skipped']
                total_errors += result_b['errors']
                all_error_details.extend(result_b.get('error_details', []))
                progress_b.empty()
                status_b.empty()

        st.success(
            f"Done — {total_processed} extracted, "
            f"{total_skipped} skipped, {total_errors} errors"
        )
        if all_error_details:
            with st.expander(f"Error details ({len(all_error_details)} errors)"):
                for err in all_error_details[:30]:
                    st.text(f"PMID {err['pmid']}: {err['error']}")
        st.rerun()

    # -----------------------------------------------------------------
    # 6. RETRY FAILED
    # -----------------------------------------------------------------
    if failed_count > 0:
        st.markdown("---")
        if st.button(
            f"Retry {failed_count} failed papers",
            key="b3_retry_failed",
        ):
            with conn.cursor() as cur:
                cur.execute("""
                    UPDATE reviews.extractions
                    SET extraction_failed = FALSE, attempt_count = 0
                    WHERE corpus_id = %s AND extraction_failed = TRUE
                """, (corpus_id,))
                conn.commit()
            st.success(f"Reset {failed_count} failed papers for re-extraction.")
            st.rerun()

    # -----------------------------------------------------------------
    # 7. BACK NAVIGATION
    # -----------------------------------------------------------------
    st.markdown("---")
    if st.button("Back to corpus", key="b3_back_to_build"):
        with conn.cursor() as cur:
            cur.execute("""
                UPDATE reviews.corpus_definitions
                SET corpus_complete = FALSE, completed_at = NULL
                WHERE corpus_id = %s
            """, (corpus_id,))
            conn.commit()
        st.session_state['b3_step'] = 1
        st.rerun()
