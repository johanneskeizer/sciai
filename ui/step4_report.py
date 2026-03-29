"""
ui/step4_report.py — B3 Pipeline Step 4: Report.

Meta-synthesis across batches, report assembly, and download.
"""

import re
from datetime import datetime

import streamlit as st

from rag.llm import LLMClient
from rag.pipeline import validate_citations
from ui.components import render_llm_selector, fetch_paper_metadata


# ======================================================================
# Prompt builders
# ======================================================================

def _build_meta_synthesis_prompt(
    conn,
    research_question: str,
    batch_texts: list[dict],
    total_papers: int,
    review_count: int,
    primary_count: int,
) -> tuple[str, int | None]:
    """Build the meta-synthesis prompt from DB template + batch data.

    Returns (filled_prompt, template_id).
    """
    # Load latest template from DB
    with conn.cursor() as cur:
        cur.execute("""
            SELECT template_id, template_text
            FROM reviews.prompt_templates
            WHERE name = 'meta_synthesis'
            ORDER BY version DESC LIMIT 1
        """)
        row = cur.fetchone()

    if not row:
        raise RuntimeError("No meta_synthesis template found in reviews.prompt_templates")

    template_id, template_text = row

    # Build batch sections
    batch_blocks = []
    for bt in batch_texts:
        batch_blocks.append(
            f"---\n"
            f"Batch: {bt['label']} ({bt['method']})\n"
            f"Papers: {bt['paper_count']}\n"
            f"Synthesis:\n{bt['text']}\n"
            f"---"
        )
    batch_sections = "\n\n".join(batch_blocks)

    # Fill template variables
    prompt = template_text.replace('{question}', research_question)
    prompt = prompt.replace('{total_papers}', str(total_papers))
    prompt = prompt.replace('{n_batches}', str(len(batch_texts)))
    prompt = prompt.replace('{batch_sections}', batch_sections)
    # Legacy v1 variables
    prompt = prompt.replace('{research_question}', research_question)
    prompt = prompt.replace('{review_count}', str(review_count))
    prompt = prompt.replace('{primary_count}', str(primary_count))
    prompt = prompt.replace('{batch_blocks}', batch_sections)

    return prompt, template_id


# ======================================================================
# Integration synthesis (fast path with both review + primary)
# ======================================================================

def _build_integration_synthesis(
    conn, corpus_id: int, question: str,
    review_synthesis: str, primary_synthesis: str,
    provider: str, model: str,
) -> str:
    """
    Produces a 400-600 word integration of review and primary
    research syntheses. Only called when both exist on fast path.
    """
    prompt = f"""You are integrating two synthesis documents for a systematic \
review on Parkinson's disease.

RESEARCH QUESTION: {question}

SYNTHESIS A — Reviews and Meta-Analyses:
{review_synthesis[:3000]}

SYNTHESIS B — Primary Research:
{primary_synthesis[:3000]}

Write an integration of 400-600 words that:

1. CONVERGENCE: In 1-2 paragraphs, state what the review \
literature and primary research agree on. Where do reviews' \
conclusions rest on solid primary evidence? Cite PMIDs \
from both syntheses [PMID:XXXXXXXX].

2. TENSION: In 1 paragraph, identify the most important \
place where review conclusions and primary evidence diverge, \
or where primary research reveals something reviews have not \
yet processed. If no meaningful tension exists, state that explicitly.

3. ANSWER: In 2-3 sentences, directly answer the research \
question: {question}
State confidence: HIGH / MODERATE / LOW and justify briefly.

FORMAT:
- Flowing prose, no headers
- Do NOT use # or ## or ### headings
- Every factual claim must cite [PMID:XXXXXXXX]
- Do not introduce new information not in the syntheses above
"""
    client = LLMClient(provider=provider, model=model)
    return client.chat(prompt, max_tokens=1000)


def _clean_synthesis_text(text: str) -> str:
    """Convert # and ## headings to **bold**, keep ### subheadings."""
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
# Methodology annex (pure DB, no LLM)
# ======================================================================

def build_methodology_annex(conn, corpus_id: int) -> str:
    """Build Annex A: Methodology from DB queries. No LLM involvement."""
    nr = "Not recorded"

    with conn.cursor() as cur:
        # Q1 — Corpus definition
        cur.execute("""
            SELECT semantic_query, keyword_query, cluster_ids
            FROM reviews.corpus_definitions
            WHERE corpus_id = %s
        """, (corpus_id,))
        q1 = cur.fetchone()
        semantic_query = q1[0] if q1 and q1[0] else nr
        keyword_query = q1[1] if q1 and q1[1] else nr
        cluster_ids = q1[2] if q1 and q1[2] else []

        # Q2 — Paper counts and year range
        cur.execute("""
            SELECT
                COUNT(*) as total,
                COUNT(*) FILTER (WHERE cp.methodology='review') as reviews,
                COUNT(*) FILTER (WHERE cp.methodology!='review' OR cp.methodology IS NULL) as primary_c,
                MIN(p.year) as year_min,
                MAX(p.year) as year_max
            FROM reviews.corpus_papers cp
            JOIN pubmed.papers p ON p.pmid = cp.pmid::text
            WHERE cp.corpus_id = %s
        """, (corpus_id,))
        q2 = cur.fetchone()
        total = q2[0] or 0
        reviews = q2[1] or 0
        primary_c = q2[2] or 0
        year_min = q2[3] or nr
        year_max = q2[4] or nr
        review_pct = round(100 * reviews / total) if total > 0 else 0
        primary_pct = round(100 * primary_c / total) if total > 0 else 0

        # Q3 — Fulltext availability
        cur.execute("""
            SELECT
                COUNT(*) FILTER (WHERE ft.imported = true) as has_ft,
                COUNT(*) FILTER (WHERE ft.imported IS NOT TRUE) as abs_only
            FROM reviews.corpus_papers cp
            LEFT JOIN ops.fulltexts ft ON ft.pmid = cp.pmid::text
            WHERE cp.corpus_id = %s
        """, (corpus_id,))
        q3 = cur.fetchone()
        has_ft = q3[0] or 0
        abs_only = q3[1] or 0
        ft_pct = round(100 * has_ft / total) if total > 0 else 0
        abs_pct = round(100 * abs_only / total) if total > 0 else 0

        # Q4 — Extraction statistics
        cur.execute("""
            SELECT
                COUNT(*) FILTER (WHERE extraction_source='abstract_only')
                    as extracted_abs,
                COUNT(*) FILTER (WHERE extraction_failed = true)
                    as failed,
                MIN(llm_provider) as provider,
                MIN(llm_model) as model
            FROM reviews.extractions
            WHERE corpus_id = %s
        """, (corpus_id,))
        q4 = cur.fetchone()
        extracted_abs = q4[0] or 0
        failed = q4[1] or 0
        extraction_provider = q4[2] or nr
        extraction_model = q4[3] or nr

        # Q5 — Tier counts (try staging first, fall back to corpus_papers)
        cur.execute("""
            SELECT discovery_tier,
                COUNT(*) as retrieved,
                SUM(CASE WHEN user_decision='included' THEN 1 ELSE 0 END) as included
            FROM reviews.corpus_screening_staging
            WHERE corpus_id = %s
            GROUP BY discovery_tier ORDER BY discovery_tier
        """, (corpus_id,))
        tier_rows = cur.fetchall()
        if not tier_rows:
            cur.execute("""
                SELECT discovery_tier, COUNT(*) as included,
                       COUNT(*) as retrieved
                FROM reviews.corpus_papers
                WHERE corpus_id = %s AND discovery_tier IS NOT NULL
                GROUP BY discovery_tier ORDER BY discovery_tier
            """, (corpus_id,))
            tier_rows = cur.fetchall()

        tier_data = {}
        for row in tier_rows:
            tier_data[row[0]] = {'retrieved': row[1], 'included': row[2]}

        tier_labels = {
            1: "Both searches, within selected collections",
            2: "One search, within selected collections",
            3: "Both searches, outside selected collections",
            4: "One search, outside selected collections",
        }
        tier_table_rows = []
        for t in range(1, 5):
            d = tier_data.get(t, {'retrieved': 0, 'included': 0})
            tier_table_rows.append(
                f"| {tier_labels[t]} | {d['retrieved']} | {d['included']} |"
            )
        tier_table = "\n".join(tier_table_rows)

        # Cross-cutting topic note
        total_included = sum(
            tier_data.get(t, {}).get('included', 0) for t in range(1, 5))
        in_scope_included = (
            tier_data.get(1, {}).get('included', 0)
            + tier_data.get(2, {}).get('included', 0))
        out_scope_included = (
            tier_data.get(3, {}).get('included', 0)
            + tier_data.get(4, {}).get('included', 0))

        if total_included > 0 and in_scope_included < (0.20 * total_included):
            topic_note = (
                "\n*Note: The majority of papers were retrieved outside the "
                "selected topic collections, and most were found by only one "
                "search method. This indicates the research topic is "
                "cross-cutting — relevant papers are distributed across "
                "multiple areas of the PD literature rather than concentrated "
                "in a single cluster. This is scientifically informative: "
                "it suggests the topic has not yet been recognized as a "
                "distinct research community in the PD knowledge map.*\n"
            )
        else:
            topic_note = ""

        # Q6 — Batch synthesis summary
        cur.execute("""
            SELECT batch_label, batch_method,
                   array_length(pmids,1) as paper_count,
                   llm_provider, llm_model
            FROM reviews.batch_syntheses
            WHERE corpus_id = %s
            ORDER BY batch_method DESC, batch_label
        """, (corpus_id,))
        batch_rows = cur.fetchall()
        n_batches = len(batch_rows)
        batch_table_rows = []
        for row in batch_rows:
            batch_table_rows.append(
                f"| {row[0]} | {row[1]} | {row[2]} | {row[3]}/{row[4]} |"
            )
        batch_table = "\n".join(batch_table_rows) if batch_table_rows else "| No batches | — | — | — |"

        # Q7 — Meta-synthesis model
        cur.execute("""
            SELECT llm_provider, llm_model
            FROM reviews.meta_syntheses
            WHERE corpus_id = %s
            ORDER BY created_at DESC LIMIT 1
        """, (corpus_id,))
        q7 = cur.fetchone()
        meta_provider = q7[0] if q7 else nr
        meta_model = q7[1] if q7 else nr

        # Q8 — Selected collections and areas
        collection_table_rows = []
        if cluster_ids:
            cur.execute("""
                SELECT ka.name as area_name,
                       mc.cluster_id,
                       mc.terms,
                       (SELECT COUNT(*) FROM ops.paper_clusters pc
                        WHERE pc.cluster_id = mc.cluster_id) as paper_count
                FROM ops.knowledge_areas ka
                JOIN ops.mesh_clusters mc
                    ON mc.cluster_id = ANY(ka.cluster_ids)
                WHERE mc.cluster_id = ANY(%s::int[])
                ORDER BY ka.display_order, mc.cluster_id
            """, (cluster_ids,))
            for row in cur.fetchall():
                top_terms = ", ".join(row[2][:4]) if row[2] else nr
                collection_table_rows.append(
                    f"| {row[0]} | {row[1]} | {top_terms} | {row[3]} |"
                )
        collection_table = "\n".join(collection_table_rows) if collection_table_rows else "| No collections selected | — | — | — |"

    # Synthesis paragraph
    if n_batches > 1:
        synthesis_para = (
            f"Batch syntheses were combined in a meta-synthesis "
            f"({meta_provider} / {meta_model}) structured around: "
            f"established findings, contradictions and tensions, "
            f"mechanistic integration, critical gaps, and evidence "
            f"quality assessment."
        )
    else:
        synthesis_para = (
            "This corpus used single-batch synthesis (fewer than 70 "
            "extracted papers). No meta-synthesis was performed."
        )

    annex = f"""---

## Annex A: Methodology

### A.1 Knowledge Architecture

SciAI organizes the Parkinson's disease literature at three levels:
**Areas** (15 thematic groupings), **Collections** (85 empirically
computed MeSH co-occurrence clusters), and **Corpus**
(research-question-scoped, human-curated paper sets).

This review used the following collections as its search scope:

| Area | Collection ID | Top Terms | Papers in collection |
|------|--------------|-----------|----------------------|
{collection_table}

Collection scope is a relevance boost, not a filter. All papers
in the SciAI database remained searchable regardless of collection
membership. Papers within selected collections received a +0.15
relevance score bonus.

### A.2 Corpus Construction

Papers were retrieved through two independent search methods —
keyword matching and semantic similarity — and classified by
whether they fell within the selected topic collections and
whether both methods agreed:

| Retrieval basis | Retrieved | Included |
|----------------|-----------|---------|
{tier_table}
{topic_note}
Search parameters:
- Semantic query: "{semantic_query}"
- Keyword query: "{keyword_query}"

LLM relevance screening classified retrieved papers as RELEVANT,
MARGINAL, or NOT RELEVANT in batches of 25. Final inclusion
decisions were made by the researcher.

**Corpus composition:**

| | |
|---|---|
| Total papers | {total} |
| Reviews / Meta-analyses | {reviews} ({review_pct}%) |
| Primary research | {primary_c} ({primary_pct}%) |
| Year range | {year_min}\u2013{year_max} |
| Papers with full text | {has_ft} ({ft_pct}%) |
| Papers with abstract only | {abs_only} ({abs_pct}%) |

### A.3 Structured Extraction

Each paper was processed individually by {extraction_provider}
({extraction_model}) using a structured extraction schema
selected by publication type:

| Publication type | Schema | Papers |
|-----------------|--------|--------|
| Reviews / Meta-analyses | Review / Meta-Analysis | {reviews} |
| Primary research | Primary Research | {primary_c} |

Extraction notes:
- {extracted_abs} papers were extracted from abstract only
  (no full text available); fields requiring methodology detail
  or results sections may be incomplete for these papers.
- {failed} papers failed extraction after 2 attempts and were
  excluded from synthesis.
- Extraction accuracy was not formally validated. LLM extraction
  errors are possible, particularly for complex quantitative
  findings.

### A.4 Synthesis

Extracted papers were grouped into {n_batches} synthesis
batches and synthesized independently:

| Batch | Type | Papers | Model |
|-------|------|--------|-------|
{batch_table}

Synthesis prompts required citation of every paper in each batch
([PMID:XXXXXXXX] format). Citation coverage was validated
programmatically; a citation fill pass was run automatically
when coverage fell below 80%.

{synthesis_para}

### A.5 Limitations

- **No study quality assessment.** The pipeline does not assess
  risk of bias, study design quality, or statistical validity.
  All papers are treated equally regardless of sample size or
  methodological rigor.
- **LLM extraction and synthesis errors.** Extraction and
  synthesis steps involve large language models that may
  misinterpret, simplify, or hallucinate. All claims should
  be verified against primary sources before citation.
- **Incomplete full-text coverage.** {abs_only} of {total}
  papers ({abs_pct}%) were processed from abstract only.
- **English-language bias.** The SciAI corpus uses PubMed with
  English-language queries. Non-English literature is
  systematically underrepresented.
- **Corpus completeness.** Four-tier retrieval maximises recall
  but cannot guarantee exhaustive coverage.

---"""

    return annex


# ======================================================================
# Report assembly
# ======================================================================

def _assemble_report(
    conn,
    corpus_id: int,
    question: str,
    meta_text: str | None,
    batch_syntheses: list[dict],
    is_fast_path: bool,
    meta_tables: str | None = None,
    integration_provider: str = "deepseek",
    integration_model: str = "deepseek-chat",
) -> str:
    """Assemble the final markdown report."""
    from collections import Counter

    # Gather corpus stats
    with conn.cursor() as cur:
        cur.execute("""
            SELECT
                COUNT(*) AS total,
                COUNT(*) FILTER (WHERE COALESCE(methodology, 'primary') = 'review') AS reviews,
                COUNT(*) FILTER (WHERE COALESCE(methodology, 'primary') = 'primary') AS primary_ct
            FROM reviews.corpus_papers
            WHERE corpus_id = %s AND NOT COALESCE(manually_excluded, FALSE)
        """, (corpus_id,))
        total, review_count, primary_count = cur.fetchone()

        # Extraction stats
        cur.execute("""
            SELECT
                COUNT(*) FILTER (
                    WHERE extraction_source IS NOT NULL
                      AND NOT COALESCE(extraction_failed, FALSE)
                ) AS extracted,
                COUNT(*) FILTER (WHERE extraction_source = 'abstract_only') AS abstract_only,
                COUNT(*) FILTER (WHERE extraction_failed = TRUE) AS failed
            FROM reviews.extractions
            WHERE corpus_id = %s
        """, (corpus_id,))
        extracted, abstract_only, failed = cur.fetchone()

        # Tier counts
        cur.execute("""
            SELECT discovery_tier, COUNT(*)
            FROM reviews.corpus_papers
            WHERE corpus_id = %s AND NOT COALESCE(manually_excluded, FALSE)
            GROUP BY discovery_tier ORDER BY discovery_tier
        """, (corpus_id,))
        tier_counts = {r[0]: r[1] for r in cur.fetchall()}

    # Collect all cited PMIDs across all texts
    all_text = (meta_text or "") + " ".join(b['text'] for b in batch_syntheses)
    cited_pmids = sorted(set(int(m) for m in re.findall(r'\[PMID:(\d+)\]', all_text)))

    # ── Study characteristics from extraction data (Section 5) ──
    methodology_counter = Counter()
    with conn.cursor() as cur:
        cur.execute("""
            SELECT e.extraction
            FROM reviews.extractions e
            JOIN reviews.corpus_papers cp
                ON cp.pmid = e.pmid AND cp.corpus_id = e.corpus_id
            WHERE e.corpus_id = %s
              AND NOT COALESCE(e.extraction_failed, FALSE)
              AND NOT COALESCE(cp.manually_excluded, FALSE)
        """, (corpus_id,))
        for row in cur.fetchall():
            ext = row[0] if isinstance(row[0], dict) else {}
            mt = ext.get('methodology_types', [])
            if isinstance(mt, list):
                for m in mt:
                    methodology_counter[m] += 1
            elif mt:
                methodology_counter[str(mt)] += 1

    # Fulltext vs abstract-only counts, year range (from extraction_source)
    with conn.cursor() as cur:
        cur.execute("""
            SELECT
                COUNT(*) FILTER (WHERE e.extraction_source = 'fulltext') AS with_ft,
                COUNT(*) FILTER (WHERE e.extraction_source = 'abstract_only') AS without_ft,
                MIN(p.year) AS year_min,
                MAX(p.year) AS year_max
            FROM reviews.extractions e
            JOIN pubmed.papers p ON p.pmid = e.pmid::text
            WHERE e.corpus_id = %s
              AND (e.extraction_failed IS NULL OR e.extraction_failed = false)
        """, (corpus_id,))
        ft_count, no_ft_count, year_min, year_max = cur.fetchone()

    # Study characteristics table
    meth_label_map = {
        'laboratory': 'Laboratory / In vitro',
        'animal': 'Animal model',
        'observational': 'Observational / Epidemiological',
        'clinical': 'Clinical trial',
        'computational': 'Computational / Bioinformatics',
    }
    study_char_rows = []
    for mtype, count in methodology_counter.most_common():
        label = meth_label_map.get(mtype, mtype.title())
        study_char_rows.append(f"| {label} | {count} |")
    study_char_table = "\n".join(study_char_rows) if study_char_rows else "| N/A | 0 |"

    year_range_str = f"{year_min}–{year_max}" if year_min and year_max else "N/A"

    date_str = datetime.now().strftime("%Y-%m-%d")

    # ── Retrieval summary (Section 2) ──
    in_scope_ct = sum(tier_counts.get(t, 0) for t in [1, 2])
    out_scope_ct = sum(tier_counts.get(t, 0) for t in [3, 4])
    retrieval_summary = (
        f"  - Retrieval: {in_scope_ct} papers from selected collections, "
        f"{out_scope_ct} papers from adjacent areas via cross-domain search\n"
        f"  - Search methods: keyword (Boolean) + semantic similarity "
        f"(S-PubMedBERT-MS-MARCO embeddings)"
    )

    # Narrative section
    meta_sections = {}  # populated by v2 parser on full path
    if is_fast_path:
        # Separate review and primary batches
        review_batches = [b for b in batch_syntheses if b['method'] == 'review']
        primary_batches = [b for b in batch_syntheses if b['method'] != 'review']

        has_reviews = len(review_batches) > 0
        has_primary = len(primary_batches) > 0

        if has_reviews and has_primary:
            review_text = "\n\n".join(b['text'] for b in review_batches)
            primary_text = "\n\n".join(b['text'] for b in primary_batches)
            # Run integration LLM call
            integration = _build_integration_synthesis(
                conn, corpus_id, question,
                review_text, primary_text,
                provider=integration_provider,
                model=integration_model,
            )
            narrative = (
                integration
                + "\n\n---\n\n"
                + "### Reviews and Meta-Analyses\n\n"
                + _clean_synthesis_text(review_text)
                + "\n\n---\n\n"
                + "### Primary Research\n\n"
                + _clean_synthesis_text(primary_text)
            )
            # Store integration as meta-synthesis text
            meta_text = integration
        elif has_reviews:
            narrative = _clean_synthesis_text(
                "\n\n".join(b['text'] for b in review_batches))
        else:
            narrative = _clean_synthesis_text(
                "\n\n".join(b['text'] for b in primary_batches))

        synth_method = f"{len(batch_syntheses)} batches, direct assembly (small corpus)"
    else:
        synth_method = f"{len(batch_syntheses)} batches, meta-synthesized"
        # Parse v2 structured sections from meta-synthesis output
        raw_meta = meta_text or ""
        meta_sections = _parse_meta_sections(raw_meta)
        # Section 3 narrative = mechanistic integration + evidence quality + answer
        narrative_parts = []
        if meta_sections.get('mechanistic_integration'):
            narrative_parts.append(meta_sections['mechanistic_integration'])
        if meta_sections.get('evidence_quality'):
            narrative_parts.append(meta_sections['evidence_quality'])
        if meta_sections.get('answer'):
            narrative_parts.append(meta_sections['answer'])
        if narrative_parts:
            narrative = "\n\n".join(narrative_parts)
        else:
            # Fallback: no v2 sections found, use full text
            # Strip unwanted LLM-generated sections
            narrative = _strip_unwanted_sections(raw_meta)
            narrative = _clean_synthesis_text(narrative)

    # Executive summary: first 2-3 prose paragraphs only
    executive_summary = _extract_executive_summary(
        meta_text or "\n\n".join(b['text'] for b in batch_syntheses))

    # Strip executive summary from narrative for Section 3 (avoid duplication)
    narrative = strip_executive_summary(narrative)

    # ── Section 4: Key Findings ──
    if is_fast_path:
        # Build data-driven Section 4 from extraction records
        with conn.cursor() as cur:
            cur.execute("""
                SELECT
                    e.extraction->>'finding_type' as finding_type,
                    e.extraction->>'relevance' as relevance,
                    cp.methodology as paper_type
                FROM reviews.extractions e
                JOIN reviews.corpus_papers cp
                    ON cp.pmid = e.pmid AND cp.corpus_id = e.corpus_id
                WHERE e.corpus_id = %s
                  AND (e.extraction_failed IS NULL
                       OR e.extraction_failed = false)
            """, (corpus_id,))
            ext_rows = cur.fetchall()

        # Finding type distribution (primary research)
        from collections import Counter as _Counter
        finding_counter = _Counter()
        relevance_counter = _Counter()
        for row in ext_rows:
            ft = row[0] or 'Not classifiable'
            rel = row[1] or 'Not rated'
            paper_type = row[2] or 'primary'
            if paper_type != 'review':
                finding_counter[ft] += 1
            relevance_counter[rel] += 1

        finding_rows = []
        for ft, count in finding_counter.most_common():
            finding_rows.append(f"| {ft} | {count} |")
        finding_table = "\n".join(finding_rows) if finding_rows else "| N/A | 0 |"

        relevance_rows = []
        for rel, count in relevance_counter.most_common():
            relevance_rows.append(f"| {rel} | {count} |")
        relevance_table = "\n".join(relevance_rows) if relevance_rows else "| N/A | 0 |"

        key_findings_section = (
            f"### 4a. Evidence Summary\n\n"
            f"This corpus of {total} papers comprises {review_count} reviews "
            f"and {primary_count} primary research papers spanning "
            f"{year_min or '?'} to {year_max or '?'}.\n\n"
            f"**Finding directions** (primary research):\n\n"
            f"| Finding type | Papers |\n"
            f"|-------------|--------|\n"
            f"{finding_table}\n\n"
            f"**Relevance distribution:**\n\n"
            f"| Relevance rating | Papers |\n"
            f"|-----------------|--------|\n"
            f"{relevance_table}"
        )

        # 4b. Key Gaps from review extractions
        with conn.cursor() as cur:
            cur.execute("""
                SELECT e.extraction->>'explicit_gaps' as gaps, e.pmid
                FROM reviews.extractions e
                JOIN reviews.corpus_papers cp
                    ON cp.pmid = e.pmid AND cp.corpus_id = e.corpus_id
                WHERE e.corpus_id = %s
                  AND cp.methodology = 'review'
                  AND e.extraction->>'explicit_gaps' IS NOT NULL
                  AND e.extraction->>'explicit_gaps' != ''
                  AND e.extraction->>'explicit_gaps' != 'None'
                  AND e.extraction->>'explicit_gaps' != 'N/A'
                ORDER BY e.pmid
            """, (corpus_id,))
            gap_rows = cur.fetchall()

        if gap_rows:
            gap_lines = []
            for gap_text, pmid in gap_rows[:5]:
                # Truncate long gap texts
                gt = gap_text[:200] + '...' if len(gap_text) > 200 else gap_text
                gap_lines.append(f"- {gt} [PMID:{pmid}]")
            key_findings_section += (
                f"\n\n### 4b. Key Gaps\n\n"
                f"*Identified from review extractions (explicit_gaps field):*\n\n"
                + "\n".join(gap_lines)
            )
    elif not is_fast_path and meta_sections.get('established'):
        # v2 structured sections available
        convergence = meta_sections['established']
        contradictions = meta_sections.get('contradictions', '')
        gaps = meta_sections.get('gaps', '')

        key_findings_section = (
            f"### 4a. Convergence Across Batches\n\n{convergence}"
        )
        if contradictions:
            key_findings_section += (
                f"\n\n### 4b. Contradictions and Unresolved Questions\n\n{contradictions}"
            )
        if gaps:
            key_findings_section += (
                f"\n\n### 4c. Critical Gaps\n\n{gaps}"
            )
    else:
        # No structured sections — fallback
        if meta_tables:
            key_findings_section = meta_tables
        else:
            key_findings_section = (
                "*Meta-synthesis has not been run yet. Run meta-synthesis "
                "in Step 4 to populate this section.*"
            )

    # ── Section 6: Corpus Overview (fast path) or Batch Summaries (full path) ──
    if is_fast_path:
        # Show table of all corpus papers
        all_corpus_pmids = []
        with conn.cursor() as cur:
            cur.execute("""
                SELECT cp.pmid
                FROM reviews.corpus_papers cp
                WHERE cp.corpus_id = %s AND NOT COALESCE(cp.manually_excluded, FALSE)
                ORDER BY cp.pmid
            """, (corpus_id,))
            all_corpus_pmids = [r[0] for r in cur.fetchall()]

        corpus_papers = fetch_paper_metadata(conn, all_corpus_pmids)
        paper_table_rows = []
        for i, p in enumerate(corpus_papers, 1):
            pmid = p['pmid']
            authors = p['authors'] or 'Unknown'
            year = p['year'] or '?'
            title = p['title'] or 'Untitled'
            journal = p['journal'] or ''
            doi = p['doi']
            pubmed_link = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
            if doi:
                title_cell = f"[{title}](https://doi.org/{doi})"
            else:
                title_cell = title
            pmid_cell = f"[{pmid}]({pubmed_link})"
            paper_table_rows.append(
                f"| {i} | {authors} ({year}) | {title_cell} | {journal} | {pmid_cell} |"
            )
        corpus_overview = (
            "| # | Authors (Year) | Title | Journal | PMID |\n"
            "|---|----------------|-------|---------|------|\n"
            + "\n".join(paper_table_rows)
        )
        section_6_title = "## 6. Corpus Overview"
    else:
        # Multi-batch: show batch label, count, 3-sentence summary
        batch_summary_sections = []
        for b in batch_syntheses:
            summary_text = _extract_executive_summary(b['text'])
            # Truncate to ~3 sentences
            sentences = re.split(r'(?<=[.!?])\s+', summary_text)
            brief = ' '.join(sentences[:3])
            if len(sentences) > 3:
                brief += ' ...'
            batch_summary_sections.append(
                f"### {b['label']} ({b['method']}, {b['paper_count']} papers)\n\n"
                f"{brief}"
            )
        corpus_overview = "\n\n".join(batch_summary_sections)
        section_6_title = "## 6. Batch Summaries"

    # ── Bibliography ──
    bib_papers = fetch_paper_metadata(conn, cited_pmids) if cited_pmids else []
    bib_lines = []
    for i, paper in enumerate(bib_papers, 1):
        pmid = paper['pmid']
        authors = paper['authors'] or 'Unknown authors'
        year = paper['year'] or 'n.d.'
        title = paper['title']
        journal = paper['journal']
        doi = paper['doi']
        pubmed_link = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"

        parts = [f"[{i}]", f"{authors} ({year})."]
        if doi:
            parts.append(f"[{title}](https://doi.org/{doi}).")
        else:
            parts.append(f"{title}.")
        if journal:
            parts.append(f"*{journal}*.")
        parts.append(f"[PMID:{pmid}]({pubmed_link})")
        bib_lines.append(" ".join(parts))
    bibliography = "\n\n".join(bib_lines) if bib_lines else "No citations found."

    # Build methodology annex
    methodology_annex = build_methodology_annex(conn, corpus_id)

    # Build introductory paragraph for narrative synthesis
    intro_paragraph = (
        f"This synthesis integrates findings from {review_count} review papers "
        f"and {primary_count} primary research papers, analyzed in "
        f"{len(batch_syntheses)} {'batch' if len(batch_syntheses) == 1 else 'batches'}. "
    )
    if review_count > 0 and primary_count > 0:
        review_labels = [b['label'] for b in batch_syntheses if b['method'] == 'review']
        primary_labels = [b['label'] for b in batch_syntheses if b['method'] != 'review']
        if review_labels:
            intro_paragraph += (
                f"The review-based sections draw on {review_count} published reviews "
                f"spanning {year_range_str}. "
            )
        if primary_labels:
            intro_paragraph += (
                f"The primary research sections present original findings from "
                f"{primary_count} studies. "
            )
    intro_paragraph += (
        "The integration across these perspectives follows in the subsequent sections."
    )

    # Build key gaps from review extractions (for executive summary)
    gap_lines = ""
    if is_fast_path:
        # Already computed in key_findings_section
        pass
    with conn.cursor() as cur:
        cur.execute("""
            SELECT e.extraction->>'explicit_gaps' as gaps, e.pmid
            FROM reviews.extractions e
            JOIN reviews.corpus_papers cp
                ON cp.pmid = e.pmid AND cp.corpus_id = e.corpus_id
            WHERE e.corpus_id = %s
              AND cp.methodology = 'review'
              AND e.extraction->>'explicit_gaps' IS NOT NULL
              AND e.extraction->>'explicit_gaps' != ''
              AND e.extraction->>'explicit_gaps' != 'None'
              AND e.extraction->>'explicit_gaps' != 'N/A'
            ORDER BY e.pmid
        """, (corpus_id,))
        gap_rows = cur.fetchall()
    if gap_rows:
        gap_items = []
        for gt, pmid in gap_rows[:5]:
            gt_short = gt[:200] + '...' if len(gt) > 200 else gt
            gap_items.append(f"- {gt_short} [PMID:{pmid}]")
        gap_lines = (
            "\n\n### Key Research Gaps\n\n"
            f"{len(gap_rows)} review papers identified explicit research gaps. "
            "The most frequently cited:\n\n"
            + "\n".join(gap_items)
        )

    report = f"""# Systematic Review: {question}

**Generated**: {date_str}
**Method**: SciAI B3 Systematic Review Pipeline
**Corpus**: {total} papers | {review_count} reviews + {primary_count} primary research

---

## 1. Methodology

- **Corpus**: {total} papers, human-curated via dual-method retrieval
{retrieval_summary}
- **Extraction**: {review_count} reviews + {primary_count} primary papers
  - {abstract_only} papers extracted from abstract only (no fulltext)
  - {failed} papers failed extraction (excluded from synthesis)
- **Synthesis**: {synth_method}
- Full methodology details: see **Annex A**

---

## 2. Executive Summary

{executive_summary}{gap_lines}

---

## 3. Narrative Synthesis

{intro_paragraph}

{narrative}

---

## 4. Study Characteristics

{key_findings_section}

| Study Type | Papers |
|------------|--------|
{study_char_table}

| | |
|---|---|
| Papers with fulltext | {ft_count} |
| Papers abstract-only | {no_ft_count} |
| Year range | {year_range_str} |

---

## 5. Corpus Overview

{corpus_overview}

---

## Bibliography

{bibliography}

{methodology_annex}
"""
    return report


def _split_narrative_and_tables(text: str) -> tuple[str, str]:
    """
    Split meta-synthesis LLM output into narrative prose and evidence tables.

    The LLM is instructed to produce narrative first, then markdown tables.
    We detect the first table block (line starting with |) that is preceded
    by a blank line or heading, and split there.

    Returns (narrative, tables) — either may be empty string.
    """
    if not text:
        return '', ''

    lines = text.split('\n')
    split_idx = None

    for i, line in enumerate(lines):
        stripped = line.strip()
        # Look for a heading or bold line followed by a table
        if stripped.startswith('|') and i > 0:
            # Check if this is the start of a table block (not inside narrative)
            # Walk backwards to find a heading/blank that signals the table section
            j = i - 1
            while j >= 0 and not lines[j].strip():
                j -= 1
            if j >= 0:
                prev = lines[j].strip()
                # Table section starts after a heading like "### Convergence" or "**Table 1**"
                if (prev.startswith('#') or prev.startswith('**Table') or
                        prev.startswith('**Convergence') or prev.startswith('**Contradiction') or
                        prev.startswith('**Gap')):
                    split_idx = j
                    break
                # Also catch "Table 1 —" style headings
                if 'convergence' in prev.lower() or 'contradiction' in prev.lower() or 'gap' in prev.lower():
                    split_idx = j
                    break

    if split_idx is not None:
        narrative = '\n'.join(lines[:split_idx]).strip()
        tables = '\n'.join(lines[split_idx:]).strip()
        return narrative, tables

    return text.strip(), ''


def _extract_executive_summary(synthesis_text: str) -> str:
    """Extract the first 2-3 prose paragraphs for the executive summary."""
    paragraphs = []
    for p in synthesis_text.split('\n\n'):
        s = p.strip()
        if not s:
            continue
        # Skip headings (# / ## / ###) and bold-heading lines (**...**)
        if s.startswith('#'):
            continue
        if s.startswith('**') and s.endswith('**') and '\n' not in s:
            continue
        paragraphs.append(s)
    return '\n\n'.join(paragraphs[:3])


def strip_executive_summary(text: str) -> str:
    """
    Remove leading executive summary block from synthesis text.
    The first ### subheading marks the start of the real content.
    """
    idx = text.find('\n### ')
    if idx > 0:
        return text[idx:].strip()
    # No ### found — try stripping leading bold header paragraph
    lines = text.split('\n\n')
    for i, para in enumerate(lines):
        stripped = para.strip()
        if (stripped.startswith('**') and stripped.endswith('**')
                and len(stripped) < 100):
            continue  # skip header lines
        if 'executive summary' in stripped.lower():
            continue
        return '\n\n'.join(lines[i:]).strip()
    return text


def _strip_unwanted_sections(text: str) -> str:
    """Remove LLM-generated sections that don't belong in the report.

    Strips everything from a heading containing words like
    'recommendation', 'publication', 'structure' to the end of the text
    or the next same-level heading.
    """
    unwanted = [
        'recommendation', 'publication', 'suggested structure',
        'document organization', 'proposed outline',
    ]
    lines = text.split('\n')
    result = []
    skip = False
    skip_level = None
    for line in lines:
        stripped = line.lstrip()
        # Detect heading level
        if stripped.startswith('#'):
            level = len(stripped) - len(stripped.lstrip('#'))
            heading_text = stripped.lstrip('#').strip().lower()
            if any(u in heading_text for u in unwanted):
                skip = True
                skip_level = level
                continue
            elif skip and level <= skip_level:
                # New heading at same or higher level ends the skip
                skip = False
                skip_level = None
        if not skip:
            result.append(line)
    return '\n'.join(result)


def _parse_meta_sections(text: str) -> dict:
    """Parse v2 meta-synthesis output into named sections.

    Looks for ### headings matching the v2 prompt structure.
    Returns dict with keys: established, contradictions,
    mechanistic_integration, gaps, evidence_quality, answer.
    Missing sections → empty string.
    """
    section_map = {
        'WHAT IS ESTABLISHED': 'established',
        'CONTRADICTIONS AND UNRESOLVED QUESTIONS': 'contradictions',
        'MECHANISTIC INTEGRATION': 'mechanistic_integration',
        'CRITICAL GAPS': 'gaps',
        'EVIDENCE QUALITY AND TRANSLATION RISK': 'evidence_quality',
        'ANSWER TO THE RESEARCH QUESTION': 'answer',
    }

    result = {v: '' for v in section_map.values()}

    # Split by ### headings
    import re as _re
    parts = _re.split(r'\n(?=### )', '\n' + text)

    for part in parts:
        part = part.strip()
        if not part.startswith('### '):
            continue
        # Extract heading text (first line after ###)
        first_newline = part.find('\n')
        if first_newline < 0:
            continue
        heading = part[4:first_newline].strip().upper()
        body = part[first_newline:].strip()

        for pattern, key in section_map.items():
            if pattern in heading:
                result[key] = body
                break

    return result


# ======================================================================
# Main renderer
# ======================================================================

def render_step4_report(conn, corpus_id: int, question: str) -> None:
    """Render the full Step 4 report UI."""
    st.markdown("### Step 4: Report")

    if not corpus_id:
        st.warning("No corpus created yet.")
        return

    # -----------------------------------------------------------------
    # 1. FETCH BATCH SYNTHESES
    # -----------------------------------------------------------------
    with conn.cursor() as cur:
        cur.execute("""
            SELECT synthesis_id, batch_label, batch_method,
                   array_length(pmids, 1) AS paper_count,
                   synthesis_text, created_at
            FROM reviews.batch_syntheses
            WHERE corpus_id = %s
            ORDER BY created_at
        """, (corpus_id,))
        synth_rows = cur.fetchall()

    if not synth_rows:
        st.warning("No batch syntheses found. Complete Step 3 first.")
        if st.button("Back to Synthesis", key="b3_back_no_synth"):
            st.session_state['b3_step'] = 3
            st.rerun()
        return

    batch_syntheses = []
    for row in synth_rows:
        batch_syntheses.append({
            'synthesis_id': row[0],
            'label': row[1],
            'method': row[2],
            'paper_count': row[3] or 0,
            'text': row[4],
            'created_at': row[5],
        })

    st.caption(f"{len(batch_syntheses)} batch syntheses available")

    # -----------------------------------------------------------------
    # 2. DETERMINE FAST PATH
    # -----------------------------------------------------------------
    with conn.cursor() as cur:
        cur.execute("""
            SELECT COUNT(*)
            FROM reviews.extractions e
            JOIN reviews.corpus_papers cp
                ON cp.pmid = e.pmid AND cp.corpus_id = e.corpus_id
            WHERE e.corpus_id = %s
              AND NOT COALESCE(e.extraction_failed, FALSE)
              AND NOT COALESCE(cp.manually_excluded, FALSE)
        """, (corpus_id,))
        extracted_count = cur.fetchone()[0]

    is_fast_path = extracted_count < 70

    # -----------------------------------------------------------------
    # 2b. STALENESS CHECK
    # -----------------------------------------------------------------
    synthesized_count = sum((r[3] or 0) for r in synth_rows)
    if synthesized_count < extracted_count:
        st.error(
            f"Synthesis is outdated — {extracted_count} papers extracted "
            f"but synthesis covers only {synthesized_count}. "
            f"Go to Step 3 and re-synthesize before generating the report."
        )
        if st.button("Go to Step 3", key="b3_goto_step3_stale", type="primary"):
            st.session_state['b3_step'] = 3
            st.rerun()
        return

    # -----------------------------------------------------------------
    # 3. CHECK EXISTING META-SYNTHESIS
    # -----------------------------------------------------------------
    with conn.cursor() as cur:
        cur.execute("""
            SELECT meta_id, synthesis_text, report_markdown, created_at,
                   tables_markdown
            FROM reviews.meta_syntheses
            WHERE corpus_id = %s
            ORDER BY created_at DESC LIMIT 1
        """, (corpus_id,))
        existing_meta = cur.fetchone()

    meta_text = None
    meta_tables = None
    report_md = None

    if existing_meta:
        meta_text = existing_meta[1]
        report_md = existing_meta[2]
        meta_tables = existing_meta[4]
        st.info(f"Meta-synthesis exists (created {existing_meta[3]:%Y-%m-%d %H:%M})")

    # -----------------------------------------------------------------
    # 4. META-SYNTHESIS (full path only)
    # -----------------------------------------------------------------
    if not is_fast_path:
        st.markdown("---")
        st.markdown("**Meta-Synthesis**")
        st.caption(
            f"Combines {len(batch_syntheses)} batch syntheses into a "
            f"unified narrative with convergence/contradiction analysis."
        )

        provider, model = render_llm_selector(
            key="b3_meta_synth",
            default_provider="anthropic",
            default_model="claude-sonnet-4-5",
            label="Meta-synthesis model",
        )

        meta_btn_label = "Re-run Meta-Synthesis" if meta_text else "Run Meta-Synthesis"
        if st.button(meta_btn_label, key="b3_run_meta", type="primary"):
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT
                        COUNT(*) AS total,
                        COUNT(*) FILTER (WHERE COALESCE(methodology,'primary')='review') AS rev,
                        COUNT(*) FILTER (WHERE COALESCE(methodology,'primary')='primary') AS pri
                    FROM reviews.corpus_papers
                    WHERE corpus_id = %s AND NOT COALESCE(manually_excluded, FALSE)
                """, (corpus_id,))
                total, rev_ct, pri_ct = cur.fetchone()

            batch_texts = [
                {'label': b['label'], 'method': b['method'],
                 'paper_count': b['paper_count'], 'text': b['text']}
                for b in batch_syntheses
            ]
            prompt, tmpl_id = _build_meta_synthesis_prompt(
                conn, question, batch_texts, total, rev_ct, pri_ct)

            with st.spinner("Running meta-synthesis (this may take a few minutes)..."):
                client = LLMClient(provider=provider, model=model, timeout=600)
                meta_text = client.chat(prompt, max_tokens=12000)

            # Validate citations
            all_pmids = set()
            for b in batch_syntheses:
                all_pmids.update(
                    int(m) for m in re.findall(r'\[PMID:(\d+)\]', b['text']))
            validation = validate_citations(meta_text, all_pmids)
            uncited = len(validation.get('uncited_pmids', set()))
            st.caption(f"Citation validation: {uncited} uncited PMIDs")

            # Store full LLM output (v2 produces structured prose, not tables)
            synth_ids = [b['synthesis_id'] for b in batch_syntheses]
            with conn.cursor() as cur:
                if existing_meta:
                    # UPDATE existing row, clear old report
                    cur.execute("""
                        UPDATE reviews.meta_syntheses
                        SET synthesis_text = %s, tables_markdown = NULL,
                            batch_synthesis_ids = %s,
                            llm_provider = %s, llm_model = %s,
                            prompt_used = %s, template_id = %s,
                            report_markdown = NULL,
                            created_at = NOW()
                        WHERE meta_id = %s
                    """, (meta_text, synth_ids, provider, model,
                          prompt, tmpl_id, existing_meta[0]))
                else:
                    cur.execute("""
                        INSERT INTO reviews.meta_syntheses
                            (corpus_id, batch_synthesis_ids, synthesis_text,
                             tables_markdown, llm_provider, llm_model,
                             prompt_used, template_id)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    """, (corpus_id, synth_ids, meta_text,
                          None, provider, model,
                          prompt, tmpl_id))
                conn.commit()

            st.success("Meta-synthesis complete!")
            st.rerun()

    # -----------------------------------------------------------------
    # 5. REPORT DISPLAY + GENERATION / REGENERATION
    # -----------------------------------------------------------------
    st.markdown("---")

    # For fast path with both review + primary, we need an LLM for integration
    integ_provider = "deepseek"
    integ_model = "deepseek-chat"
    if is_fast_path:
        # Check if corpus has both review and primary batches
        has_both = (
            any(b['method'] == 'review' for b in batch_syntheses)
            and any(b['method'] != 'review' for b in batch_syntheses)
        )
        if has_both:
            integ_provider, integ_model = render_llm_selector(
                key="b3_integ_llm",
                default_provider="deepseek",
                default_model="deepseek-chat",
                label="Integration synthesis model",
            )

    can_generate = len(batch_syntheses) > 0

    # Show existing report if available
    if report_md:
        with st.expander("Preview Report", expanded=False):
            st.markdown(report_md)

        corpus_name = st.session_state.get(
            'active_corpus_name') or f'corpus_{corpus_id}'
        safe_name = re.sub(r'[^a-zA-Z0-9_-]', '_', corpus_name)[:40]
        date_str = datetime.now().strftime("%Y%m%d")

        st.download_button(
            "Download Report (.md)",
            data=report_md,
            file_name=f"SciAI_Review_{safe_name}_{date_str}.md",
            mime="text/markdown",
            key="b3_download_report",
        )

    # Always show Generate / Regenerate button if possible
    if can_generate:
        btn_label = "Regenerate Report" if report_md else "Generate Report"
        if st.button(btn_label, key="b3_gen_report", type="primary"):
            with st.spinner("Assembling report..."):
                report_md = _assemble_report(
                    conn, corpus_id, question, meta_text,
                    batch_syntheses, is_fast_path,
                    meta_tables=meta_tables,
                    integration_provider=integ_provider,
                    integration_model=integ_model)

            # Store in meta_syntheses — UPDATE if exists, INSERT otherwise
            if existing_meta:
                with conn.cursor() as cur:
                    cur.execute("""
                        UPDATE reviews.meta_syntheses
                        SET report_markdown = %s
                        WHERE meta_id = %s
                    """, (report_md, existing_meta[0]))
                    conn.commit()
            else:
                # Fast path — create meta_syntheses row with report only
                synth_ids = [b['synthesis_id'] for b in batch_syntheses]
                combined_text = "\n\n".join(b['text'] for b in batch_syntheses)
                with conn.cursor() as cur:
                    cur.execute("""
                        INSERT INTO reviews.meta_syntheses
                            (corpus_id, batch_synthesis_ids, synthesis_text,
                             report_markdown, llm_provider, llm_model)
                        VALUES (%s, %s, %s, %s, %s, %s)
                    """, (corpus_id, synth_ids, combined_text,
                          report_md, 'none', 'assembled'))
                    conn.commit()

            st.success("Report generated!")
            st.rerun()
    elif not report_md:
        st.warning("No batch syntheses available. Complete Step 3 first.")

    # -----------------------------------------------------------------
    # 7. BACK NAVIGATION
    # -----------------------------------------------------------------
    st.markdown("---")
    c_back1, c_back2 = st.columns(2)
    with c_back1:
        if st.button("Back to Synthesis", key="b3_back_to_synth"):
            st.session_state['b3_step'] = 3
            st.rerun()
    with c_back2:
        if st.button("Reopen corpus for editing", key="b3_reopen_from_report"):
            with conn.cursor() as cur:
                cur.execute("""
                    UPDATE reviews.corpus_definitions
                    SET corpus_complete = FALSE, completed_at = NULL
                    WHERE corpus_id = %s
                """, (corpus_id,))
                conn.commit()
            st.session_state['b3_step'] = 1
            st.rerun()
