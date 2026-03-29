"""
reviews/batch_synthesis.py - Batching algorithm, per-batch synthesis,
meta-synthesis, and report assembly for B3 systematic reviews.

Key design decisions (from spec):
- Small corpus (<70 papers): 2 batches (reviews + primary), no meta-synthesis
- Large corpus (>=70): method split → topical split by cluster → size balance
- Batch size: default 50, hard cap 60, merge <12
- Citation enforcement: validate_citations() + citation fill if >20% uncited
"""

import json
import logging
import re
from collections import defaultdict
from typing import Dict, List, Optional

from rag.llm import LLMClient
from rag.pipeline import validate_citations

logger = logging.getLogger(__name__)

SMALL_CORPUS_THRESHOLD = 70
DEFAULT_BATCH_SIZE = 50
HARD_CAP_BATCH_SIZE = 60
MIN_BATCH_SIZE = 12


# =============================================================================
# Batching Algorithm
# =============================================================================

def propose_batches(conn, corpus_id: int, max_batch: int = DEFAULT_BATCH_SIZE) -> List[Dict]:
    """
    Propose synthesis batches for a corpus.

    Small corpus (<70 papers): 2 batches (reviews + primary).
    Large corpus (>=70): method split → topical split → size balance.

    Returns list of batch dicts:
        {batch_label, batch_method, batch_cluster_id, pmids}
    """
    # Load extracted papers with their pub_type and cluster membership
    papers = _load_extracted_papers(conn, corpus_id)

    if not papers:
        logger.warning(f"No extracted papers for corpus {corpus_id}")
        return []

    # Classify into review vs primary
    reviews = [p for p in papers if _is_review(p)]
    primary = [p for p in papers if not _is_review(p)]

    total = len(papers)
    logger.info(
        f"Corpus {corpus_id}: {total} papers "
        f"({len(reviews)} reviews, {len(primary)} primary)"
    )

    # Small corpus fast path
    if total < SMALL_CORPUS_THRESHOLD:
        batches = []
        if reviews:
            batches.append({
                'batch_label': 'Reviews',
                'batch_method': 'review',
                'batch_cluster_id': None,
                'pmids': [p['pmid'] for p in reviews],
            })
        if primary:
            batches.append({
                'batch_label': 'Primary Research',
                'batch_method': 'primary',
                'batch_cluster_id': None,
                'pmids': [p['pmid'] for p in primary],
            })
        return batches

    # Large corpus: method split → topical split → size balance
    batches = []

    if reviews:
        batches.extend(_topical_split(reviews, 'review', max_batch))
    if primary:
        batches.extend(_topical_split(primary, 'primary', max_batch))

    # Size balancing
    batches = _balance_batches(batches, max_batch)

    return batches


def _topical_split(papers: List[Dict], method: str, max_batch: int) -> List[Dict]:
    """Split papers by primary cluster membership."""
    cluster_groups = defaultdict(list)
    for paper in papers:
        primary_cluster = paper.get('primary_cluster_id', 'unassigned')
        cluster_groups[primary_cluster].append(paper)

    batches = []
    for cid, group in cluster_groups.items():
        cluster_label = group[0].get('cluster_label', f'Cluster {cid}') if group else str(cid)
        label = f"{method.title()}: {cluster_label}"

        if len(group) <= max_batch:
            batches.append({
                'batch_label': label,
                'batch_method': method,
                'batch_cluster_id': cid if cid != 'unassigned' else None,
                'pmids': [p['pmid'] for p in group],
            })
        else:
            # Subdivide by year
            batches.extend(_subdivide_by_year(group, method, cid, cluster_label, max_batch))

    return batches


def _subdivide_by_year(
    papers: List[Dict], method: str, cluster_id, cluster_label: str, max_batch: int
) -> List[Dict]:
    """Subdivide a large group by year ranges."""
    papers_sorted = sorted(papers, key=lambda p: p.get('year', 0))
    batches = []

    for i in range(0, len(papers_sorted), max_batch):
        chunk = papers_sorted[i:i + max_batch]
        year_range = f"{chunk[0].get('year', '?')}-{chunk[-1].get('year', '?')}"
        batches.append({
            'batch_label': f"{method.title()}: {cluster_label} ({year_range})",
            'batch_method': method,
            'batch_cluster_id': cluster_id if cluster_id != 'unassigned' else None,
            'pmids': [p['pmid'] for p in chunk],
        })

    return batches


def _balance_batches(batches: List[Dict], max_batch: int) -> List[Dict]:
    """
    Balance batch sizes:
    - Split batches > HARD_CAP_BATCH_SIZE
    - Merge batches < MIN_BATCH_SIZE with most similar
    """
    # Split oversized
    result = []
    for batch in batches:
        if len(batch['pmids']) > HARD_CAP_BATCH_SIZE:
            mid = len(batch['pmids']) // 2
            result.append({
                **batch,
                'batch_label': batch['batch_label'] + ' (part 1)',
                'pmids': batch['pmids'][:mid],
            })
            result.append({
                **batch,
                'batch_label': batch['batch_label'] + ' (part 2)',
                'pmids': batch['pmids'][mid:],
            })
        else:
            result.append(batch)

    # Merge undersized (same method only)
    final = []
    small_by_method = defaultdict(list)
    for batch in result:
        if len(batch['pmids']) < MIN_BATCH_SIZE:
            small_by_method[batch['batch_method']].append(batch)
        else:
            final.append(batch)

    for method, small_batches in small_by_method.items():
        if not small_batches:
            continue
        # Merge all small batches of same method into one
        merged_pmids = []
        merged_labels = []
        for b in small_batches:
            merged_pmids.extend(b['pmids'])
            merged_labels.append(b['batch_label'])
        final.append({
            'batch_label': f"{method.title()}: Mixed ({len(merged_pmids)} papers)",
            'batch_method': method,
            'batch_cluster_id': None,
            'pmids': merged_pmids,
        })

    return final


def _load_extracted_papers(conn, corpus_id: int) -> List[Dict]:
    """Load extracted papers with metadata and cluster membership."""
    with conn.cursor() as cur:
        cur.execute("""
            SELECT
                e.pmid, e.title, e.year, e.extraction,
                p.pub_type,
                pc.cluster_id, pc.cluster_label
            FROM reviews.extractions e
            JOIN pubmed.papers p ON p.pmid = e.pmid::text
            LEFT JOIN LATERAL (
                SELECT cluster_id, cluster_label
                FROM ops.paper_clusters opc
                WHERE opc.pmid = e.pmid::text
                ORDER BY opc.term_overlap DESC
                LIMIT 1
            ) pc ON true
            WHERE e.corpus_id = %s
        """, (corpus_id,))

        papers = []
        for row in cur.fetchall():
            papers.append({
                'pmid': row[0],
                'title': row[1],
                'year': row[2],
                'extraction': row[3],
                'pub_type': row[4],
                'primary_cluster_id': row[5],
                'cluster_label': row[6] or 'Unassigned',
            })

        return papers


def _is_review(paper: Dict) -> bool:
    """Check if a paper is a review based on pub_type."""
    pub_types = paper.get('pub_type') or []
    if isinstance(pub_types, str):
        pub_types = [pub_types]
    review_types = {'Review', 'Systematic Review', 'Meta-Analysis', 'Guideline',
                    'Practice Guideline', 'Consensus Development Conference'}
    return bool(set(pub_types) & review_types)


# =============================================================================
# Per-Batch Synthesis
# =============================================================================

def run_batch_synthesis(
    conn,
    corpus_id: int,
    batch: Dict,
    question: str,
    provider: str = 'anthropic',
) -> int:
    """
    Run synthesis on a single batch. Stores result in reviews.batch_syntheses.

    Returns synthesis_id.
    """
    pmids = batch['pmids']
    method = batch['batch_method']
    label = batch['batch_label']

    # Load extractions for this batch
    placeholders = ','.join(['%s'] * len(pmids))
    with conn.cursor() as cur:
        cur.execute(f"""
            SELECT pmid, title, year, extraction
            FROM reviews.extractions
            WHERE corpus_id = %s AND pmid IN ({placeholders})
        """, [corpus_id] + pmids)
        extractions = cur.fetchall()

    if not extractions:
        logger.warning(f"No extractions found for batch '{label}'")
        return -1

    # Build extraction text
    extraction_text = []
    paper_pmids = set()
    for pmid, title, year, extraction_data in extractions:
        paper_pmids.add(str(pmid))
        ext_str = _format_extraction(extraction_data)
        extraction_text.append(
            f"--- PMID:{pmid} | {title} | {year} ---\n{ext_str}"
        )

    # Build prompt based on method type
    if method == 'review':
        prompt = _build_review_synthesis_prompt(
            question, label, len(pmids), '\n\n'.join(extraction_text)
        )
    else:
        prompt = _build_primary_synthesis_prompt(
            question, label, len(pmids), '\n\n'.join(extraction_text)
        )

    # Run LLM
    llm = LLMClient(provider=provider)
    synthesis_text = llm.chat(prompt, temperature=0.3, max_tokens=6000)

    # Validate citations
    validation = validate_citations(synthesis_text, paper_pmids)
    uncited = list(validation.get('uncited_pmids', set()))

    # Citation fill if >20% uncited
    if len(uncited) > len(pmids) * 0.2:
        logger.info(
            f"Batch '{label}': {len(uncited)} uncited PMIDs (>20%), "
            f"running citation fill"
        )
        synthesis_text = _run_citation_fill(
            llm, synthesis_text, uncited, extractions
        )
        # Re-validate
        validation = validate_citations(synthesis_text, paper_pmids)
        uncited = list(validation.get('uncited_pmids', set()))

    # Store in DB
    uncited_bigints = [int(p) for p in uncited] if uncited else None
    with conn.cursor() as cur:
        cur.execute("""
            INSERT INTO reviews.batch_syntheses
                (corpus_id, batch_label, batch_method, batch_cluster_id,
                 pmids, synthesis_text, uncited_pmids, llm_provider, llm_model)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING synthesis_id
        """, (
            corpus_id, label, method, batch.get('batch_cluster_id'),
            pmids, synthesis_text, uncited_bigints,
            provider, llm.model if hasattr(llm, 'model') else None,
        ))
        synthesis_id = cur.fetchone()[0]
        conn.commit()

    logger.info(
        f"Batch synthesis saved: '{label}' (ID: {synthesis_id}, "
        f"{len(pmids)} papers, {len(uncited)} uncited)"
    )
    return synthesis_id


def _format_extraction(extraction_data) -> str:
    """Format JSONB extraction data as readable text."""
    if not extraction_data:
        return "(no extraction data)"
    if isinstance(extraction_data, str):
        try:
            extraction_data = json.loads(extraction_data)
        except json.JSONDecodeError:
            return extraction_data

    lines = []
    for key, value in extraction_data.items():
        if value is None or value == '' or value == []:
            continue
        if isinstance(value, list):
            value = ', '.join(str(v) for v in value)
        lines.append(f"{key}: {value}")
    return '\n'.join(lines)


def _build_review_synthesis_prompt(question, label, n_papers, extractions_text):
    return (
        f"You are synthesizing {n_papers} review papers on {label} "
        f"in Parkinson's disease.\n\n"
        f"Research question: {question}\n\n"
        f"Extractions:\n{extractions_text}\n\n"
        f"Produce a synthesis covering:\n"
        f"1. What do these reviews collectively say is known (consensus)?\n"
        f"   Cite every claim with [PMID:XXXXXXXX].\n"
        f"2. What is contested across reviews? Cite both sides.\n"
        f"3. What gaps are explicitly identified? Quote the gap and cite [PMID].\n"
        f"4. How has the field's understanding evolved over the time span?\n"
        f"5. What primary research questions do these reviews point to?\n\n"
        f"You MUST reference every PMID at least once.\n"
        f"Every factual claim requires a citation."
    )


def _build_primary_synthesis_prompt(question, label, n_papers, extractions_text):
    return (
        f"You are synthesizing {n_papers} primary research papers on {label} "
        f"in Parkinson's disease.\n\n"
        f"Research question: {question}\n\n"
        f"Extractions:\n{extractions_text}\n\n"
        f"Produce a synthesis covering:\n"
        f"1. What findings are consistent across studies? Cite all supporting PMIDs.\n"
        f"2. What contradictions exist? Cite both sides with [PMID].\n"
        f"3. What methodological limitations recur?\n"
        f"4. What sample sizes and populations are represented?\n"
        f"5. What null results exist? (These are important — cite them.)\n\n"
        f"You MUST reference every PMID at least once."
    )


def _run_citation_fill(llm, synthesis_text, uncited_pmids, extractions):
    """Run a citation fill pass to integrate uncited PMIDs."""
    uncited_info = []
    for pmid, title, year, extraction in extractions:
        if str(pmid) in uncited_pmids:
            uncited_info.append(f"PMID:{pmid} ({year}): {title}")

    prompt = (
        f"The following synthesis text has {len(uncited_pmids)} papers that were "
        f"not cited. Please integrate each uncited paper into the appropriate section "
        f"of the synthesis. Add [PMID:XXXXXXXX] citations for each.\n\n"
        f"Uncited papers:\n" + '\n'.join(uncited_info) + "\n\n"
        f"Current synthesis:\n{synthesis_text}\n\n"
        f"Return the updated synthesis with all papers cited."
    )
    return llm.chat(prompt, temperature=0.3, max_tokens=6000)


# =============================================================================
# Meta-Synthesis
# =============================================================================

def run_meta_synthesis(
    conn,
    corpus_id: int,
    question: str,
    question_id: Optional[int] = None,
    provider: str = 'anthropic',
) -> int:
    """
    Run meta-synthesis across all batch syntheses for a corpus.
    Skip if corpus < 70 papers.

    Returns meta_id.
    """
    # Check corpus size
    with conn.cursor() as cur:
        cur.execute("""
            SELECT COUNT(*) FROM reviews.corpus_papers
            WHERE corpus_id = %s AND NOT COALESCE(manually_excluded, FALSE)
        """, (corpus_id,))
        n_papers = cur.fetchone()[0]

    if n_papers < SMALL_CORPUS_THRESHOLD:
        logger.info(
            f"Corpus {corpus_id} has {n_papers} papers (<{SMALL_CORPUS_THRESHOLD}), "
            f"skipping meta-synthesis"
        )
        # Store batch syntheses directly as the meta result
        return _store_direct_meta(conn, corpus_id, question_id)

    # Load batch syntheses
    with conn.cursor() as cur:
        cur.execute("""
            SELECT synthesis_id, batch_label, batch_method, pmids, synthesis_text
            FROM reviews.batch_syntheses
            WHERE corpus_id = %s
            ORDER BY synthesis_id
        """, (corpus_id,))
        batches = cur.fetchall()

    if not batches:
        logger.warning(f"No batch syntheses found for corpus {corpus_id}")
        return -1

    # Build meta-synthesis prompt
    batch_text = []
    synthesis_ids = []
    total_papers = 0
    for sid, label, method, pmids, text in batches:
        synthesis_ids.append(sid)
        total_papers += len(pmids)
        batch_text.append(
            f"{'='*60}\n"
            f"BATCH: {label} ({len(pmids)} papers, {method})\n"
            f"{'='*60}\n"
            f"{text}"
        )

    prompt = (
        f"You are producing the final synthesis for a systematic review "
        f"on Parkinson's disease.\n\n"
        f"RESEARCH QUESTION: {question}\n\n"
        f"CORPUS: {total_papers} papers in {len(batches)} batches.\n\n"
        + '\n\n'.join(batch_text) + "\n\n"
        f"Produce a meta-synthesis that:\n\n"
        f"1. CONVERGENCE: Findings consistent across multiple batches.\n"
        f"   Strongest findings = confirmed in both review AND primary batches.\n\n"
        f"2. CONTRADICTIONS: Where batches disagree.\n"
        f"   For each contradiction: identify the specific batches, conflicting "
        f"claims, and possible explanations.\n\n"
        f"3. CROSS-CUTTING GAPS: What is NOT addressed by any batch?\n"
        f"   What falls between batch boundaries?\n"
        f"   Gaps identified in review batches that are also absent from primary "
        f"research batches are the most important findings.\n\n"
        f"4. EVIDENCE WEIGHT: Rank findings by strength:\n"
        f"   - Strongest: confirmed in reviews AND primary research, multiple batches\n"
        f"   - Strong: confirmed in multiple primary research batches\n"
        f"   - Moderate: reported in reviews but limited primary evidence\n"
        f"   - Weak: single batch, few papers\n\n"
        f"5. NARRATIVE SYNTHESIS: A coherent synthesis (target: 5-10 pages) that "
        f"answers the research question using batch outputs as evidence.\n"
        f"   This is NOT a summary of each batch — it is a structured argument.\n"
        f"   Every claim must cite [PMID:XXXXXXXX] from the original papers."
    )

    llm = LLMClient(provider=provider)
    synthesis_text = llm.chat(prompt, temperature=0.3, max_tokens=8000)

    # Store
    with conn.cursor() as cur:
        cur.execute("""
            INSERT INTO reviews.meta_syntheses
                (corpus_id, question_id, batch_synthesis_ids,
                 synthesis_text, llm_provider, llm_model)
            VALUES (%s, %s, %s, %s, %s, %s)
            RETURNING meta_id
        """, (
            corpus_id, question_id, synthesis_ids,
            synthesis_text, provider,
            llm.model if hasattr(llm, 'model') else None,
        ))
        meta_id = cur.fetchone()[0]
        conn.commit()

    logger.info(f"Meta-synthesis saved (ID: {meta_id})")
    return meta_id


def _store_direct_meta(conn, corpus_id, question_id):
    """For small corpora: store batch syntheses concatenated as meta result."""
    with conn.cursor() as cur:
        cur.execute("""
            SELECT synthesis_id, batch_label, synthesis_text
            FROM reviews.batch_syntheses
            WHERE corpus_id = %s ORDER BY synthesis_id
        """, (corpus_id,))
        batches = cur.fetchall()

        if not batches:
            return -1

        combined = '\n\n'.join(
            f"## {label}\n\n{text}" for _, label, text in batches
        )
        synthesis_ids = [r[0] for r in batches]

        cur.execute("""
            INSERT INTO reviews.meta_syntheses
                (corpus_id, question_id, batch_synthesis_ids,
                 synthesis_text, llm_provider)
            VALUES (%s, %s, %s, %s, %s)
            RETURNING meta_id
        """, (corpus_id, question_id, synthesis_ids, combined, 'direct'))
        meta_id = cur.fetchone()[0]
        conn.commit()

    return meta_id


# =============================================================================
# Report Assembly
# =============================================================================

def assemble_report(conn, corpus_id: int, question: str) -> str:
    """
    Assemble the final Markdown report from meta-synthesis + batch data.

    Report structure (from spec Section 8.3):
    1. Executive Summary
    2. Methodology
    3. Narrative Synthesis
    4. Evidence Tables
    5. Findings by Direction
    6. Batch Summaries
    7. Bibliography
    Annex A: Detailed Extractions
    Annex B: Schema Documentation
    """
    # Load meta-synthesis
    with conn.cursor() as cur:
        cur.execute("""
            SELECT synthesis_text, created_at
            FROM reviews.meta_syntheses
            WHERE corpus_id = %s
            ORDER BY created_at DESC LIMIT 1
        """, (corpus_id,))
        meta = cur.fetchone()

        # Load corpus info
        cur.execute("""
            SELECT name, research_question, cluster_ids,
                   built_at, last_updated_at, paper_count
            FROM reviews.corpus_definitions
            WHERE corpus_id = %s
        """, (corpus_id,))
        corpus = cur.fetchone()

        # Load batch syntheses
        cur.execute("""
            SELECT batch_label, batch_method, pmids, synthesis_text, uncited_pmids
            FROM reviews.batch_syntheses
            WHERE corpus_id = %s ORDER BY synthesis_id
        """, (corpus_id,))
        batches = cur.fetchall()

        # Load tier stats
        cur.execute("""
            SELECT discovery_tier, COUNT(*)
            FROM reviews.corpus_papers
            WHERE corpus_id = %s AND NOT COALESCE(manually_excluded, FALSE)
            GROUP BY discovery_tier ORDER BY discovery_tier
        """, (corpus_id,))
        tier_stats = cur.fetchall()

        # Count reviews vs primary
        cur.execute("""
            SELECT
                COUNT(CASE WHEN p.pub_type && ARRAY['Review','Systematic Review','Meta-Analysis']
                           THEN 1 END) AS reviews,
                COUNT(CASE WHEN NOT (p.pub_type && ARRAY['Review','Systematic Review','Meta-Analysis'])
                           THEN 1 END) AS primary
            FROM reviews.corpus_papers cp
            JOIN pubmed.papers p ON p.pmid = cp.pmid::text
            WHERE cp.corpus_id = %s AND NOT COALESCE(cp.manually_excluded, FALSE)
        """, (corpus_id,))
        type_counts = cur.fetchone()

        # Load extraction PMIDs for bibliography
        cur.execute("""
            SELECT DISTINCT e.pmid, e.title, e.year, p.journal, p.pub_type
            FROM reviews.extractions e
            JOIN pubmed.papers p ON p.pmid = e.pmid::text
            WHERE e.corpus_id = %s
            ORDER BY e.year DESC, e.pmid
        """, (corpus_id,))
        all_papers = cur.fetchall()

        # Get database harvest date
        cur.execute("SELECT MAX(created_at) FROM pubmed.papers")
        harvest_date = cur.fetchone()[0]

    # Build report sections
    corpus_name = corpus[0] if corpus else 'Unknown'
    rq = corpus[1] if corpus else question
    built_at = corpus[3] if corpus else None
    updated_at = corpus[4] if corpus else None
    n_papers = corpus[5] if corpus else 0
    n_reviews = type_counts[0] if type_counts else 0
    n_primary = type_counts[1] if type_counts else 0
    meta_text = meta[0] if meta else '(No meta-synthesis available)'

    tier_str = ', '.join(
        f"Tier {t}: {c}" for t, c in tier_stats if t
    ) if tier_stats else 'N/A'

    report = f"""# Systematic Review: {rq}

## 1. Executive Summary

{_extract_executive_summary(meta_text)}

## 2. Methodology

- **Knowledge Map scope**: {corpus.get(2) if corpus else 'N/A'} (collection IDs)
- **Corpus**: {n_papers} papers, human-curated
- **Discovery**: {tier_str}
- **Extraction**: {n_reviews} reviews + {n_primary} primary papers
- **Synthesis**: {len(batches)} batches, {'meta-synthesized' if n_papers >= SMALL_CORPUS_THRESHOLD else 'direct synthesis'}
- **Corpus built**: {built_at.strftime('%Y-%m-%d') if built_at else 'N/A'}
- **Last updated**: {updated_at.strftime('%Y-%m-%d') if updated_at else 'N/A'}
- **Literature search**: Papers available in SciAI database as of {updated_at.strftime('%Y-%m-%d') if updated_at else 'N/A'}.
  Database harvest coverage through approximately {harvest_date.strftime('%Y-%m-%d') if harvest_date else 'unknown'}.
  Papers published after this date are not included.

## 3. Narrative Synthesis

{meta_text}

## 4. Evidence Tables

*(Evidence tables are extracted from the narrative synthesis above. For structured convergence/contradiction/gap tables, see individual batch summaries below.)*

## 5. Findings by Direction

{_findings_by_direction(conn, corpus_id)}

## 6. Batch Summaries

"""
    for label, method, pmids, synth_text, uncited in batches:
        n_uncited = len(uncited) if uncited else 0
        report += f"""### {label}
- Method: {method} | Papers: {len(pmids)} | Uncited: {n_uncited}

{synth_text}

---

"""

    # Bibliography
    report += "## 7. Bibliography\n\n"
    for pmid, title, year, journal, pub_type in all_papers:
        pub_type_str = ', '.join(pub_type) if pub_type else ''
        report += (
            f"- **PMID:{pmid}** ({year}) {title}. *{journal or ''}*"
            f"{' [' + pub_type_str + ']' if pub_type_str else ''} "
            f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/\n"
        )

    # Annex A placeholder
    report += "\n## Annex A: Detailed Extractions\n\n"
    report += "*(Full extraction table omitted for brevity. Available via the SciAI interface.)*\n"

    # Annex B placeholder
    report += "\n## Annex B: Schema Documentation\n\n"
    report += "*(Field definitions used for this corpus available via the SciAI schema editor.)*\n"

    # Store report in meta_syntheses
    with conn.cursor() as cur:
        cur.execute("""
            UPDATE reviews.meta_syntheses
            SET report_markdown = %s
            WHERE corpus_id = %s
            AND meta_id = (
                SELECT meta_id FROM reviews.meta_syntheses
                WHERE corpus_id = %s ORDER BY created_at DESC LIMIT 1
            )
        """, (report, corpus_id, corpus_id))
        conn.commit()

    return report


def _extract_executive_summary(meta_text: str) -> str:
    """Extract first ~500 words from meta-synthesis as executive summary."""
    paragraphs = meta_text.split('\n\n')
    summary = []
    word_count = 0
    for para in paragraphs:
        words = para.split()
        if word_count + len(words) > 500:
            break
        summary.append(para)
        word_count += len(words)
    return '\n\n'.join(summary) if summary else meta_text[:2000]


def _findings_by_direction(conn, corpus_id: int) -> str:
    """Generate findings by direction summary from extractions."""
    with conn.cursor() as cur:
        cur.execute("""
            SELECT extraction->>'finding_direction' AS direction, COUNT(*)
            FROM reviews.extractions
            WHERE corpus_id = %s
              AND extraction->>'finding_direction' IS NOT NULL
            GROUP BY direction
            ORDER BY COUNT(*) DESC
        """, (corpus_id,))
        rows = cur.fetchall()

    if not rows:
        return "*(No finding_direction data available in extractions.)*"

    lines = []
    for direction, count in rows:
        lines.append(f"- **{direction}**: {count} papers")
    return '\n'.join(lines)


# =============================================================================
# Corpus Lifecycle: Delta Update Support
# =============================================================================

def get_affected_batches(conn, corpus_id: int, new_pmids: List[int]) -> List[Dict]:
    """
    Identify which existing batches are affected by new papers.

    A batch is affected if any new paper would be assigned to it
    based on cluster membership.
    """
    if not new_pmids:
        return []

    # Get existing batches
    with conn.cursor() as cur:
        cur.execute("""
            SELECT synthesis_id, batch_label, batch_method,
                   batch_cluster_id, pmids
            FROM reviews.batch_syntheses
            WHERE corpus_id = %s
        """, (corpus_id,))
        existing_batches = [
            {
                'synthesis_id': r[0],
                'batch_label': r[1],
                'batch_method': r[2],
                'batch_cluster_id': r[3],
                'pmids': r[4],
            }
            for r in cur.fetchall()
        ]

    if not existing_batches:
        return []

    # Get primary cluster for each new paper
    placeholders = ','.join(['%s'] * len(new_pmids))
    with conn.cursor() as cur:
        cur.execute(f"""
            SELECT pmid, cluster_id
            FROM ops.paper_clusters
            WHERE pmid IN ({placeholders})
            ORDER BY term_overlap DESC
        """, [str(p) for p in new_pmids])

        paper_clusters = {}
        for pmid, cid in cur.fetchall():
            if pmid not in paper_clusters:
                paper_clusters[pmid] = cid

    # Match new papers to batches
    affected_ids = set()
    unmatched = []
    for pmid in new_pmids:
        cid = paper_clusters.get(str(pmid))
        matched = False
        for batch in existing_batches:
            if batch['batch_cluster_id'] == cid:
                affected_ids.add(batch['synthesis_id'])
                matched = True
                break
        if not matched:
            unmatched.append(pmid)

    affected = [b for b in existing_batches if b['synthesis_id'] in affected_ids]

    if unmatched:
        logger.info(
            f"{len(unmatched)} new papers don't match existing batches "
            f"(will need new batch if >= {MIN_BATCH_SIZE})"
        )

    return affected


def resynthesize_affected(
    conn, corpus_id: int, affected_batch_ids: List[int],
    question: str, provider: str = 'anthropic',
):
    """
    Re-run synthesis for affected batches after a delta update.

    Deletes old synthesis rows and creates new ones with updated paper lists.
    Then re-runs meta-synthesis.
    """
    for sid in affected_batch_ids:
        with conn.cursor() as cur:
            # Get the batch info
            cur.execute("""
                SELECT batch_label, batch_method, batch_cluster_id
                FROM reviews.batch_syntheses
                WHERE synthesis_id = %s
            """, (sid,))
            batch_info = cur.fetchone()
            if not batch_info:
                continue

            label, method, cluster_id = batch_info

            # Get all current corpus papers for this cluster
            if cluster_id:
                cur.execute("""
                    SELECT cp.pmid
                    FROM reviews.corpus_papers cp
                    JOIN ops.paper_clusters pc ON pc.pmid = cp.pmid::text
                    WHERE cp.corpus_id = %s
                      AND NOT COALESCE(cp.manually_excluded, FALSE)
                      AND pc.cluster_id = %s
                """, (corpus_id, cluster_id))
            else:
                cur.execute("""
                    SELECT cp.pmid
                    FROM reviews.corpus_papers cp
                    WHERE cp.corpus_id = %s
                      AND NOT COALESCE(cp.manually_excluded, FALSE)
                """, (corpus_id,))

            updated_pmids = [r[0] for r in cur.fetchall()]

            # Delete old synthesis
            cur.execute(
                "DELETE FROM reviews.batch_syntheses WHERE synthesis_id = %s",
                (sid,),
            )
            conn.commit()

        # Re-run synthesis with updated paper list
        batch = {
            'batch_label': label,
            'batch_method': method,
            'batch_cluster_id': cluster_id,
            'pmids': updated_pmids,
        }
        run_batch_synthesis(conn, corpus_id, batch, question, provider)

    # Re-run meta-synthesis
    run_meta_synthesis(conn, corpus_id, question, provider=provider)
