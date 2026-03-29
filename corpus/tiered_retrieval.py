"""
corpus/tiered_retrieval.py - Four-tier retrieval for B3 corpus building.

Papers are classified into 4 tiers based on:
- Whether they're in the selected collection scope
- Whether they're found by keyword search, semantic search, or both

Tier 1: In scope + found by BOTH searches (highest confidence)
Tier 2: In scope + found by ONE search
Tier 3: NOT in scope + found by BOTH searches (scope-expanding)
Tier 4: NOT in scope + found by ONE search (long tail)

After classification, each tier is screened by LLM for relevance.
"""

import logging
from typing import Dict, List, Optional, Set

from corpus.knowledge_map import get_scope_pmids
from rag.llm import LLMClient

logger = logging.getLogger(__name__)


def run_tiered_retrieval(
    conn,
    corpus_manager,
    question: str,
    cluster_ids: List[int],
    corpus_id: Optional[int] = None,
    keyword_query: Optional[str] = None,
    semantic_limit: int = 500,
    keyword_limit: int = 500,
    min_similarity: float = 0.3,
    combine_mode: str = 'union',
) -> Dict[int, List[Dict]]:
    """
    Full four-tier retrieval pipeline.

    Args:
        conn: Database connection
        corpus_manager: CorpusManager instance (for search methods)
        question: Research question text
        cluster_ids: Collection scope (cluster_ids from ops.mesh_clusters)
        corpus_id: If set, suppress papers already in this corpus (Invariant 2)
        keyword_query: Optional separate keyword query (defaults to question)
        semantic_limit: Max results from semantic search
        keyword_limit: Max results from keyword search

    Returns:
        {1: [papers], 2: [papers], 3: [papers], 4: [papers]}
        Each paper dict has: pmid, in_scope, in_keyword, in_semantic,
        kw_score, sem_score, combined_score
    """
    # Step 0: Resolve scope
    scope_pmids = get_scope_pmids(conn, cluster_ids) if cluster_ids else set()
    logger.info(f"Scope: {len(scope_pmids)} papers in {len(cluster_ids)} collections")

    # Step 1: Run searches based on what's requested
    keyword_scores = {}
    if keyword_query:
        keyword_results = corpus_manager.search_keywords(keyword_query)
        for i, pmid in enumerate(keyword_results):
            keyword_scores[pmid] = max(0.1, 1.0 - (i * 0.002))

    semantic_results = {}
    if question:
        semantic_results = corpus_manager.search_semantic(
            question, threshold=min_similarity, limit=semantic_limit
        )
    # semantic_results is {pmid: similarity_score}

    logger.info(
        f"Keyword search: {len(keyword_scores)} results, "
        f"Semantic search: {len(semantic_results)} results"
    )

    # Step 2: Suppress already-included and excluded papers (Invariants 2 & 4)
    suppressed_pmids = set()
    if corpus_id:
        suppressed_pmids = _get_suppressed_pmids(conn, corpus_id)
        logger.info(f"Suppressing {len(suppressed_pmids)} existing/excluded papers")

    # Step 3: Classify into tiers
    if combine_mode == 'intersection' and keyword_scores and semantic_results:
        all_pmids = set(keyword_scores.keys()) & set(semantic_results.keys())
    else:
        all_pmids = set(keyword_scores.keys()) | set(semantic_results.keys())
    all_pmids -= suppressed_pmids

    tiers = {1: [], 2: [], 3: [], 4: []}

    for pmid in all_pmids:
        in_keyword = pmid in keyword_scores
        in_semantic = pmid in semantic_results
        in_scope = pmid in scope_pmids
        in_both = in_keyword and in_semantic

        # Combined relevance score (semantic-weighted)
        kw_score = keyword_scores.get(pmid, 0)
        sem_score = semantic_results.get(pmid, 0)
        combined = (kw_score * 0.3) + (sem_score * 0.7)

        # Scope boost
        if in_scope:
            combined += 0.15

        paper = {
            'pmid': pmid,
            'in_scope': in_scope,
            'in_keyword': in_keyword,
            'in_semantic': in_semantic,
            'kw_score': round(kw_score, 4),
            'sem_score': round(sem_score, 4),
            'combined_score': round(combined, 4),
            'discovery_method': (
                'keyword+semantic' if in_both
                else 'keyword_only' if in_keyword
                else 'semantic_only'
            ),
        }

        if in_scope and in_both:
            tiers[1].append(paper)
        elif in_scope and not in_both:
            tiers[2].append(paper)
        elif not in_scope and in_both:
            tiers[3].append(paper)
        else:
            tiers[4].append(paper)

    # Sort each tier by combined score descending
    for tier_list in tiers.values():
        tier_list.sort(key=lambda p: p['combined_score'], reverse=True)

    for t, papers in tiers.items():
        logger.info(f"Tier {t}: {len(papers)} papers")

    return tiers


def enrich_papers_with_metadata(conn, papers: List[Dict]) -> List[Dict]:
    """Add title, year, journal to paper dicts from pubmed.papers."""
    if not papers:
        return papers

    pmids = [p['pmid'] for p in papers]
    placeholders = ','.join(['%s'] * len(pmids))

    with conn.cursor() as cur:
        cur.execute(f"""
            SELECT pmid, title, year, journal
            FROM pubmed.papers
            WHERE pmid IN ({placeholders})
        """, pmids)
        meta = {r[0]: {'title': r[1], 'year': r[2], 'journal': r[3]}
                for r in cur.fetchall()}

    for p in papers:
        m = meta.get(p['pmid'], {})
        p['title'] = m.get('title', 'Unknown')
        p['year'] = m.get('year')
        p['journal'] = m.get('journal', '')

    return papers


def enrich_papers_with_collections(conn, papers: List[Dict]) -> List[Dict]:
    """Add collection memberships to paper dicts from ops.paper_clusters."""
    if not papers:
        return papers

    pmids = [p['pmid'] for p in papers]
    placeholders = ','.join(['%s'] * len(pmids))

    with conn.cursor() as cur:
        cur.execute(f"""
            SELECT pmid, cluster_id, cluster_label
            FROM ops.paper_clusters
            WHERE pmid IN ({placeholders})
        """, pmids)

        memberships = {}
        for pmid, cid, label in cur.fetchall():
            memberships.setdefault(pmid, []).append({
                'cluster_id': cid, 'label': label
            })

    for p in papers:
        p['collections'] = memberships.get(p['pmid'], [])

    return papers


def screen_tier_llm(
    conn,
    papers: List[Dict],
    question: str,
    provider: str = 'deepseek',
    batch_size: int = 25,
) -> List[Dict]:
    """
    LLM relevance screening for a tier's papers.

    Three-class classification: RELEVANT / MARGINAL / NOT_RELEVANT.
    Papers are screened in batches of batch_size.

    Args:
        conn: Database connection (for fetching abstracts)
        papers: List of paper dicts (must have 'pmid', 'title', 'year')
        question: Research question
        provider: LLM provider for screening
        batch_size: Papers per LLM call

    Returns:
        Same papers list with 'llm_relevance' and 'llm_reason' added.
    """
    import json as _json

    if not papers:
        return papers

    # Fetch abstracts
    pmids = [p['pmid'] for p in papers]
    placeholders = ','.join(['%s'] * len(pmids))
    with conn.cursor() as cur:
        cur.execute(f"""
            SELECT pmid, abstract
            FROM pubmed.papers
            WHERE pmid IN ({placeholders})
        """, pmids)
        abstracts = {r[0]: r[1] or '' for r in cur.fetchall()}

    llm = LLMClient(provider=provider)

    # Process in batches
    for batch_start in range(0, len(papers), batch_size):
        batch = papers[batch_start:batch_start + batch_size]

        # Build screening prompt
        paper_text = []
        for i, p in enumerate(batch):
            abstract = abstracts.get(p['pmid'], '')[:400]
            paper_text.append(
                f"[{i}] PMID:{p['pmid']} | {p.get('year', '?')} | "
                f"{p.get('title', 'Unknown')}\n"
                f"Abstract: {abstract}"
            )

        prompt = (
            f"Research Question: {question}\n\n"
            f"For each paper below, classify its relevance to the research question.\n"
            f"Return a JSON array only. No preamble or explanation outside the JSON.\n\n"
            f"Papers:\n{''.join(paper_text)}\n\n"
            f"For each paper return:\n"
            f'{{"pmid": "...", "relevance": "RELEVANT|MARGINAL|NOT_RELEVANT", '
            f'"reason": "one sentence"}}'
        )

        try:
            response = llm.chat(prompt, temperature=0.1, max_tokens=3000)

            # Parse JSON response
            # Find JSON array in response
            start = response.find('[')
            end = response.rfind(']') + 1
            if start >= 0 and end > start:
                classifications = _json.loads(response[start:end])
            else:
                classifications = []

            # Map back to papers
            class_map = {str(c.get('pmid', '')): c for c in classifications}

            for p in batch:
                c = class_map.get(str(p['pmid']), {})
                p['llm_relevance'] = c.get('relevance', 'NOT_RELEVANT').lower()
                p['llm_reason'] = c.get('reason', '')

        except Exception as e:
            logger.error(f"LLM screening batch failed: {e}")
            for p in batch:
                p['llm_relevance'] = 'marginal'
                p['llm_reason'] = f'Screening error: {e}'

    return papers


def add_papers_to_corpus(
    conn,
    corpus_id: int,
    papers: List[Dict],
    tier: int,
) -> int:
    """
    Insert confirmed papers into reviews.corpus_papers with tier tracking.

    Args:
        conn: Database connection
        corpus_id: Target corpus
        papers: Papers to add (each must have pmid, discovery_method, llm_relevance, in_scope)
        tier: Discovery tier (1-4)

    Returns:
        Number of papers added.
    """
    from corpus.corpus_manager import classify_methodology

    added = 0
    with conn.cursor() as cur:
        # Batch-fetch pub_type for methodology classification
        pmids_to_add = [
            int(p['pmid']) if isinstance(p['pmid'], str) else p['pmid']
            for p in papers
        ]
        cur.execute("""
            SELECT pmid, pub_type FROM pubmed.papers
            WHERE pmid = ANY(%s::text[])
        """, ([str(pm) for pm in pmids_to_add],))
        pub_type_map = {str(r[0]): r[1] for r in cur.fetchall()}

        for p in papers:
            pmid = int(p['pmid']) if isinstance(p['pmid'], str) else p['pmid']
            methodology = classify_methodology(pub_type_map.get(str(pmid)))
            cur.execute("""
                INSERT INTO reviews.corpus_papers
                    (corpus_id, pmid, inclusion_method, discovery_tier,
                     discovery_method, llm_relevance, in_scope, methodology)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (corpus_id, pmid) DO UPDATE
                    SET methodology = EXCLUDED.methodology
            """, (
                corpus_id, pmid, 'tiered_retrieval', tier,
                p.get('discovery_method', 'manual'),
                p.get('llm_relevance'),
                p.get('in_scope', True),
                methodology,
            ))
            added += cur.rowcount

        # Update paper_count
        cur.execute("""
            UPDATE reviews.corpus_definitions
            SET paper_count = (
                SELECT COUNT(*) FROM reviews.corpus_papers
                WHERE corpus_id = %s AND NOT COALESCE(manually_excluded, FALSE)
            ), updated_at = NOW()
            WHERE corpus_id = %s
        """, (corpus_id, corpus_id))

        conn.commit()

    logger.info(f"Added {added} papers to corpus {corpus_id} from tier {tier}")
    return added


def _get_suppressed_pmids(conn, corpus_id: int) -> Set[str]:
    """Get PMIDs that should be suppressed (already included + manually excluded)."""
    with conn.cursor() as cur:
        cur.execute("""
            SELECT pmid::text FROM reviews.corpus_papers
            WHERE corpus_id = %s
        """, (corpus_id,))
        return {r[0] for r in cur.fetchall()}


def get_mesh_coverage(conn, corpus_id: int, cluster_ids: List[int]) -> List[Dict]:
    """
    Estimate MeSH coverage: for each top MeSH term of the selected collections,
    count how many corpus papers carry that term.
    """
    if not cluster_ids:
        return []

    # Get top 20 anchor terms from selected clusters
    with conn.cursor() as cur:
        cur.execute("""
            SELECT terms FROM ops.mesh_clusters
            WHERE cluster_id = ANY(%s)
        """, (cluster_ids,))
        anchor_terms = []
        for row in cur.fetchall():
            if row[0]:
                anchor_terms.extend(row[0][:5])
        anchor_terms = list(set(anchor_terms))[:20]

        if not anchor_terms:
            return []

        # Count corpus papers per anchor term
        placeholders = ','.join(['%s'] * len(anchor_terms))
        cur.execute(f"""
            SELECT m.descriptor, COUNT(DISTINCT cp.pmid) AS n_papers
            FROM pubmed.mesh m
            JOIN reviews.corpus_papers cp
                ON cp.pmid = m.pmid::bigint
            WHERE cp.corpus_id = %s
              AND NOT COALESCE(cp.manually_excluded, FALSE)
              AND m.descriptor IN ({placeholders})
            GROUP BY m.descriptor
            ORDER BY n_papers DESC
        """, [corpus_id] + anchor_terms)

        coverage = []
        term_counts = {r[0]: r[1] for r in cur.fetchall()}
        for term in anchor_terms:
            n = term_counts.get(term, 0)
            level = 'good' if n >= 15 else 'moderate' if n >= 5 else 'thin'
            coverage.append({'term': term, 'count': n, 'level': level})

        coverage.sort(key=lambda x: x['count'], reverse=True)
        return coverage


def run_delta_retrieval(
    conn,
    corpus_manager,
    corpus_id: int,
    question: str,
    cluster_ids: List[int],
    keyword_query: Optional[str] = None,
) -> Dict[int, List[Dict]]:
    """
    Delta retrieval for corpus lifecycle updates.

    Same as run_tiered_retrieval() but restricted to papers that entered
    the database after the corpus's last_updated_at timestamp.

    Args:
        conn: Database connection
        corpus_manager: CorpusManager instance
        corpus_id: The corpus being updated
        question: Research question
        cluster_ids: Collection scope
        keyword_query: Optional keyword query override

    Returns:
        {1: [papers], 2: [papers], 3: [papers], 4: [papers]}
    """
    # Get the cutoff date
    with conn.cursor() as cur:
        cur.execute("""
            SELECT COALESCE(last_updated_at, built_at, created_at)
            FROM reviews.corpus_definitions
            WHERE corpus_id = %s
        """, (corpus_id,))
        row = cur.fetchone()
        if not row or not row[0]:
            logger.warning(f"No timestamp found for corpus {corpus_id}, falling back to full retrieval")
            return run_tiered_retrieval(
                conn, corpus_manager, question, cluster_ids, corpus_id, keyword_query
            )
        cutoff = row[0]

    logger.info(f"Delta retrieval for corpus {corpus_id}, cutoff: {cutoff}")

    # Get PMIDs of papers added after cutoff
    with conn.cursor() as cur:
        cur.execute("""
            SELECT pmid FROM pubmed.papers
            WHERE created_at > %s
        """, (cutoff,))
        delta_pmids = {r[0] for r in cur.fetchall()}

    if not delta_pmids:
        logger.info("No new papers since last update")
        return {1: [], 2: [], 3: [], 4: []}

    logger.info(f"Delta pool: {len(delta_pmids)} papers since {cutoff}")

    # Run standard tiered retrieval
    tiers = run_tiered_retrieval(
        conn=conn,
        corpus_manager=corpus_manager,
        question=question,
        cluster_ids=cluster_ids,
        corpus_id=corpus_id,
        keyword_query=keyword_query,
    )

    # Filter each tier to only include delta papers
    for tier_num in tiers:
        tiers[tier_num] = [
            p for p in tiers[tier_num] if p['pmid'] in delta_pmids
        ]

    for t, papers in tiers.items():
        logger.info(f"Delta Tier {t}: {len(papers)} new papers")

    return tiers
