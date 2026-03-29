"""
AI-Powered Relevance Screening for Corpus Building
====================================================

Screens search result sets (keyword-only, semantic-only) for relevance
to a research question BEFORE papers enter the corpus.

Results are session-transient — stored in Streamlit session state only,
never persisted to the database.
"""

import json
import re
from math import ceil
from typing import Dict, List, Optional, Callable

from rag.llm import LLMClient


SCREENING_BATCH_SIZE = 25


def estimate_screening_cost(n_papers: int) -> Dict[str, float]:
    """Estimate cost for screening a result set.

    Returns dict with n_batches, est_input_tokens, est_output_tokens, est_cost.
    """
    n_batches = ceil(n_papers / SCREENING_BATCH_SIZE)
    est_input_tokens = n_papers * 250
    est_output_tokens = n_papers * 40
    est_cost = (est_input_tokens * 0.14 + est_output_tokens * 0.28) / 1_000_000
    return {
        'n_batches': n_batches,
        'est_input_tokens': est_input_tokens,
        'est_output_tokens': est_output_tokens,
        'est_cost': est_cost,
    }


def _build_screening_prompt(
    batch: List[Dict],
    research_question: str,
) -> str:
    """Build the screening prompt for a batch of papers."""
    paper_blocks = []
    for p in batch:
        abstract = str(p.get('abstract') or '')[:600]
        paper_blocks.append(
            f"---\n"
            f"PMID: {p['pmid']}\n"
            f"Title: {p.get('title', 'N/A')}\n"
            f"Abstract: {abstract}\n"
            f"---"
        )

    return (
        f'Research question: "{research_question}"\n\n'
        f"For each paper below, classify as:\n"
        f'- "relevant": directly addresses the research question; should be included in the corpus\n'
        f'- "marginal": tangentially related — mentions the topic but is not primarily about it, '
        f"or covers a related but different aspect\n"
        f'- "off_topic": not relevant — wrong disease, wrong topic, incidental mention only\n\n'
        f"Also provide a one-sentence reason for your classification.\n\n"
        f"Papers:\n"
        + "\n".join(paper_blocks) +
        f"\n\nRespond as JSON array:\n"
        f'[\n  {{"pmid": 12345678, "verdict": "relevant", "reason": "Directly studies..."}},\n  ...\n]'
    )


def _parse_screening_response(response: str) -> List[Dict]:
    """Parse LLM screening response JSON. Returns list of verdict dicts."""
    # Try to extract JSON array from response
    # Handle markdown code blocks
    cleaned = response.strip()
    if '```' in cleaned:
        match = re.search(r'```(?:json)?\s*\n?(.*?)\n?```', cleaned, re.DOTALL)
        if match:
            cleaned = match.group(1).strip()

    # Find the JSON array
    start = cleaned.find('[')
    end = cleaned.rfind(']')
    if start >= 0 and end > start:
        cleaned = cleaned[start:end + 1]

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, list):
            results = []
            for item in parsed:
                if isinstance(item, dict) and 'pmid' in item:
                    verdict = item.get('verdict', 'unscreened')
                    if verdict not in ('relevant', 'marginal', 'off_topic'):
                        verdict = 'unscreened'
                    results.append({
                        'pmid': item['pmid'],
                        'verdict': verdict,
                        'reason': item.get('reason', ''),
                    })
            return results
    except (json.JSONDecodeError, TypeError):
        pass

    return []


def screen_result_set(
    papers: List[Dict],
    research_question: str,
    llm_client: LLMClient,
    progress_callback: Optional[Callable] = None,
) -> Dict[int, Dict]:
    """Screen a set of papers for relevance.

    Args:
        papers: List of dicts with keys: pmid, title, abstract
        research_question: The research question for relevance assessment
        llm_client: LLM client instance
        progress_callback: Optional callable(progress_float, status_text)

    Returns:
        Dict mapping pmid (int) -> {"verdict": str, "reason": str}
        Verdicts: "relevant", "marginal", "off_topic", "unscreened"
    """
    results = {}
    batches = [
        papers[i:i + SCREENING_BATCH_SIZE]
        for i in range(0, len(papers), SCREENING_BATCH_SIZE)
    ]

    for batch_idx, batch in enumerate(batches):
        if progress_callback:
            progress_callback(
                batch_idx / len(batches),
                f"Screening batch {batch_idx + 1}/{len(batches)}"
            )

        prompt = (
            "You are a research paper relevance screener. "
            "Respond ONLY with a JSON array.\n\n"
            + _build_screening_prompt(batch, research_question)
        )

        try:
            response = llm_client.chat(
                prompt, temperature=0.1, max_tokens=SCREENING_BATCH_SIZE * 60
            )
            verdicts = _parse_screening_response(response)
            for v in verdicts:
                pmid = v['pmid']
                if isinstance(pmid, str):
                    try:
                        pmid = int(pmid)
                    except ValueError:
                        pass
                results[pmid] = {
                    'verdict': v['verdict'],
                    'reason': v['reason'],
                }
        except Exception as e:
            for paper in batch:
                pmid = paper['pmid']
                if isinstance(pmid, str):
                    try:
                        pmid = int(pmid)
                    except ValueError:
                        pass
                results[pmid] = {
                    'verdict': 'unscreened',
                    'reason': f'Screening failed: {str(e)[:100]}',
                }

    if progress_callback:
        progress_callback(1.0, "Screening complete")

    return results
