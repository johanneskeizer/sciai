"""
/rag/pipeline.py - RAG context building

This module provides context building for RAG pipelines.
Each app (SciAI, PA) has its own context builder to avoid hidden coupling.

Usage:
    # For SciAI
    context, sources = build_sciai_context(chunks)

    # For PA
    context, sources = build_pa_context(chunks)

    # Auto-detect (legacy, not recommended)
    context, sources = build_context(chunks)
"""

from __future__ import annotations
from typing import Dict, List, Tuple, Optional
import textwrap

PROMPT_TMPL = textwrap.dedent("""
You are a rigorous scientific assistant analyzing research papers. Each excerpt below is labeled with its PMID (PubMed identifier).

CITATION RULES (MANDATORY):
1. When referencing information from a source, cite it as (PMID: XXXXXXXX)
2. ONLY cite PMIDs that appear in the provided excerpts below
3. NEVER invent, guess, or hallucinate PMID numbers
4. If you cannot find a source for a claim, either do not make the claim or clearly state it comes from general knowledge
5. Every factual statement derived from the excerpts MUST have a citation

Question:
{question}

Research Excerpts (cite using PMID):
{context}

Answer (with PMID citations):
""")


# ============================================================================
# SciAI-specific context building
# ============================================================================

def _fetch_paper_metadata(paper_ids: List[int]) -> Dict[int, dict]:
    """
    Fetch paper metadata from PostgreSQL for citation formatting.

    NOTE: This is SciAI-specific - queries pubmed.* schema.
    """
    if not paper_ids:
        return {}

    # Filter out None values and convert floats to ints
    paper_ids = [int(pid) for pid in paper_ids if pid is not None]
    if not paper_ids:
        return {}

    try:
        # Import from deprecated location (still works via backwards compat)
        from store import db as dbh

        with dbh.connect() as conn:
            with conn.cursor() as cur:
                placeholders = ','.join(['%s'] * len(paper_ids))
                query = f"""
                    SELECT
                        p.paper_id,
                        p.pmid,
                        p.title,
                        p.journal,
                        p.year,
                        p.doi,
                        STRING_AGG(
                            DISTINCT COALESCE(a.last_name || ' ' || a.fore_name, a.full_name, ''),
                            ', '
                        ) as authors
                    FROM pubmed.papers p
                    LEFT JOIN pubmed.authorships au ON au.pmid = p.pmid
                    LEFT JOIN pubmed.authors a ON a.author_id = au.author_id
                    WHERE p.paper_id IN ({placeholders})
                    GROUP BY p.paper_id, p.pmid, p.title, p.journal, p.year, p.doi
                """
                cur.execute(query, paper_ids)

                result = {}
                for row in cur.fetchall():
                    result[row[0]] = {
                        'paper_id': row[0],
                        'pmid': row[1],
                        'title': row[2],
                        'journal': row[3],
                        'year': row[4],
                        'doi': row[5],
                        'authors': row[6] or "Unknown authors"
                    }
                return result
    except Exception as e:
        import traceback
        print(f"ERROR: Could not fetch paper metadata: {e}")
        print(traceback.format_exc())
        return {}


def fetch_paper_metadata_by_pmid(pmids: List[str]) -> Dict[str, dict]:
    """Deprecated: use ui.components.fetch_paper_metadata_as_dict instead."""
    from ui.components import fetch_paper_metadata_as_dict
    return fetch_paper_metadata_as_dict(pmids)


def build_sciai_context(chunks: List[dict], max_chars: int = 15000) -> Tuple[str, List[dict], set]:
    """
    Build context from SciAI paper chunks with PMID-based citation tags.

    Expected chunk properties:
    - paper_id: int (required)
    - chunk_id: int
    - text: str
    - pmid, title, journal, etc. (optional, fetched from DB if missing)

    Returns:
        Tuple of (context_string, sources_list, valid_pmids_set)
    """
    parts = []

    # Extract unique paper_ids
    paper_ids = list(set(int(o.get("paper_id")) for o in chunks if o.get("paper_id")))
    paper_meta = _fetch_paper_metadata(paper_ids)

    papers_used = {}
    valid_pmids = set()

    for idx, o in enumerate(chunks):
        paper_id = int(o.get("paper_id")) if o.get("paper_id") else None

        # Get PMID from metadata or chunk
        pmid = None
        if paper_id and paper_id in paper_meta:
            pmid = paper_meta[paper_id].get('pmid')
        if not pmid:
            pmid = o.get("pmid")

        # Create tag with PMID (not chunk_id!)
        if pmid:
            tag = f"PMID:{pmid}"
            valid_pmids.add(str(pmid))
        else:
            # Fallback for chunks without PMID
            tag = f"Source:{idx+1}"

        txt = (o.get("text") or "").strip()
        similarity = o.get("similarity", o.get("score", 0))

        # Format with clear PMID label
        parts.append(f"--- [{tag}] (relevance: {similarity:.2f}) ---\n{txt}")

        if paper_id and paper_id not in papers_used:
            papers_used[paper_id] = paper_meta.get(paper_id, {
                'paper_id': paper_id,
                'pmid': pmid or "",
                'title': o.get("title", "Unknown title"),
                'journal': o.get("journal", ""),
                'year': None,
                'authors': "Unknown authors"
            })

    ctx = "\n\n".join(parts)
    if len(ctx) > max_chars:
        ctx = ctx[:max_chars] + "\n\n...[truncated]..."

    # Build citation list
    sources = []
    for paper_id, meta in papers_used.items():
        sources.append(_format_citation(meta))

    return ctx, sources, valid_pmids


def _format_citation(meta: dict) -> dict:
    """Format paper metadata into citation dict."""
    authors = meta.get('authors', 'Unknown authors')
    author_list = authors.split(', ')
    if len(author_list) > 3:
        author_str = ', '.join(author_list[:3]) + ' et al.'
    else:
        author_str = authors

    year = meta.get('year') or 'n.d.'
    title = meta.get('title', 'Unknown title')
    journal = meta.get('journal', '')
    pmid = meta.get('pmid', '')
    doi = meta.get('doi', '')

    citation = f"{author_str} ({year}). {title}"
    if journal:
        citation += f". {journal}"
    if pmid:
        citation += f". PMID: {pmid}"
    if doi:
        citation += f". DOI: {doi}"

    return {
        'paper_id': meta.get('paper_id'),
        'pmid': pmid,
        'citation': citation,
        'title': title,
        'authors': authors,
        'year': year,
        'journal': journal,
        'doi': doi
    }


# ============================================================================
# PA-specific context building
# ============================================================================

def build_pa_context(chunks: List[dict], max_chars: int = 12000) -> Tuple[str, List[dict]]:
    """
    Build context from PA document chunks.

    Expected chunk properties:
    - chunk_id: int
    - text: str
    - title: str (optional)
    - source_type: str (optional) - e.g., 'pdf', 'email', 'rss'
    - source_id: str (optional)
    - section: list[str] (optional) - category tags
    - date: date (optional)

    Returns:
        Tuple of (context_string, sources_list)
    """
    parts = []
    sources = []
    seen_sources = set()

    for idx, o in enumerate(chunks):
        # Create tag
        chunk_id = o.get("chunk_id")
        tag = f"C:{chunk_id}" if chunk_id is not None else f"[{idx+1}]"

        txt = (o.get("text") or "").strip()
        title = o.get("title", "")
        source_type = o.get("source_type", "")

        # Format with title or source type if available
        if title:
            parts.append(f"{tag} [{title}] {txt}")
        elif source_type:
            parts.append(f"{tag} ({source_type}) {txt}")
        else:
            parts.append(f"{tag} {txt}")

        # Track unique sources
        source_id = o.get("source_id") or o.get("chunk_id")
        if source_id and source_id not in seen_sources:
            seen_sources.add(source_id)
            sources.append({
                'source_id': source_id,
                'title': title or f"Document {source_id}",
                'source_type': source_type,
                'section': o.get("section", []),
                'date': str(o.get("date", "")) if o.get("date") else None,
            })

    ctx = "\n\n---\n\n".join(parts)
    if len(ctx) > max_chars:
        ctx = ctx[:max_chars] + "\n\n...[truncated]..."

    return ctx, sources


# ============================================================================
# Generic/legacy context building (auto-detect)
# ============================================================================

def build_context(
    chunks: List[dict],
    max_chars: int = 15000,
    app: Optional[str] = None
) -> Tuple[str, List[dict]]:
    """
    Build context from chunks (backwards-compatible wrapper).

    Args:
        chunks: List of chunk dictionaries from Weaviate
        max_chars: Maximum context length
        app: Explicit app name ('sciai' or 'pa'). If None, auto-detects.

    Returns:
        Tuple of (context_string, sources_list)
        Note: For SciAI, use build_sciai_context() directly to get valid_pmids set

    Note:
        Prefer using build_sciai_context() or build_pa_context() directly
        for explicit app-specific behavior.
    """
    if app == "sciai":
        ctx, sources, _valid_pmids = build_sciai_context(chunks, max_chars)
        return ctx, sources
    elif app == "pa":
        return build_pa_context(chunks, max_chars)

    # Auto-detect based on chunk properties (legacy behavior)
    is_sciai = any(o.get("paper_id") for o in chunks)

    if is_sciai:
        ctx, sources, _valid_pmids = build_sciai_context(chunks, max_chars)
        return ctx, sources
    else:
        return build_pa_context(chunks, max_chars)


# ============================================================================
# Citation Validation
# ============================================================================

import re

def validate_citations(llm_response: str, valid_pmids: set) -> dict:
    """
    Validate that all citations in the response are from the provided context.

    Args:
        llm_response: The LLM's response text
        valid_pmids: Set of PMIDs that were provided in the context

    Returns:
        {
            'valid': bool - True if all citations are valid,
            'cited_pmids': set of PMIDs cited in response,
            'invalid_pmids': set of cited PMIDs not in context,
            'uncited_pmids': set of context PMIDs not cited,
            'citation_count': int
        }
    """
    # Extract all PMID citations from response
    # Handles formats: (PMID: 12345678), (PMID:12345678), PMID: 12345678
    pattern = r'PMID:?\s*(\d{7,8})'
    cited = set(re.findall(pattern, llm_response))

    # Normalize valid_pmids to strings
    valid_pmids_str = {str(p) for p in valid_pmids}

    invalid = cited - valid_pmids_str
    uncited = valid_pmids_str - cited

    return {
        'valid': len(invalid) == 0,
        'cited_pmids': cited,
        'invalid_pmids': invalid,
        'uncited_pmids': uncited,
        'citation_count': len(cited)
    }


def process_llm_response(response: str, valid_pmids: set) -> dict:
    """
    Process and validate LLM response for citation integrity.

    Args:
        response: The LLM's response text
        valid_pmids: Set of PMIDs that were provided in the context

    Returns:
        {
            'response': str - The response (possibly with warnings appended),
            'validation': dict - Citation validation results,
            'warning': str or None - Warning message if invalid citations found
        }
    """
    validation = validate_citations(response, valid_pmids)

    warning = None
    if not validation['valid']:
        warning = f"⚠️ **Citation Warning**: The following PMIDs were cited but not found in the provided sources: {validation['invalid_pmids']}"
        print(f"WARNING: Response contains invalid citations: {validation['invalid_pmids']}")

    return {
        'response': response,
        'validation': validation,
        'warning': warning
    }


def make_prompt(question: str, ctx: str) -> str:
    """Format question and context into prompt."""
    return PROMPT_TMPL.format(question=question, context=ctx)
