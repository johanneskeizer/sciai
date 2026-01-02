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
You are a concious and critical scientific assistant. Use all the knowledge you can
gather from the LLM which you are querying but connect this
with the context provided below from a collection of scientific papers with chunk tags like [C:{{chunk_id}}].
If unsure, say so. If you find contradictions, name them.

Question:
{question}

Context:
{context}

Answer (with citations):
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


def build_sciai_context(chunks: List[dict], max_chars: int = 15000) -> Tuple[str, List[dict]]:
    """
    Build context from SciAI paper chunks.

    Expected chunk properties:
    - paper_id: int (required)
    - chunk_id: int
    - text: str
    - pmid, title, journal, etc. (optional, fetched from DB if missing)

    Returns:
        Tuple of (context_string, sources_list)
    """
    parts = []

    # Extract unique paper_ids
    paper_ids = list(set(int(o.get("paper_id")) for o in chunks if o.get("paper_id")))
    paper_meta = _fetch_paper_metadata(paper_ids)

    papers_used = {}
    for idx, o in enumerate(chunks):
        paper_id = int(o.get("paper_id")) if o.get("paper_id") else None

        # Create tag
        chunk_id = o.get("chunk_id")
        tag = f"C:{chunk_id}" if chunk_id is not None else f"[{idx+1}]"

        txt = (o.get("text") or "").strip()
        parts.append(f"[{tag}] {txt}")

        if paper_id and paper_id not in papers_used:
            papers_used[paper_id] = paper_meta.get(paper_id, {
                'paper_id': paper_id,
                'pmid': o.get("pmid", ""),
                'title': o.get("title", "Unknown title"),
                'journal': o.get("journal", ""),
                'year': None,
                'authors': "Unknown authors"
            })

    ctx = "\n\n---\n\n".join(parts)
    if len(ctx) > max_chars:
        ctx = ctx[:max_chars] + "\n\n...[truncated]..."

    # Build citation list
    sources = []
    for paper_id, meta in papers_used.items():
        sources.append(_format_citation(meta))

    return ctx, sources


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
    Build context from chunks.

    Args:
        chunks: List of chunk dictionaries from Weaviate
        max_chars: Maximum context length
        app: Explicit app name ('sciai' or 'pa'). If None, auto-detects.

    Returns:
        Tuple of (context_string, sources_list)

    Note:
        Prefer using build_sciai_context() or build_pa_context() directly
        for explicit app-specific behavior.
    """
    if app == "sciai":
        return build_sciai_context(chunks, max_chars)
    elif app == "pa":
        return build_pa_context(chunks, max_chars)

    # Auto-detect based on chunk properties (legacy behavior)
    is_sciai = any(o.get("paper_id") for o in chunks)

    if is_sciai:
        return build_sciai_context(chunks, max_chars)
    else:
        return build_pa_context(chunks, max_chars)


def make_prompt(question: str, ctx: str) -> str:
    """Format question and context into prompt."""
    return PROMPT_TMPL.format(question=question, context=ctx)
