
"""
Query Router for SciAI 3-Tier Search System

This module classifies user queries and routes them to the appropriate data source:
1. PostgreSQL (pubmed.papers) - for bibliographic/metadata questions
2. Weaviate Metadata Collection - for paper-level semantic search
3. Weaviate Fulltext Collection - for detailed content search

Query Types:
- METADATA: Questions about papers themselves (counts, dates, authors, PMIDs)
- CONTENT: Questions about what the research says (semantic search)
- HYBRID: Questions that need both metadata context + content search
- MANUAL: User has explicitly selected sources (no auto-routing)
"""

from __future__ import annotations
from typing import List, Dict, Any, Literal, Optional
from dataclasses import dataclass, field
from enum import Enum
import re
import os
import logging

logger = logging.getLogger(__name__)

# Optional: LLM-based classification for ambiguous queries
try:
    from rag.llm import LLMClient
    HAS_LLM = True
except ImportError:
    HAS_LLM = False


class QueryType(Enum):
    """Classification of query types for routing."""
    METADATA = "metadata"      # Route to PostgreSQL
    CONTENT = "content"        # Route to Weaviate vector search
    HYBRID = "hybrid"          # Route to both
    MANUAL = "manual"          # User-selected sources (no auto-routing)


@dataclass
class QueryIntent:
    """Parsed intent from user query."""
    query_type: QueryType
    original_query: str
    
    # For metadata queries
    sql_query: Optional[str] = None
    
    # For content queries  
    search_query: Optional[str] = None
    use_fulltext: bool = True
    use_metadata_collection: bool = False
    
    # Extracted parameters
    limit: int = 20
    sort_by: Optional[str] = None
    filters: Dict[str, Any] = field(default_factory=dict)
    
    # Reasoning for debugging
    reasoning: str = ""


class QueryRouter:
    """
    Routes queries to appropriate data sources based on intent classification.
    
    Usage:
        router = QueryRouter(db_connection, weaviate_retriever)
        intent = router.classify(user_query)
        results = router.execute(intent)
    """
    
    # Patterns that indicate METADATA queries (about the papers, not content)
    METADATA_PATTERNS = [
        # Temporal/recency
        (r'\b(last|latest|recent|newest|most recent)\b.*\b(papers?|articles?|added|published)\b', 'temporal'),
        (r'\b(first|oldest|earliest)\b.*\b(papers?|articles?)\b', 'temporal'),
        (r'when (was|were).*added', 'temporal'),
        
        # Counts and statistics
        (r'\bhow many\b.*\b(papers?|articles?|publications?)\b', 'count'),
        (r'\b(count|total|number of)\b.*\b(papers?|articles?)\b', 'count'),
        
        # Bibliographic lookups
        (r'\b(list|show|get|find)\b.*\bpmids?\b', 'lookup'),
        (r'\bwho (wrote|authored|published)\b', 'author_lookup'),
        (r'\b(authors?|researchers?)\b.*\b(published|wrote)\b', 'author_lookup'),
        
        # Database-specific
        (r'\bin (the )?(database|context|collection|knowledge ?base)\b', 'database_meta'),
        (r'\bpapers? (from|by|in|published)\b.*\d{4}', 'year_filter'),
        
        # Journal lookups
        (r'\b(which|what) journals?\b', 'journal_lookup'),
        (r'\bpapers? (from|in) .+journal\b', 'journal_filter'),

        # Fulltext lookups
        (r'\bpapers? with fulltext\b', 'fulltext_filter'),
        (r'\bmissing (fulltext|abstract)\b', 'missing_check'),
    ]
    
    # Patterns that indicate CONTENT queries (semantic/meaning-based)
    CONTENT_PATTERNS = [
        (r'\b(what|how|why|explain|describe)\b.*\b(mechanism|pathway|effect|role|function)\b', 'scientific_question'),
        (r'\b(evidence|findings?|results?|conclusions?)\b.*\b(about|for|regarding)\b', 'evidence_seeking'),
        (r'\b(relationship|connection|link|association)\b.*\bbetween\b', 'relationship'),
        (r'\b(treatment|therapy|intervention|drug)\b.*\b(for|of)\b', 'clinical'),
        (r'\b(cause|prevent|protect|damage)\b', 'mechanism'),
    ]
    
    # Keywords that strongly suggest metadata queries
    METADATA_KEYWORDS = {
        'last', 'latest', 'recent', 'newest', 'oldest', 'first',
        'how many', 'count', 'total', 'number',
        'list', 'show all', 'get all',
        'pmid', 'pmids', 'doi', 'dois',
        'added', 'ingested', 'loaded',
        'which year', 'what year', 'published in',
    }
    
    def __init__(self, db_module=None, retriever=None, use_llm_fallback: bool = False):
        """
        Initialize the query router.
        
        Args:
            db_module: Database connection module (store.db)
            retriever: WeavRetriever instance for vector searches
            use_llm_fallback: Use LLM for ambiguous query classification
        """
        self.db = db_module
        self.retriever = retriever
        self.use_llm_fallback = use_llm_fallback and HAS_LLM
        
    def classify(self, query: str) -> QueryIntent:
        """
        Classify a user query and determine routing.
        
        Returns QueryIntent with routing instructions.
        """
        query_lower = query.lower().strip()
        
        # Score for each type
        metadata_score = 0
        content_score = 0
        matched_patterns = []
        
        # Check metadata patterns
        for pattern, pattern_type in self.METADATA_PATTERNS:
            if re.search(pattern, query_lower):
                metadata_score += 2
                matched_patterns.append(f"metadata:{pattern_type}")
        
        # Check content patterns
        for pattern, pattern_type in self.CONTENT_PATTERNS:
            if re.search(pattern, query_lower):
                content_score += 2
                matched_patterns.append(f"content:{pattern_type}")
        
        # Check keywords
        for keyword in self.METADATA_KEYWORDS:
            if keyword in query_lower:
                metadata_score += 1
                matched_patterns.append(f"keyword:{keyword}")
        
        # Determine query type
        if metadata_score > content_score and metadata_score >= 2:
            query_type = QueryType.METADATA
            reasoning = f"Metadata query (score {metadata_score} vs {content_score}): {matched_patterns}"
        elif content_score > metadata_score:
            query_type = QueryType.CONTENT
            reasoning = f"Content query (score {content_score} vs {metadata_score}): {matched_patterns}"
        elif metadata_score > 0 and content_score > 0:
            query_type = QueryType.HYBRID
            reasoning = f"Hybrid query (both scores > 0): {matched_patterns}"
        else:
            # Default to content search for scientific questions
            query_type = QueryType.CONTENT
            reasoning = f"Default to content (no strong signals): {matched_patterns}"
        
        # Build the intent object
        intent = QueryIntent(
            query_type=query_type,
            original_query=query,
            reasoning=reasoning,
        )
        
        # Generate SQL for metadata queries
        if query_type in (QueryType.METADATA, QueryType.HYBRID):
            intent.sql_query = self._generate_sql(query_lower)
        
        # Set search parameters for content queries
        if query_type in (QueryType.CONTENT, QueryType.HYBRID):
            intent.search_query = query
            intent.use_fulltext = True
            
            # Use metadata collection for paper-level questions
            if any(kw in query_lower for kw in ['overview', 'summary', 'abstract', 'main findings']):
                intent.use_metadata_collection = True
        
        # Extract limit if mentioned
        limit_match = re.search(r'\b(\d+)\s*(papers?|articles?|results?)\b', query_lower)
        if limit_match:
            intent.limit = min(int(limit_match.group(1)), 100)
        
        return intent
    
    def _generate_sql(self, query_lower: str) -> str:
        """
        Generate SQL query for metadata questions.
        
        This handles common patterns. For complex queries, consider LLM-based SQL generation.
        """
        # Last N papers added
        if re.search(r'\b(last|latest|recent|newest)\b.*\b(papers?|articles?|added)\b', query_lower):
            limit_match = re.search(r'\b(\d+)\b', query_lower)
            limit = int(limit_match.group(1)) if limit_match else 10
            return f"""
                SELECT pmid, title, journal, year, created_at
                FROM pubmed.papers
                ORDER BY created_at DESC
                LIMIT {limit}
            """
        
        # How many papers
        if re.search(r'\bhow many\b.*\b(papers?|articles?)\b', query_lower):
            # Check for year filter
            year_match = re.search(r'\b(20\d{2}|19\d{2})\b', query_lower)
            if year_match:
                return f"""
                    SELECT COUNT(*) as paper_count
                    FROM pubmed.papers
                    WHERE year = {year_match.group(1)}
                """
            return "SELECT COUNT(*) as paper_count FROM pubmed.papers"
        
        # Papers by author
        author_match = re.search(r'\bpapers? by ([A-Za-z\s]+)', query_lower)
        if author_match:
            author_name = author_match.group(1).strip()
            return f"""
                SELECT DISTINCT p.pmid, p.title, p.journal, p.year
                FROM pubmed.papers p
                JOIN pubmed.authorships au ON au.pmid = p.pmid
                JOIN pubmed.authors a ON a.author_id = au.author_id
                WHERE a.last_name ILIKE '%{author_name}%'
                   OR a.full_name ILIKE '%{author_name}%'
                ORDER BY p.year DESC
                LIMIT 20
            """
        
        # Papers from year
        year_match = re.search(r'\bpapers? (from|in|published in) (\d{4})\b', query_lower)
        if year_match:
            return f"""
                SELECT pmid, title, journal, year
                FROM pubmed.papers
                WHERE year = {year_match.group(2)}
                ORDER BY created_at DESC
                LIMIT 20
            """
        
        # Papers with MeSH term
        mesh_match = re.search(r'\bpapers? (about|on|with mesh) ([A-Za-z\s-]+)', query_lower)
        if mesh_match:
            term = mesh_match.group(2).strip()
            return f"""
                SELECT DISTINCT p.pmid, p.title, p.journal, p.year
                FROM pubmed.papers p
                JOIN pubmed.mesh m ON m.paper_id = p.paper_id
                WHERE m.descriptor ILIKE '%{term}%'
                ORDER BY p.year DESC
                LIMIT 20
            """

        # Papers with/without fulltext
        if 'fulltext' in query_lower:
            if 'without' in query_lower or 'missing' in query_lower:
                return """
                    SELECT pmid, title, year
                    FROM pubmed.papers
                    WHERE has_pmc = FALSE
                    ORDER BY year DESC LIMIT 20
                """
            else:
                return """
                    SELECT pmid, title, year
                    FROM pubmed.papers
                    WHERE has_pmc = TRUE
                    ORDER BY year DESC LIMIT 20
                """

        # Default: return recent papers
        return """
            SELECT pmid, title, journal, year, created_at
            FROM pubmed.papers
            ORDER BY created_at DESC
            LIMIT 10
        """
    
    def execute(self, intent: QueryIntent) -> Dict[str, Any]:
        """
        Execute the query based on classified intent.
        
        Returns a dictionary with results from appropriate sources.
        """
        results = {
            'query_type': intent.query_type.value,
            'reasoning': intent.reasoning,
            'metadata_results': None,
            'vector_results': None,
            'error': None,
        }
        
        try:
            # Execute metadata query
            if intent.query_type in (QueryType.METADATA, QueryType.HYBRID):
                if self.db and intent.sql_query:
                    results['metadata_results'] = self._execute_sql(intent.sql_query)
            
            # Execute vector search
            if intent.query_type in (QueryType.CONTENT, QueryType.HYBRID):
                if self.retriever and intent.search_query:
                    if intent.use_metadata_collection:
                        # Paper-level search
                        results['vector_results'] = self.retriever.search_metadata(
                            intent.search_query, k=intent.limit
                        )
                    elif intent.use_fulltext:
                        # Chunk-level search (detailed content)
                        results['vector_results'] = self.retriever.search_chunks(
                            intent.search_query, k=intent.limit
                        )
                    
        except Exception as e:
            results['error'] = str(e)
        
        return results
    
    def _execute_sql(self, sql: str) -> List[Dict[str, Any]]:
        """Execute SQL and return results as list of dicts."""
        if not self.db:
            return []
        
        with self.db.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(sql)
                columns = [desc[0] for desc in cur.description]
                rows = cur.fetchall()
                return [dict(zip(columns, row)) for row in rows]


# ============================================================================
# INTEGRATION HELPER: Drop-in replacement for current search flow
# ============================================================================

def smart_search(question: str, retriever, db_module=None, k: int = 20) -> Dict[str, Any]:
    """
    Smart search that routes to appropriate data source.
    
    Drop-in replacement for the current search_chunks call in app.py.
    
    Returns:
        {
            'query_type': 'metadata' | 'content' | 'hybrid',
            'chunks': [...],  # For build_context compatibility
            'papers': [...],  # Paper metadata if available
            'sql_results': [...],  # Database results if metadata query
            'reasoning': str,  # Why this routing was chosen
        }
    """
    router = QueryRouter(db_module=db_module, retriever=retriever)
    intent = router.classify(question)
    
    result = {
        'query_type': intent.query_type.value,
        'reasoning': intent.reasoning,
        'chunks': [],
        'papers': [],
        'sql_results': [],
    }
    
    # Execute based on intent
    if intent.query_type == QueryType.METADATA:
        # Pure metadata query - go to PostgreSQL
        if db_module and intent.sql_query:
            result['sql_results'] = router._execute_sql(intent.sql_query)
        # No chunks for pure metadata queries
        
    elif intent.query_type == QueryType.CONTENT:
        # Pure content query - go to vector search
        if retriever:
            result['chunks'] = retriever.search_chunks(question, k=k)
            
    elif intent.query_type == QueryType.HYBRID:
        # Hybrid - get both
        if db_module and intent.sql_query:
            result['sql_results'] = router._execute_sql(intent.sql_query)
        if retriever:
            result['chunks'] = retriever.search_chunks(question, k=k)
            result['papers'] = retriever.search_metadata(question, k=min(k, 10))
    
    return result


# ============================================================================
# MANUAL SEARCH: Explicit source selection (no auto-routing)
# ============================================================================

def manual_search(
    question: str,
    db_module=None,
    use_sql: bool = False,
    use_fulltext: bool = True,
    use_metadata: bool = False,
    use_misc: bool = False,
    k: int = 20,
    min_similarity: float = 0.0,
) -> Dict[str, Any]:
    """
    Execute search with explicit source selection (no automatic routing).
    
    Args:
        question: User's search query
        db_module: Database connection module
        use_sql: Query PostgreSQL pubmed.papers
        use_fulltext: Query ClSciAI_Fulltext collection
        use_metadata: Query ClSciAI_Metadata collection
        use_misc: Query ClSciAI_Misc collection
        k: Maximum results per source
        min_similarity: Minimum similarity threshold (0.0-1.0)
    
    Returns:
        Combined results from selected sources
    """
    from rag.retriever import WeavRetriever
    
    result = {
        'query_type': 'manual',
        'reasoning': f"Manual selection: sql={use_sql}, fulltext={use_fulltext}, metadata={use_metadata}, misc={use_misc}, min_sim={min_similarity}",
        'chunks': [],
        'papers': [],
        'sql_results': [],
        'sources_queried': [],
        'errors': {},
    }
    
    # PostgreSQL query
    if use_sql and db_module:
        result['sources_queried'].append('PostgreSQL')
        try:
            # Extract key terms for SQL search
            words = [w for w in question.split() if len(w) > 3][:3]
            if words:
                conditions = " OR ".join([f"(title ILIKE '%{w}%' OR abstract ILIKE '%{w}%')" for w in words])
                sql = f"""
                    SELECT pmid, title, journal, year, 
                           LEFT(abstract, 300) as abstract_preview
                    FROM pubmed.papers
                    WHERE {conditions}
                    ORDER BY year DESC
                    LIMIT {k}
                """
            else:
                sql = f"""
                    SELECT pmid, title, journal, year
                    FROM pubmed.papers
                    ORDER BY created_at DESC
                    LIMIT {k}
                """
            
            with db_module.connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(sql)
                    columns = [desc[0] for desc in cur.description]
                    rows = cur.fetchall()
                    result['sql_results'] = [dict(zip(columns, row)) for row in rows]
                    
            logger.info(f"SQL search returned {len(result['sql_results'])} results")
            
        except Exception as e:
            result['errors']['sql'] = str(e)
            logger.error(f"SQL search error: {e}")
    
    # Weaviate collections
    weav_url = os.getenv("WEAVIATE_URL", "http://127.0.0.1:8080")
    embed_model = os.getenv("EMBED_MODEL_NAME", "pritamdeka/S-PubMedBert-MS-MARCO")
    
    all_chunks = []
    
    # Fulltext collection
    if use_fulltext:
        result['sources_queried'].append('ClSciAI_Fulltext')
        try:
            retr = WeavRetriever(
                weav_url=weav_url,
                class_chunk="ClSciAI_Fulltext",
                embed_model=embed_model,
                normalize=True,
            )
            chunks = retr.search_chunks(question, k=k)
            
            # Apply similarity filter
            if min_similarity > 0:
                original_count = len(chunks)
                chunks = [c for c in chunks if c.get('similarity', c.get('score', 0)) >= min_similarity]
                logger.info(f"Fulltext: {original_count} -> {len(chunks)} after similarity filter ({min_similarity})")
            
            for c in chunks:
                c['source_collection'] = 'Fulltext'
            all_chunks.extend(chunks)
            
            logger.info(f"Fulltext search returned {len(chunks)} chunks")
            
        except Exception as e:
            result['errors']['fulltext'] = str(e)
            logger.error(f"Fulltext search error: {e}")
    
    # Metadata collection
    if use_metadata:
        result['sources_queried'].append('ClSciAI_Metadata')
        try:
            retr = WeavRetriever(
                weav_url=weav_url,
                class_chunk="ClSciAI_Metadata",
                embed_model=embed_model,
                normalize=True,
            )
            chunks = retr.search_chunks(question, k=k)
            
            if min_similarity > 0:
                original_count = len(chunks)
                chunks = [c for c in chunks if c.get('similarity', c.get('score', 0)) >= min_similarity]
                logger.info(f"Metadata: {original_count} -> {len(chunks)} after similarity filter")
            
            for c in chunks:
                c['source_collection'] = 'Metadata'
            all_chunks.extend(chunks)
            
            logger.info(f"Metadata search returned {len(chunks)} chunks")
            
        except Exception as e:
            result['errors']['metadata'] = str(e)
            logger.error(f"Metadata search error: {e}")
    
    # Misc collection
    if use_misc:
        result['sources_queried'].append('ClSciAI_Misc')
        try:
            retr = WeavRetriever(
                weav_url=weav_url,
                class_chunk="ClSciAI_Misc",
                embed_model=embed_model,
                normalize=True,
            )
            chunks = retr.search_chunks(question, k=k)
            
            if min_similarity > 0:
                original_count = len(chunks)
                chunks = [c for c in chunks if c.get('similarity', c.get('score', 0)) >= min_similarity]
                logger.info(f"Misc: {original_count} -> {len(chunks)} after similarity filter")
            
            for c in chunks:
                c['source_collection'] = 'Misc'
            all_chunks.extend(chunks)
            
            logger.info(f"Misc search returned {len(chunks)} chunks")
            
        except Exception as e:
            result['errors']['misc'] = str(e)
            logger.error(f"Misc search error: {e}")
    
    # Sort all chunks by similarity and take top k
    all_chunks.sort(key=lambda x: x.get('similarity', x.get('score', 0)), reverse=True)
    result['chunks'] = all_chunks[:k]
    
    # Summary
    result['reasoning'] += f" | Retrieved {len(result['chunks'])} chunks from {len(result['sources_queried'])} sources"
    
    return result


# ============================================================================
# TOKEN BUDGET CALCULATOR (for review mode)
# ============================================================================

def estimate_token_budget(
    num_papers: int,
    chunks_per_paper: int = 3,
    avg_chunk_tokens: int = 750,
    model_context_limit: int = 128000,
    reserve_for_response: int = 4000,
) -> Dict[str, Any]:
    """
    Estimate token usage for a review.
    
    Returns:
        Dictionary with budget analysis
    """
    total_chunk_tokens = num_papers * chunks_per_paper * avg_chunk_tokens
    available_context = model_context_limit - reserve_for_response
    
    fits_in_context = total_chunk_tokens <= available_context
    
    if not fits_in_context:
        # Calculate how many papers we can fit
        max_papers = available_context // (chunks_per_paper * avg_chunk_tokens)
        recommended_approach = "hierarchical_summarization"
    else:
        max_papers = num_papers
        recommended_approach = "single_pass"
    
    return {
        "requested_papers": num_papers,
        "chunks_per_paper": chunks_per_paper,
        "estimated_tokens": total_chunk_tokens,
        "context_limit": model_context_limit,
        "available_for_content": available_context,
        "fits_in_context": fits_in_context,
        "max_papers_single_pass": max_papers,
        "recommended_approach": recommended_approach,
        "overflow_tokens": max(0, total_chunk_tokens - available_context),
    }


# ============================================================================
# TEST CASES
# ============================================================================

def test_classification():
    """Test the query classifier with sample queries."""
    router = QueryRouter()
    
    test_queries = [
        # Should be METADATA
        ("What are the last 10 articles added to the context?", QueryType.METADATA),
        ("How many papers do we have from 2023?", QueryType.METADATA),
        ("List all PMIDs published by Chen in Nature", QueryType.METADATA),
        ("When was the most recent paper added?", QueryType.METADATA),
        ("Show me the oldest papers in the database", QueryType.METADATA),
        
        # Should be CONTENT
        ("What is the mechanism of neuroprotection by nicotine?", QueryType.CONTENT),
        ("Explain the relationship between smoking and Parkinson's risk", QueryType.CONTENT),
        ("What does the research say about alpha-synuclein aggregation?", QueryType.CONTENT),
        ("Evidence for dopaminergic neuron protection", QueryType.CONTENT),
        
        # Could be HYBRID
        ("What are the main findings from papers published in 2023?", QueryType.HYBRID),
        ("Recent papers about nicotinic receptor activation", QueryType.HYBRID),
    ]
    
    print("Query Classification Tests")
    print("=" * 80)
    
    for query, expected in test_queries:
        intent = router.classify(query)
        status = "✓" if intent.query_type == expected else "✗"
        print(f"\n{status} Query: {query}")
        print(f"   Expected: {expected.value}, Got: {intent.query_type.value}")
        print(f"   Reasoning: {intent.reasoning}")
        if intent.sql_query:
            print(f"   SQL: {intent.sql_query.strip()[:100]}...")


# ============================================================================
# V0.9 REFACTORED SEARCH: search_both_collections()
# Replaces smart_search() and manual_search() for unified search
# ============================================================================

from dataclasses import dataclass as dataclass_v2
from typing import Set

@dataclass_v2
class PaperResult:
    """A paper with aggregated search results."""
    pmid: str
    title: str
    chunk_count: int
    best_similarity: float
    ranking_score: float
    sources: Set[str]  # {'FT'}, {'MD'}, or {'FT', 'MD'}
    source_label: str  # 'FT', 'MD', or 'BOTH'
    chunks: List[dict]  # Deduplicated chunks for this paper
    year: int = None
    journal: str = ""


def search_both_collections(
    query: str,
    k: int = 50,
    min_similarity: float = 0.30,
    cross_collection_bonus: float = 0.15,
    max_chunks_per_paper: int = 3,
) -> List[PaperResult]:
    """
    Search both Fulltext and Metadata collections.
    Papers appearing in BOTH get a ranking bonus.
    Chunks are deduplicated per paper.

    Args:
        query: Search query text
        k: Maximum papers to return
        min_similarity: Minimum similarity threshold (0.0-1.0)
        cross_collection_bonus: Bonus added to ranking score for papers in both collections
        max_chunks_per_paper: Keep only top N chunks per paper (deduplication)

    Returns:
        List of PaperResult sorted by ranking_score descending
    """
    from rag.retriever import WeavRetriever

    weav_url = os.getenv("WEAVIATE_URL", "http://127.0.0.1:8080")
    embed_model = os.getenv("EMBED_MODEL_NAME", "pritamdeka/S-PubMedBert-MS-MARCO")

    logger.info(f"search_both_collections: query='{query[:50]}...', k={k}, min_sim={min_similarity}")

    # Search Fulltext collection
    try:
        ft_retriever = WeavRetriever(
            weav_url=weav_url,
            class_chunk="ClSciAI_Fulltext",
            embed_model=embed_model,
            normalize=True,
        )
        fulltext_results = ft_retriever.search_chunks(query, k=k * 3)  # Oversample for filtering
        logger.info(f"Fulltext search returned {len(fulltext_results)} results")
    except Exception as e:
        logger.error(f"Fulltext search failed: {e}")
        fulltext_results = []

    # Search Metadata collection
    try:
        md_retriever = WeavRetriever(
            weav_url=weav_url,
            class_chunk="ClSciAI_Metadata",
            embed_model=embed_model,
            normalize=True,
        )
        metadata_results = md_retriever.search_chunks(query, k=k * 2)
        logger.info(f"Metadata search returned {len(metadata_results)} results")
    except Exception as e:
        logger.error(f"Metadata search failed: {e}")
        metadata_results = []

    # Log raw values from first few results for debugging
    if fulltext_results:
        sample = fulltext_results[0]
        logger.info(f"FT sample - distance: {sample.get('distance')}, score: {sample.get('score')}, similarity: {sample.get('similarity')}")
    if metadata_results:
        sample = metadata_results[0]
        logger.info(f"MD sample - distance: {sample.get('distance')}, score: {sample.get('score')}, similarity: {sample.get('similarity')}")

    # The retriever now guarantees non-zero similarity via rank-based fallback
    # We just add the source_collection label here - no need to recalculate
    for i, r in enumerate(fulltext_results):
        r['source_collection'] = 'FT'
        # Safety check: if similarity is still 0/None, apply rank-based fallback
        if not r.get('similarity') or r.get('similarity') == 0:
            r['similarity'] = max(0.10, 0.95 - (i * 0.01))
            logger.warning(f"FT result {i} had no similarity, applied fallback: {r['similarity']:.3f}")

    for i, r in enumerate(metadata_results):
        r['source_collection'] = 'MD'
        # Safety check: if similarity is still 0/None, apply rank-based fallback
        if not r.get('similarity') or r.get('similarity') == 0:
            r['similarity'] = max(0.10, 0.95 - (i * 0.01))
            logger.warning(f"MD result {i} had no similarity, applied fallback: {r['similarity']:.3f}")

    # Filter by similarity threshold
    ft_before = len(fulltext_results)
    md_before = len(metadata_results)
    fulltext_results = [r for r in fulltext_results if r['similarity'] >= min_similarity]
    metadata_results = [r for r in metadata_results if r['similarity'] >= min_similarity]
    logger.info(f"After similarity filter ({min_similarity}): FT {ft_before}->{len(fulltext_results)}, MD {md_before}->{len(metadata_results)}")

    # Group by PMID and aggregate
    pmid_data: Dict[str, dict] = {}

    def add_chunk(chunk: dict, source: str):
        pmid = str(chunk.get('pmid', ''))
        if not pmid:
            return

        if pmid not in pmid_data:
            pmid_data[pmid] = {
                'pmid': pmid,
                'title': chunk.get('title', ''),
                'year': chunk.get('year'),
                'journal': chunk.get('journal', ''),
                'chunks': [],
                'sources': set(),
                'best_similarity': 0.0,
            }

        pmid_data[pmid]['chunks'].append(chunk)
        pmid_data[pmid]['sources'].add(source)
        pmid_data[pmid]['best_similarity'] = max(
            pmid_data[pmid]['best_similarity'],
            chunk['similarity']
        )
        # Update title if we have a better one
        if not pmid_data[pmid]['title'] and chunk.get('title'):
            pmid_data[pmid]['title'] = chunk['title']

    for chunk in fulltext_results:
        add_chunk(chunk, 'FT')

    for chunk in metadata_results:
        add_chunk(chunk, 'MD')

    logger.info(f"Found {len(pmid_data)} unique papers")

    # Debug: log similarity distribution
    if pmid_data:
        sims = [data['best_similarity'] for data in pmid_data.values()]
        logger.info(f"Similarity stats: min={min(sims):.3f}, max={max(sims):.3f}, avg={sum(sims)/len(sims):.3f}")
        # Log first 3 papers for detailed inspection
        for pmid, data in list(pmid_data.items())[:3]:
            chunk_sims = [c.get('similarity', 0) for c in data['chunks']]
            logger.info(f"  PMID {pmid}: best_sim={data['best_similarity']:.3f}, chunks={len(data['chunks'])}, chunk_sims={chunk_sims}")

    # Fetch missing titles from PostgreSQL
    pmids_missing_title = [pmid for pmid, data in pmid_data.items() if not data['title']]
    if pmids_missing_title:
        try:
            from store import db as dbh
            with dbh.connect() as conn:
                with conn.cursor() as cur:
                    placeholders = ",".join(["%s"] * len(pmids_missing_title))
                    cur.execute(
                        f"SELECT pmid, title, year, journal FROM pubmed.papers WHERE pmid IN ({placeholders})",
                        pmids_missing_title
                    )
                    for row in cur.fetchall():
                        pmid = str(row[0])
                        if pmid in pmid_data:
                            if not pmid_data[pmid]['title']:
                                pmid_data[pmid]['title'] = row[1] or ''
                            if not pmid_data[pmid]['year']:
                                pmid_data[pmid]['year'] = row[2]
                            if not pmid_data[pmid]['journal']:
                                pmid_data[pmid]['journal'] = row[3] or ''
            logger.info(f"Fetched titles for {len(pmids_missing_title)} papers from PostgreSQL")
        except Exception as e:
            logger.warning(f"Failed to fetch titles from PostgreSQL: {e}")

    # Build ranked results with deduplication
    results: List[PaperResult] = []

    for pmid, data in pmid_data.items():
        # Deduplicate chunks: sort by similarity, keep top N
        sorted_chunks = sorted(
            data['chunks'],
            key=lambda x: x['similarity'],
            reverse=True
        )
        deduped_chunks = sorted_chunks[:max_chunks_per_paper]

        # Calculate ranking score with cross-collection bonus
        bonus = cross_collection_bonus if len(data['sources']) == 2 else 0.0
        ranking_score = data['best_similarity'] + bonus

        # Determine source label
        if len(data['sources']) == 2:
            source_label = 'BOTH'
        else:
            source_label = list(data['sources'])[0]

        results.append(PaperResult(
            pmid=pmid,
            title=data['title'],
            chunk_count=len(deduped_chunks),
            best_similarity=data['best_similarity'],
            ranking_score=ranking_score,
            sources=data['sources'],
            source_label=source_label,
            chunks=deduped_chunks,
            year=data['year'],
            journal=data['journal'],
        ))

    # Sort by ranking score (descending)
    results.sort(key=lambda x: x.ranking_score, reverse=True)

    # Count cross-collection papers
    both_count = sum(1 for r in results if r.source_label == 'BOTH')
    logger.info(f"Returning {min(k, len(results))} papers ({both_count} from BOTH collections)")

    return results[:k]


def get_chunks_for_pmids(
    pmids: List[str],
    all_results: List[PaperResult],
) -> List[dict]:
    """
    Extract chunks for selected PMIDs from search results.

    Args:
        pmids: List of selected PMIDs
        all_results: Results from search_both_collections()

    Returns:
        List of chunks for the selected papers
    """
    pmid_set = set(str(p) for p in pmids)
    chunks = []

    for result in all_results:
        if result.pmid in pmid_set:
            chunks.extend(result.chunks)

    # Sort by similarity descending
    chunks.sort(key=lambda x: x.get('similarity', 0), reverse=True)

    return chunks


def search_with_scope(
    query: str,
    k: int = 20,
    cluster_ids: Optional[List[int]] = None,
    conn=None,
    mesh_boost: bool = False,
    min_similarity: float = 0.30,
    cross_collection_bonus: float = 0.15,
    max_chunks_per_paper: int = 3,
) -> List[PaperResult]:
    """
    Scope-aware search wrapper around search_both_collections.

    If cluster_ids is provided, applies collection scope as a post-filter:
    - Search with K*3 to oversample
    - Intersect with scope PMIDs from ops.paper_clusters
    - Trim to K results

    If mesh_boost is True (B2 mode), papers whose MeSH terms overlap with
    the selected collections' anchor terms receive a +0.10 relevance boost.

    Args:
        query: Search query text
        k: Maximum papers to return
        cluster_ids: Optional collection scope (list of cluster_ids)
        conn: Database connection (required if cluster_ids or mesh_boost)
        mesh_boost: Apply +0.10 boost for MeSH term overlap with scope
        min_similarity: Minimum similarity threshold
        cross_collection_bonus: Bonus for papers in both collections
        max_chunks_per_paper: Max chunks per paper

    Returns:
        List of PaperResult sorted by ranking_score descending
    """
    if not cluster_ids:
        # No scope — standard search
        return search_both_collections(
            query=query,
            k=k,
            min_similarity=min_similarity,
            cross_collection_bonus=cross_collection_bonus,
            max_chunks_per_paper=max_chunks_per_paper,
        )

    # Scope is set — oversample and post-filter
    oversample = k * 3
    results = search_both_collections(
        query=query,
        k=oversample,
        min_similarity=min_similarity,
        cross_collection_bonus=cross_collection_bonus,
        max_chunks_per_paper=max_chunks_per_paper,
    )

    if conn is None:
        logger.warning("search_with_scope: conn is None, cannot resolve scope PMIDs")
        return results[:k]

    # Resolve scope PMIDs
    from corpus.knowledge_map import get_scope_pmids
    scope_pmids = get_scope_pmids(conn, cluster_ids)

    # MeSH boost: get anchor terms for selected collections
    mesh_anchor_terms = set()
    if mesh_boost:
        try:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT terms FROM ops.mesh_clusters
                    WHERE cluster_id = ANY(%s)
                """, (cluster_ids,))
                for row in cur.fetchall():
                    if row[0]:
                        # Take top 5 terms per cluster as anchors
                        mesh_anchor_terms.update(row[0][:5])
        except Exception as e:
            logger.warning(f"MeSH boost term lookup failed: {e}")

    # Apply scope filter and MeSH boost
    scoped = []
    unscoped = []
    for paper in results:
        if paper.pmid in scope_pmids:
            if mesh_boost and mesh_anchor_terms:
                # Check MeSH overlap for this paper
                try:
                    with conn.cursor() as cur:
                        cur.execute("""
                            SELECT COUNT(*) FROM pubmed.mesh
                            WHERE pmid = %s AND descriptor = ANY(%s)
                        """, (paper.pmid, list(mesh_anchor_terms)))
                        overlap = cur.fetchone()[0]
                        if overlap > 0:
                            paper.ranking_score += 0.10
                except Exception:
                    pass
            scoped.append(paper)
        else:
            unscoped.append(paper)

    # Sort each group by ranking_score
    scoped.sort(key=lambda p: p.ranking_score, reverse=True)
    unscoped.sort(key=lambda p: p.ranking_score, reverse=True)

    # Scoped papers first, then unscoped (to fill remaining slots)
    combined = scoped + unscoped
    return combined[:k]


if __name__ == "__main__":
    test_classification()