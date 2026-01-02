# SciAI Query Router Integration Guide

## The Problem

Your current system sends ALL queries to vector search. When you ask:
> "What are the last 10 articles added to the context?"

It embeds this as a vector and finds chunks semantically similar to "last 10 articles added" - 
which returns content ABOUT articles, not the articles themselves.

## The Solution: 3-Tier Query Routing

```
User Query
    │
    ▼
┌─────────────────┐
│  Query Router   │  ← Classifies intent
└────────┬────────┘
         │
    ┌────┴────┬────────────┐
    ▼         ▼            ▼
┌────────┐ ┌────────┐ ┌────────┐
│Postgres│ │Weaviate│ │Weaviate│
│ papers │ │Metadata│ │Fulltext│
└────────┘ └────────┘ └────────┘
    │         │            │
    └────────┬┴────────────┘
             ▼
      Merged Results
```

## Integration Steps

### Step 1: Add the Router Module

Copy `query_router.py` to your project:
```bash
cp query_router.py /path/to/sciai/appstack/rag/query_router.py
```

### Step 2: Modify app.py Research Panel

Current code (lines 560-579):
```python
with col1:
    if st.button("🔍 Search Papers", use_container_width=True, type="primary"):
        if not question:
            st.warning("Please enter a question first")
        else:
            with st.spinner("Searching through papers..."):
                retr = WeavRetriever(
                    weav_url=os.getenv("WEAVIATE_URL", "http://127.0.0.1:8080"),
                    class_chunk=os.getenv("WEAVIATE_CLASS_SCIAI-FULLTEXT", "ClSciAI_Fulltext"),
                    embed_model=os.getenv(
                        "EMBED_MODEL_NAME", "pritamdeka/S-PubMedBert-MS-MARCO"
                    ),
                    normalize=True,
                )
                chunks = retr.search_chunks(question, k=k)  # <-- ALWAYS vector search
                ctx, sources = build_context(chunks, max_chars=max_ctx)
```

Replace with:
```python
from appstack.rag.query_router import smart_search, QueryType

with col1:
    if st.button("🔍 Search Papers", use_container_width=True, type="primary"):
        if not question:
            st.warning("Please enter a question first")
        else:
            with st.spinner("Analyzing question and searching..."):
                # Initialize retriever
                retr = WeavRetriever(
                    weav_url=os.getenv("WEAVIATE_URL", "http://127.0.0.1:8080"),
                    class_chunk=os.getenv("WEAVIATE_CLASS_SCIAI-FULLTEXT", "ClSciAI_Fulltext"),
                    embed_model=os.getenv(
                        "EMBED_MODEL_NAME", "pritamdeka/S-PubMedBert-MS-MARCO"
                    ),
                    normalize=True,
                )
                
                # Get database module for metadata queries
                from appstack.store import db as dbh
                
                # Smart search with routing
                search_result = smart_search(
                    question, 
                    retriever=retr, 
                    db_module=dbh, 
                    k=k
                )
                
                # Store results in session state
                st.session_state["search_result"] = search_result
                st.session_state["current_question"] = question
                
                # Display routing info
                st.info(f"Query type: **{search_result['query_type']}**")
                st.caption(search_result['reasoning'])
                
                # Handle based on query type
                if search_result['query_type'] == 'metadata':
                    # Pure metadata query - show database results
                    if search_result['sql_results']:
                        st.success(f"✓ Found {len(search_result['sql_results'])} papers from database")
                        # Display as table
                        import pandas as pd
                        df = pd.DataFrame(search_result['sql_results'])
                        st.dataframe(df)
                    else:
                        st.warning("No results from database query")
                    
                    # For metadata queries, we don't build RAG context
                    st.session_state["ctx"] = ""
                    st.session_state["sources"] = []
                    
                elif search_result['query_type'] == 'content':
                    # Pure content query - build RAG context
                    chunks = search_result['chunks']
                    ctx, sources = build_context(chunks, max_chars=max_ctx)
                    st.session_state["ctx"] = ctx
                    st.session_state["sources"] = sources
                    st.success(f"✓ Found {len(chunks)} relevant chunks")
                    
                else:  # hybrid
                    # Show both database results AND build context
                    if search_result['sql_results']:
                        st.success(f"✓ Found {len(search_result['sql_results'])} papers from database")
                        with st.expander("Database Results"):
                            import pandas as pd
                            df = pd.DataFrame(search_result['sql_results'])
                            st.dataframe(df)
                    
                    chunks = search_result['chunks']
                    ctx, sources = build_context(chunks, max_chars=max_ctx)
                    st.session_state["ctx"] = ctx
                    st.session_state["sources"] = sources
                    st.success(f"✓ Found {len(chunks)} relevant chunks for context")
```

### Step 3: Update the "Get Answer" Handler

For metadata queries, we need different prompts. Add this logic:

```python
with col2:
    if st.button("💬 Get Answer", use_container_width=True, type="primary"):
        search_result = st.session_state.get("search_result", {})
        query_type = search_result.get("query_type", "content")
        
        if query_type == "metadata" and search_result.get("sql_results"):
            # For metadata queries, format the database results as the answer
            results = search_result['sql_results']
            
            st.subheader("📊 Database Results")
            
            if len(results) == 1 and 'paper_count' in results[0]:
                # Count query
                st.metric("Total Papers", f"{results[0]['paper_count']:,}")
            else:
                # List query
                for i, row in enumerate(results, 1):
                    pmid = row.get('pmid', 'N/A')
                    title = row.get('title', 'No title')
                    year = row.get('year', '')
                    journal = row.get('journal', '')
                    created = row.get('created_at', '')
                    
                    st.markdown(f"**{i}. PMID {pmid}** ({year})")
                    st.caption(title)
                    if journal:
                        st.caption(f"📚 {journal}")
                    if created:
                        st.caption(f"Added: {created}")
                    st.divider()
        
        elif query_type in ("content", "hybrid"):
            # Existing RAG logic
            ctx = st.session_state.get("ctx", "")
            if not ctx:
                st.warning("Please search papers first using the button above")
            elif not question:
                st.warning("Please enter a question first")
            else:
                # ... existing LLM call logic ...
```

## Query Examples After Integration

| Query | Routed To | Response |
|-------|-----------|----------|
| "What are the last 10 articles added?" | PostgreSQL | Table of 10 most recent papers with PMID, title, date |
| "How many papers from 2023?" | PostgreSQL | Count: 1,234 |
| "What is the mechanism of nicotine neuroprotection?" | Weaviate Fulltext | RAG response with chunk citations |
| "What do recent papers say about alpha-synuclein?" | Hybrid (both) | Database results + RAG context |

## Extending the Router

### Add Custom Patterns

In `query_router.py`, add to `METADATA_PATTERNS`:
```python
(r'\bpapers? with fulltext\b', 'fulltext_filter'),
(r'\bmissing (fulltext|abstract)\b', 'missing_check'),
```

### Add SQL Templates

In `_generate_sql()`, add:
```python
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
```

## Testing

Run the test suite:
```bash
python query_router.py
```

Expected output: Classification results showing correct routing for each test query.

## Next Steps

1. **Copy the router** to your project
2. **Modify app.py** as shown above
3. **Test with your examples**:
   - "What are the last 10 articles added to the context?" → Should return database results
   - "What is the evidence for nicotine neuroprotection?" → Should return RAG response

4. **Tune patterns** based on your actual user queries