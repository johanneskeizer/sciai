# Weaviate Collections Architecture for jk-ai-suite

## Design Principles

1. **Separate by application** - Each app gets its own collection(s)
2. **Separate by content lifecycle** - Different update patterns = different collections
3. **Use properties for subtypes** - Don't create collections for minor variations
4. **Consider cross-collection queries** - Some use cases may need multi-collection search

## Proposed Schema

### PA Application (Personal Assistant)

#### Collection: `ClPA`
**Purpose**: All PA content - documents, notes, transcriptions, web clippings

**Properties**:
```python
{
    "class": "ClPA",
    "description": "Personal Assistant content - mixed document types",
    "vectorizer": "none",  # We provide vectors
    "properties": [
        {
            "name": "content",
            "dataType": ["text"],
            "description": "Main text content"
        },
        {
            "name": "content_type",
            "dataType": ["text"],
            "description": "Type: health_note, finance_doc, voice_memo, web_clip, file_upload"
        },
        {
            "name": "source_schema",
            "dataType": ["text"],
            "description": "Source DB schema: health, finances, io, or null for unstructured"
        },
        {
            "name": "source_table",
            "dataType": ["text"],
            "description": "Source table name if from structured data"
        },
        {
            "name": "source_id",
            "dataType": ["int"],
            "description": "Primary key in source table"
        },
        {
            "name": "created_at",
            "dataType": ["date"],
            "description": "Document creation timestamp"
        },
        {
            "name": "metadata",
            "dataType": ["object"],
            "description": "Additional metadata as JSON"
        },
        {
            "name": "tags",
            "dataType": ["text[]"],
            "description": "User-assigned tags"
        },
        {
            "name": "category",
            "dataType": ["text"],
            "description": "Taxonomy category: health, finance, travel, ICTKM, wine+food, worldviews"
        }
    ]
}
```

**Rationale**: 
- Single collection keeps PA search unified
- `content_type` and `category` allow filtering
- `source_schema/table/id` links back to structured data in PostgreSQL
- Flexible `metadata` for type-specific fields

---

### SciAI Application (Scientific Literature Analysis)

#### Collection 1: `ClSciAI_Papers`
**Purpose**: Chunked scientific papers from PubMed/PMC

**Properties**:
```python
{
    "class": "ClSciAI_Papers",
    "description": "Scientific paper chunks with MeSH metadata",
    "vectorizer": "none",
    "properties": [
        {
            "name": "text",
            "dataType": ["text"],
            "description": "Chunk text content"
        },
        {
            "name": "paper_id",
            "dataType": ["int"],
            "description": "Reference to pubmed.papers.id"
        },
        {
            "name": "chunk_id",
            "dataType": ["int"],
            "description": "Chunk sequence number within paper"
        },
        {
            "name": "pmid",
            "dataType": ["text"],
            "description": "PubMed ID for direct reference"
        },
        {
            "name": "doi",
            "dataType": ["text"],
            "description": "DOI if available"
        },
        {
            "name": "title",
            "dataType": ["text"],
            "description": "Paper title"
        },
        {
            "name": "section",
            "dataType": ["text"],
            "description": "Section: abstract, introduction, methods, results, discussion, conclusion"
        },
        {
            "name": "pub_year",
            "dataType": ["int"],
            "description": "Publication year"
        },
        {
            "name": "journal",
            "dataType": ["text"],
            "description": "Journal name"
        },
        {
            "name": "mesh_terms",
            "dataType": ["text[]"],
            "description": "MeSH terms from paper metadata"
        },
        {
            "name": "mesh_major",
            "dataType": ["text[]"],
            "description": "Major MeSH terms only"
        },
        {
            "name": "authors",
            "dataType": ["text[]"],
            "description": "Author names"
        }
    ]
}
```

**Rationale**:
- Optimized for scientific literature RAG
- MeSH terms enable precise filtering
- Section awareness for targeted retrieval
- Links to PostgreSQL for full provenance

#### Collection 2: `ClSciAI_Web`
**Purpose**: Curated summaries from PD information websites

**Properties**:
```python
{
    "class": "ClSciAI_Web",
    "description": "Curated PD information from websites and patient organizations",
    "vectorizer": "none",
    "properties": [
        {
            "name": "content",
            "dataType": ["text"],
            "description": "Summary or extracted content"
        },
        {
            "name": "source_url",
            "dataType": ["text"],
            "description": "Original URL"
        },
        {
            "name": "source_name",
            "dataType": ["text"],
            "description": "Website/organization name"
        },
        {
            "name": "content_type",
            "dataType": ["text"],
            "description": "Type: patient_guide, news, clinical_trial, organization_info"
        },
        {
            "name": "published_date",
            "dataType": ["date"],
            "description": "Original publication date"
        },
        {
            "name": "harvested_date",
            "dataType": ["date"],
            "description": "When we scraped/summarized it"
        },
        {
            "name": "topics",
            "dataType": ["text[]"],
            "description": "Topic tags"
        },
        {
            "name": "language",
            "dataType": ["text"],
            "description": "Content language"
        }
    ]
}
```

**Rationale**:
- Separate from papers because different update cycle (scraped periodically vs. static papers)
- Different metadata needs (URL, harvest date vs. PMID, MeSH)
- Enables "papers vs. patient resources" filtering in queries

**DECISION POINT: Patient Data**
```
❌ DO NOT put patient data (clinical records, symptoms) in Weaviate
✅ Keep in PostgreSQL health schema
✅ Only put anonymized, aggregated insights if needed for research queries
```

**Why?**
- Patient data is structured → PostgreSQL is better
- Privacy/compliance concerns
- Weaviate is for unstructured semantic search
- Time-series queries work better in PostgreSQL

---

### DionBot Application (Food & Wine)

#### Collection: `ClDionBot`
**Purpose**: Food, wine, and pairing knowledge base

**Properties**:
```python
{
    "class": "ClDionBot",
    "description": "Food and wine knowledge, recipes, pairings",
    "vectorizer": "none",
    "properties": [
        {
            "name": "content",
            "dataType": ["text"],
            "description": "Recipe, wine description, or pairing explanation"
        },
        {
            "name": "content_type",
            "dataType": ["text"],
            "description": "Type: recipe, wine_profile, pairing, menu, ingredient_guide"
        },
        {
            "name": "cuisine",
            "dataType": ["text"],
            "description": "Cuisine type: italian, french, chinese, etc."
        },
        {
            "name": "dish_name",
            "dataType": ["text"],
            "description": "Dish name if recipe"
        },
        {
            "name": "wine_name",
            "dataType": ["text"],
            "description": "Wine name/varietal if wine-related"
        },
        {
            "name": "wine_region",
            "dataType": ["text"],
            "description": "Wine region"
        },
        {
            "name": "flavor_profile",
            "dataType": ["text[]"],
            "description": "Flavor tags: spicy, sweet, acidic, tannic, earthy, etc."
        },
        {
            "name": "ingredients",
            "dataType": ["text[]"],
            "description": "Main ingredients"
        },
        {
            "name": "difficulty",
            "dataType": ["text"],
            "description": "Recipe difficulty: easy, medium, hard"
        },
        {
            "name": "source",
            "dataType": ["text"],
            "description": "Source: professional_chef, wine_expert, user_submission, scraped"
        },
        {
            "name": "rating",
            "dataType": ["number"],
            "description": "Quality/popularity rating"
        }
    ]
}
```

**Rationale**:
- Single collection for all food/wine knowledge
- Rich metadata for filtering (cuisine, difficulty, flavor profile)
- Enables complex queries: "Italian recipes with medium difficulty that pair with Chianti"
- Can grow with user contributions

---

## Implementation in appstack

### Location: `packages/appstack/src/appstack/schemas/`

```
appstack/schemas/
├── __init__.py
├── pa_schema.py        # ClPA definition
├── sciai_schema.py     # ClSciAI_Papers, ClSciAI_Web definitions
└── dionbot_schema.py   # ClDionBot definition
```

### Helper Functions: `packages/appstack/src/appstack/store/weav.py`

Add these functions:

```python
def get_collection_for_app(client, app_name: str, collection_type: str = "default"):
    """
    Get Weaviate collection for an application.
    
    Args:
        client: Weaviate client
        app_name: 'pa', 'sciai', 'dionbot'
        collection_type: 'default', 'papers', 'web', etc.
    
    Returns:
        Weaviate collection object
    """
    collection_map = {
        "pa": {
            "default": "ClPA"
        },
        "sciai": {
            "default": "ClSciAI_Papers",  # Default to papers
            "papers": "ClSciAI_Papers",
            "web": "ClSciAI_Web"
        },
        "dionbot": {
            "default": "ClDionBot"
        }
    }
    
    if app_name not in collection_map:
        raise ValueError(f"Unknown app: {app_name}")
    
    if collection_type not in collection_map[app_name]:
        raise ValueError(f"Unknown collection type '{collection_type}' for app '{app_name}'")
    
    class_name = collection_map[app_name][collection_type]
    return client.collections.get(class_name)


def ensure_app_schemas(client, app_name: str):
    """
    Ensure all Weaviate collections exist for an application.
    
    Args:
        client: Weaviate client
        app_name: 'pa', 'sciai', 'dionbot'
    """
    if app_name == "pa":
        from appstack.schemas.pa_schema import PA_SCHEMA
        ensure_schema(client, schema=PA_SCHEMA)
    
    elif app_name == "sciai":
        from appstack.schemas.sciai_schema import SCIAI_PAPERS_SCHEMA, SCIAI_WEB_SCHEMA
        ensure_schema(client, schema=SCIAI_PAPERS_SCHEMA)
        ensure_schema(client, schema=SCIAI_WEB_SCHEMA)
    
    elif app_name == "dionbot":
        from appstack.schemas.dionbot_schema import DIONBOT_SCHEMA
        ensure_schema(client, schema=DIONBOT_SCHEMA)
    
    else:
        raise ValueError(f"Unknown app: {app_name}")
```

---

## Cross-Collection Queries (Future Enhancement)

For queries that need to search across collections:

```python
from appstack.store.weav import connect

with connect() as client:
    # Search both SciAI collections for "nicotine parkinson"
    papers_results = client.collections.get("ClSciAI_Papers").query.near_text(
        query="nicotine and parkinson's disease",
        limit=10
    )
    
    web_results = client.collections.get("ClSciAI_Web").query.near_text(
        query="nicotine and parkinson's disease",
        limit=5
    )
    
    # Merge and rank results
    all_results = merge_results(papers_results, web_results)
```

---

## Migration Strategy

1. **Create schema definitions** in `appstack/schemas/`
2. **Update `ensure_schema()` function** to accept schema dict (not just class name)
3. **Create migration script** to move existing data if needed
4. **Update all apps** to use `get_collection_for_app()`

## Summary

| App | Collections | Purpose |
|-----|-------------|---------|
| **PA** | `ClPA` | All personal content (single unified search) |
| **SciAI** | `ClSciAI_Papers` | Scientific literature chunks with MeSH |
|  | `ClSciAI_Web` | Curated PD web content |
| **DionBot** | `ClDionBot` | Food, wine, pairing knowledge |

**Total**: 4 collections, clean separation, room to grow.
