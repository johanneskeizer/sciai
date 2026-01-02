# Metadata Management (MDMng)

**Location:** `apps/sciai/MDMng/`  
**Purpose:** Process and manage PubMed metadata to enable searchable knowledge base

---

## Architecture Overview

The MDMng system processes metadata **separately** from fulltext content:

```
┌─────────────────────────────────────────────────────────────────────┐
│                        DATA FLOW                                    │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  pubmed.papers ──────► metadata_vectorization.py ──► ClSciAI_Metadata│
│  (title, abstract,        (ONE vector per paper)     (Weaviate)     │
│   MeSH, authors)                                                    │
│                                                                     │
│  ops.fulltexts ──────► runner.py (chunk/embed/upload) ► ClSciAI_Fulltext
│  (HTML, PDF files)       (MULTIPLE chunks per paper)   (Weaviate)   │
│                                                                     │
│  pubmed.authors ─────► normalize_authors.py ────► pubmed.authors_normalized
│                                                                     │
│  pubmed.mesh ────────► normalize_mesh_terms.py ─► pubmed.mesh_terms │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

### Two Weaviate Collections

| Collection | Content | Vectors | Use Case |
|------------|---------|---------|----------|
| **ClSciAI_Metadata** | Title + Abstract + MeSH | ONE per paper | Overview search, paper discovery |
| **ClSciAI_Fulltext** | Fulltext chunks | MANY per paper | Deep search, methodology extraction |

### Why Separate?

1. **Different search patterns**: Overview questions vs. detailed extraction
2. **Different update cycles**: Metadata is complete at ingestion; fulltext may arrive later
3. **Query optimization**: Small metadata collection = fast overview; large fulltext = deep dive
4. **Rich properties**: Metadata collection stores authors, MeSH, year for filtering

---

## Components

### 1. Metadata Vectorization
**Script:** `metadata_vectorization.py`

Creates ONE vector per paper in ClSciAI_Metadata:
- Combines: title + abstract + MeSH terms
- Stores rich properties: authors, year, journal, MeSH array
- Direct upload to Weaviate (bypasses ops.chunks)

```bash
# Check status
python metadata_vectorization.py --status

# Vectorize new papers
python metadata_vectorization.py --limit 1000

# Recreate collection from scratch
python metadata_vectorization.py --recreate
```

### 2. Author Normalization
**Script:** `normalize_authors.py`

- Extracts author information from `pubmed.authorships`
- Creates canonical names (Last, First Initial)
- Populates `pubmed.authors_normalized` table
- Handles ORCID-based deduplication

```bash
python normalize_authors.py --batch-size 1000 --max-batches 50
```

### 3. MeSH Term Normalization
**Script:** `normalize_mesh_terms.py`

- Extracts unique MeSH descriptors from `pubmed.mesh`
- Creates `pubmed.mesh_terms` with paper counts
- Enables MeSH-based filtering

```bash
python normalize_mesh_terms.py
python normalize_mesh_terms.py --stats-only
```

### 4. Incremental Updates
**Script:** `incremental_update.py`

Orchestrates all MDMng updates:

```bash
# Check what needs updating
python incremental_update.py --status-only

# Run incremental update
python incremental_update.py --max-papers 500 --max-authors 2000

# Force update even if nothing pending
python incremental_update.py --force

# Auto mode (respects 6-hour threshold)
python incremental_update.py --auto
```

### 5. Post-Ingestion Hook
**Script:** `post_ingestion_hook.py`

Called automatically after PubMed ingestion completes:

```bash
# Normal run
python post_ingestion_hook.py

# Skip if run recently (for cron safety)
python post_ingestion_hook.py --skip-if-recent
```

---

## Environment Variables

```bash
# Weaviate collections
WEAVIATE_CLASS_SCIAI_METADATA=ClSciAI_Metadata
WEAVIATE_CLASS_SCIAI_FULLTEXT=ClSciAI_Fulltext

# Embedding model
EMBED_MODEL_NAME=pritamdeka/S-PubMedBert-MS-MARCO
```

---

## Database Schema

### Input Tables (from PubMed acquisition)

```sql
pubmed.papers          -- PMIDs, titles, abstracts, metadata
pubmed.authorships     -- Paper-author relationships (paper_id, author_id)
pubmed.authors         -- Raw author records
pubmed.mesh            -- Paper-MeSH associations (paper_id, descriptor)
```

### Output Tables (managed by MDMng)

```sql
pubmed.authors_normalized  -- Canonical author records
pubmed.author_mapping      -- Links raw → normalized authors
pubmed.mesh_terms          -- Unique MeSH terms with paper counts
pubmed.institutions        -- Extracted institutions (future)
```

### Weaviate Collections

```
ClSciAI_Metadata:
  - paper_id (INT, filterable)
  - pmid (TEXT, searchable, filterable)
  - title (TEXT, searchable)
  - abstract (TEXT, searchable)
  - year (INT, filterable)
  - journal (TEXT, filterable)
  - mesh_terms (TEXT[], filterable)
  - authors (TEXT[], filterable)
  - has_fulltext (BOOL, filterable)
  - vector (768-dim, cosine similarity)

ClSciAI_Fulltext:
  - paper_id (INT, filterable)
  - chunk_id (INT, filterable)
  - pmid (TEXT, searchable, filterable)
  - text (TEXT, searchable)
  - vector (768-dim, cosine similarity)
```

---

## Automatic Triggers

### Post-Ingestion Hook

Add to `runner.py` after upload stage:

```python
if stage == "upload" and success:
    import subprocess
    hook_script = Path(__file__).parent / "MDMng/post_ingestion_hook.py"
    if hook_script.exists():
        subprocess.run([sys.executable, str(hook_script), "--skip-if-recent"])
```

### Cron Job (Optional)

```bash
# Install cron job (every 6 hours)
./setup_auto_updates.sh --install-cron
```

Cron schedule: `0 */6 * * *`  
Log: `/tmp/sciai_mdmng_cron.log`

---

## Full Pipeline

```bash
# Run complete MDMng pipeline
./run_full_mdmng_pipeline.sh

# With options
./run_full_mdmng_pipeline.sh --limit 5000 --skip-authors
```

Pipeline steps:
1. ✅ Metadata vectorization → ClSciAI_Metadata
2. ✅ Author normalization → pubmed.authors_normalized
3. ✅ MeSH normalization → pubmed.mesh_terms
4. ✅ Summary statistics

**Note:** Fulltext upload is handled separately by `runner.py --stage upload`

---

## Query Patterns

### Overview Search (ClSciAI_Metadata)

```python
# "Find papers about exercise and Parkinson's"
collection = client.collections.get("ClSciAI_Metadata")
results = collection.query.near_text(
    query="exercise physical activity Parkinson's disease",
    limit=20,
    return_properties=["pmid", "title", "year", "authors", "mesh_terms"]
)
```

### Deep Search (ClSciAI_Fulltext)

```python
# "What exercise protocols were used in clinical trials?"
collection = client.collections.get("ClSciAI_Fulltext")
results = collection.query.near_text(
    query="exercise protocol intensity duration frequency",
    limit=50,
    return_properties=["pmid", "text"]
)
```

### Hybrid Search

```python
# First: find relevant papers via metadata
metadata_hits = metadata_collection.query.near_text("nicotine neuroprotection", limit=10)
paper_ids = [r.properties['paper_id'] for r in metadata_hits.objects]

# Then: deep dive into those papers' fulltext
for paper_id in paper_ids:
    fulltext_chunks = fulltext_collection.query.fetch_objects(
        filters=Filter.by_property("paper_id").equal(paper_id)
    )
```

---

## Troubleshooting

### Metadata not vectorizing?

```bash
# Check status
python metadata_vectorization.py --status

# Check PostgreSQL
psql -c "SELECT COUNT(*) FROM pubmed.papers WHERE abstract IS NOT NULL AND length(abstract) > 50"

# Run manually
python metadata_vectorization.py --limit 100
```

### Authors not normalizing?

```sql
-- Check raw authors
SELECT COUNT(*) FROM pubmed.authors;

-- Check normalized
SELECT COUNT(*) FROM pubmed.authors_normalized;

-- Check mapping
SELECT COUNT(*) FROM pubmed.author_mapping;
```

### Collection missing?

```bash
# Recreate metadata collection
python metadata_vectorization.py --recreate

# Check Weaviate
python -c "
from appstack.store import weav
client = weav.connect()
print('Collections:', [c.name for c in client.collections.list_all()])
"
```

---

## Files Reference

| File | Purpose |
|------|---------|
| `metadata_vectorization.py` | Paper metadata → ClSciAI_Metadata |
| `normalize_authors.py` | Author normalization |
| `normalize_mesh_terms.py` | MeSH term extraction |
| `incremental_update.py` | Orchestrates all updates |
| `post_ingestion_hook.py` | Post-ingestion trigger |
| `run_full_mdmng_pipeline.sh` | Complete pipeline script |
| `setup_auto_updates.sh` | Cron job setup |

---

## Summary

**MDMng prepares metadata for search:**

| What | Where | Script |
|------|-------|--------|
| Paper metadata | ClSciAI_Metadata (Weaviate) | `metadata_vectorization.py` |
| Fulltext chunks | ClSciAI_Fulltext (Weaviate) | `runner.py` (separate) |
| Normalized authors | PostgreSQL | `normalize_authors.py` |
| MeSH terms | PostgreSQL | `normalize_mesh_terms.py` |

**Key principle:** Metadata collection has ONE vector per paper with rich properties. Fulltext collection has MANY chunks per paper for deep search. Keep them separate.