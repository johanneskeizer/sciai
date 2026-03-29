# Metadata Management (MDMng)

**Formerly:** analytics/
**Purpose:** Manage and process PubMed metadata to make it searchable and usable

---

## Overview

The MDMng (Metadata Management) directory contains scripts that process PubMed metadata after acquisition and ingestion. These scripts run automatically (via hooks) or manually to:

1. **Vectorize abstracts** - Generate embeddings for semantic search
2. **Normalize authors** - Extract and standardize author information
3. **Process MeSH terms** - Organize medical subject headings (future)

This is NOT analytics in the business intelligence sense - this is metadata processing to enable the knowledge base.

---

## What It Does

### 1. Abstract Vectorization
**Script:** `abstract_vectorization.py`

- Takes abstracts from `pubmed.papers`
- Generates embeddings using SentenceTransformer
- Stores vectors in Weaviate for semantic search
- Triggered automatically after new papers are ingested

### 2. Author Normalization
**Script:** `normalize_authors.py`

- Extracts author information from `pubmed.authorships`
- Normalizes name formats (Last, First → Full Name)
- Populates `pubmed.authors` table
- Deduplicates author records

### 3. MeSH Term Management
**Script:** `normalize_mesh_terms.py`

- Extracts unique MeSH descriptors from `pubmed.mesh` junction table
- Creates normalized records in `pubmed.mesh_terms` table
- Tracks paper counts for each term
- Enables efficient MeSH term searches

**Note:** The `pubmed.mesh` table uses the column name `descriptor` (not `mesh_term`)

---

## Scripts

| Script | Purpose | Trigger |
|--------|---------|---------|
| `abstract_vectorization.py` | Generate embeddings for abstracts | Auto via hook |
| `normalize_authors.py` | Extract and normalize author names | Auto via hook |
| `normalize_mesh_terms.py` | Extract unique MeSH descriptors | Manual / Pipeline |
| `incremental_update.py` | Process new records incrementally | Cron job / Manual |
| `post_ingestion_hook.py` | Hook called after ingestion completes | Auto |
| `run_full_analytics_pipeline.sh` | Run all processing steps | Manual |
| `setup_auto_updates.sh` | Configure cron job and hooks | Setup |

---

## Automatic Triggers

### Post-Ingestion Hook

When the PubMed ingestion completes, `post_ingestion_hook.py` is automatically called:

```python
# Called from ingestion/runner.py after upload stage
python MDMng/post_ingestion_hook.py
```

This triggers:
1. Abstract vectorization for new papers
2. Author normalization for new authorships

### Cron Job (Optional)

Set up periodic processing:

```bash
cd /ai/opt/jk-ai-suite/apps/sciai/MDMng
./setup_auto_updates.sh --install-cron
```

Runs every 6 hours:
- Checks for new records
- Processes up to 200 abstracts and 2000 authors
- Logs to `/tmp/sciai_mdmng_cron.log`

---

## UI Integration

**Location:** PubMed Pipeline → Metadata

The Metadata panel provides:

### Overview
- **PMIDs:** Count of papers in database
- **Authors:** Count of unique authors
- **MeSH Terms:** Count of unique medical subject headings

### Search
- **Search PMIDs:** Find papers by title or PMID
- **Search Authors:** Find authors by name, see paper counts
- **Search MeSH Terms:** Find terms, see usage counts

### Operations
- **Vectorize Abstracts:** Manually trigger embedding generation
- **Normalize Authors:** Manually trigger author extraction
- **Run Full Pipeline:** Execute all processing steps

---

## Database Schema

### Tables Used

```sql
-- Input tables (from PubMed acquisition)
pubmed.papers              -- PMIDs, titles, abstracts, metadata
pubmed.authorships         -- Paper-author relationships
pubmed.mesh                -- Paper-MeSH term relationships (junction table)
                           -- Columns: paper_id, descriptor (not mesh_term!)

-- Output tables (managed by MDMng)
pubmed.authors             -- Normalized author records
pubmed.mesh_terms          -- Normalized MeSH term records
                           -- Columns: mesh_id, descriptor, paper_count, created_at, updated_at
```

### Processing Status

Track what's been processed:

```sql
-- Check vectorization status
SELECT
    COUNT(*) as total_papers,
    COUNT(*) FILTER (WHERE abstract IS NOT NULL) as has_abstract,
    COUNT(*) FILTER (WHERE abstract_vectorized = true) as vectorized
FROM pubmed.papers;

-- Check author normalization
SELECT COUNT(*) FROM pubmed.authors;
SELECT COUNT(DISTINCT author_id) FROM pubmed.authorships;
```

---

## Manual Processing

### Process New Records

```bash
cd /ai/opt/jk-ai-suite/apps/sciai/MDMng

# Incremental update (recommended)
python incremental_update.py --max-abstracts 500 --max-authors 5000

# Check status only
python incremental_update.py --status-only

# Force reprocessing
python incremental_update.py --force
```

### Full Pipeline

```bash
# Run everything
./run_full_analytics_pipeline.sh
```

This executes:
1. Abstract vectorization
2. Author normalization
3. Status report

---

## Future Enhancements

### MeSH Term Hierarchy

The current `pubmed.mesh_terms` table tracks basic information. Future enhancements could add:

```sql
-- Add hierarchical information
ALTER TABLE pubmed.mesh_terms
ADD COLUMN mesh_tree_number TEXT,
ADD COLUMN description TEXT,
ADD COLUMN parent_terms TEXT[],
ADD COLUMN child_terms TEXT[];
```

This would enable:
- Hierarchical term browsing
- Parent/child relationship queries
- Semantic term expansion

### Topic Clustering

Add clustering capability:
- Group papers by topic using abstract embeddings
- Identify research trends
- Build topic hierarchy

This will be implemented under `research/clustering.py` for analytical queries, not here.

### Researcher Analytics

Track researcher activity:
- Publication patterns
- Collaboration networks
- Topic specialization

This will be implemented under `research/scientist_analytics.py` for analytical queries, not here.

---

## Distinction: MDMng vs Research Analytics

| Aspect | MDMng (Metadata Management) | Research (Analytics) |
|--------|---------------------------|---------------------|
| **Purpose** | Process and organize metadata | Analyze and discover insights |
| **When** | After acquisition/ingestion | On-demand queries |
| **Output** | Searchable database records | Reports, visualizations |
| **Examples** | Vectorize abstracts, normalize authors | Topic clustering, researcher ranking |
| **Location** | MDMng/ directory | research/ directory |
| **UI Panel** | PubMed → Metadata | Research |

**MDMng** prepares the data.
**Research** analyzes the data.

---

## Troubleshooting

### Abstracts not vectorizing?

Check for new papers without vectors:

```sql
SELECT COUNT(*)
FROM pubmed.papers
WHERE abstract IS NOT NULL
  AND (abstract_vectorized IS NULL OR abstract_vectorized = false);
```

Run manually:
```bash
python MDMng/abstract_vectorization.py --limit 100
```

### Authors not appearing?

Check authorship records:

```sql
SELECT COUNT(*) FROM pubmed.authorships;
SELECT COUNT(*) FROM pubmed.authors;
```

Run normalization:
```bash
python MDMng/normalize_authors.py --limit 1000
```

### Hook not triggering?

Verify hook integration:

```bash
grep -n "post_ingestion_hook" /ai/opt/jk-ai-suite/apps/sciai/ingestion/runner.py
```

Should call hook after upload stage completes.

---

## Commands Reference

```bash
# Setup automatic processing
./setup_auto_updates.sh --install-cron

# Process incrementally
python incremental_update.py --auto

# Check status
python incremental_update.py --status-only

# Manual operations
python abstract_vectorization.py
python normalize_authors.py

# Full pipeline
./run_full_analytics_pipeline.sh

# Remove cron job
./setup_auto_updates.sh --remove-cron
```

---

## Summary

**MDMng is the metadata processing engine** that:
- Runs automatically after PubMed ingestion
- Vectorizes abstracts for semantic search
- Normalizes author information
- Prepares MeSH term organization
- Makes metadata searchable in the UI

This enables the knowledge base. Actual analytics (clustering, trends, researcher ranking) happens elsewhere in the `research/` directory.
