# Website Monitoring Refactoring - Complete

## Overview

The website monitoring system has been completely refactored with a cleaner architecture:

**Before**: PD-specific monitoring with mixed PostgreSQL/Weaviate storage
**After**: Generic website monitoring with clear separation of concerns

---

## What Changed

### 1. **Renamed: "PD Monitoring" → "Websites"**
- Menu item in app.py: "Websites"
- Generic terminology throughout
- Same functionality, broader scope

### 2. **New Architecture**

#### **PostgreSQL** (Metadata Only)
- `website_monitoring.websites` - Website configurations
- `website_monitoring.articles` - Article metadata (title, URL, dates)
- **No fulltext content** - keeps database lean

#### **Weaviate** (Content + Vectors)
- `ClSciAI_WebsiteContent` - Fulltext with embeddings
- Complete provenance metadata
- Ready for RAG retrieval

### 3. **New Scripts**

| Old Script | New Script | Purpose |
|-----------|------------|---------|
| `monthly_pd_summary_agent.py` | `scrape_websites.py` | Discover articles (metadata only) |
| `pd_to_weaviate.py` | `website_to_weaviate.py` | Fetch fulltext + embed + upload |
| `pd_content_enhancer.py` | *merged into sync* | Functionality integrated |

### 4. **New Database Schema**

See [schema.sql](schema.sql) for complete schema definition.

Key tables:
- `website_monitoring.websites` - Website configs with selectors
- `website_monitoring.articles` - Article tracking with status fields
- `website_monitoring.scrape_log` - Scraping activity logs

Key views:
- `website_monitoring.recent_articles` - Articles with website info
- `website_monitoring.pending_fulltext` - Articles needing fetch
- `website_monitoring.pending_sync` - Articles ready for Weaviate
- `website_monitoring.website_stats` - Statistics by website

---

## How to Use the New System

### Step 1: Initialize Schema

The schema is auto-initialized on first run, but you can also run manually:

```bash
psql $PG_DSN_SCIAI -f acquisition/websites/schema.sql
```

### Step 2: Configure Websites

Websites are configured in `pd_websites_config.json` (same file, same format).

The scraper automatically syncs config to database on each run.

### Step 3: Run the Pipeline

#### **Option A: Full Pipeline (Recommended)**
```bash
# From UI: Click "Run Full Pipeline"
# Or from CLI:
cd /ai/opt/jk-ai-suite/apps/sciai/acquisition/websites

# Step 1: Scrape websites (discover articles)
python scrape_websites.py

# Step 2: Fetch fulltext and sync to Weaviate
python website_to_weaviate.py --limit 100
```

#### **Option B: Individual Steps**
```bash
# Just scrape for new articles
python scrape_websites.py --limit 5

# Just fetch and sync specific number
python website_to_weaviate.py --limit 50

# Retry previously failed fetches
python website_to_weaviate.py --retry-failed --limit 20
```

---

## Key Improvements

### ✅ **Fulltext Vectorization**
- **Before**: Only ~800 char excerpts embedded
- **After**: Complete fulltext embedded for semantic search

### ✅ **Clear State Tracking**
Article lifecycle:
1. `discovered` → scraper finds article
2. `fulltext_fetched` → content downloaded
3. `synced_to_weaviate` → in vector database

Each state tracked with timestamps and error handling.

### ✅ **Scalable Architecture**
- PostgreSQL: Fast metadata queries, article tracking
- Weaviate: Rich semantic search on fulltext
- No redundant storage

### ✅ **Better Error Handling**
- Fetch failures tracked in `fetch_error` field
- Retry logic with attempt counter
- Failed articles don't block pipeline

### ✅ **Generic Design**
- Not PD-specific
- Add any topic by configuring websites
- Reusable for other monitoring needs

---

## UI Changes

### In Streamlit App

**Menu**: `Websites` (was "PD Monitoring")

**Actions**:
1. **Scrape Websites** - Discover new articles from enabled websites
2. **Fetch & Sync** - Fetch fulltext and upload to Weaviate (with limit control)
3. **Run Full Pipeline** - Complete workflow: Scrape → Fetch → Sync

**Views**:
- **View Recent Articles** - Shows article status (fulltext fetched, synced)
- **Manage Monitored Websites** - Same as before (add/configure websites)
- **Weaviate Collection Stats** - Auto-detects new/old collection

---

## Backward Compatibility

The system maintains backward compatibility:

1. **Old Schema**: App checks for old `pd_monitoring` schema and still displays data
2. **Old Collection**: Weaviate queries try `ClSciAI_WebsiteContent` first, fallback to `ClSciAI_PDMonitoring`
3. **Gradual Migration**: Old data remains accessible while new pipeline runs

---

## Migration Path

### For Existing Data

You have two options:

#### **Option 1: Fresh Start (Recommended)**
- Keep old data for historical reference
- Start fresh with new pipeline
- Old data remains searchable in `ClSciAI_PDMonitoring` collection

#### **Option 2: Migrate Old Data**
```sql
-- Insert old websites into new schema
INSERT INTO website_monitoring.websites (name, url, type, priority, enabled, verify_ssl, selectors)
SELECT DISTINCT
    website_name,
    website_url,
    content_type,
    priority,
    true,
    true,
    '{}'::jsonb
FROM pd_monitoring.website_content
ON CONFLICT (url) DO NOTHING;

-- Insert old articles into new schema
INSERT INTO website_monitoring.articles (website_id, title, url, content_hash, publication_date, discovered_at)
SELECT
    w.id,
    oc.title,
    oc.full_url,
    oc.content_hash,
    oc.publication_date,
    oc.scraped_at
FROM pd_monitoring.website_content oc
JOIN website_monitoring.websites w ON w.url = oc.website_url
ON CONFLICT (content_hash) DO NOTHING;

-- Mark as already synced (they're in old Weaviate collection)
UPDATE website_monitoring.articles
SET synced_to_weaviate = true,
    synced_at = now()
WHERE content_hash IN (SELECT content_hash FROM pd_monitoring.website_content);
```

---

## Monitoring & Statistics

### PostgreSQL Queries

```sql
-- Overall statistics
SELECT * FROM website_monitoring.website_stats;

-- Articles pending fulltext fetch
SELECT * FROM website_monitoring.pending_fulltext LIMIT 10;

-- Articles pending Weaviate sync
SELECT * FROM website_monitoring.pending_sync LIMIT 10;

-- Recent scraping activity
SELECT
    w.name,
    sl.scraped_at,
    sl.articles_found,
    sl.articles_new,
    sl.duration_seconds,
    sl.success
FROM website_monitoring.scrape_log sl
JOIN website_monitoring.websites w ON w.id = sl.website_id
ORDER BY sl.scraped_at DESC
LIMIT 20;

-- Fetch failure rate
SELECT
    COUNT(*) FILTER (WHERE fetch_error IS NOT NULL) as failed,
    COUNT(*) FILTER (WHERE fulltext_fetched) as succeeded,
    COUNT(*) as total
FROM website_monitoring.articles;
```

### Weaviate Queries

```python
import weaviate

client = weaviate.connect_to_local()
collection = client.collections.get("ClSciAI_WebsiteContent")

# Count total vectors
agg = collection.aggregate.over_all(total_count=True)
print(f"Total vectors: {agg.total_count}")

# Search by keyword
results = collection.query.near_text(
    query="alpha-synuclein aggregation",
    limit=5
)

for obj in results.objects:
    print(f"Title: {obj.properties['title']}")
    print(f"Source: {obj.properties['website_name']}")
    print(f"Words: {obj.properties['word_count']}")
    print(f"URL: {obj.properties['url']}\n")

client.close()
```

---

## Troubleshooting

### Articles not syncing to Weaviate?

Check article status:
```sql
SELECT title, fetch_attempts, fetch_error, fulltext_fetched
FROM website_monitoring.articles
WHERE NOT synced_to_weaviate
LIMIT 10;
```

### Fulltext fetch failing?

Common issues:
- Website requires JavaScript (scraper doesn't execute JS)
- Paywalled content
- Changed URL structure
- Bot detection/blocking

Check errors:
```sql
SELECT url, fetch_error
FROM website_monitoring.articles
WHERE fetch_error IS NOT NULL
ORDER BY fetch_attempts DESC;
```

### Scraper finding no articles?

- Check CSS selectors in config
- Website may have changed HTML structure
- Try viewing website source to verify selectors

Test individual website:
```bash
python scrape_websites.py --limit 1
```

---

## Files Reference

### New Files
- `schema.sql` - PostgreSQL schema definition
- `scrape_websites.py` - Article discovery scraper
- `website_to_weaviate.py` - Fulltext fetch + Weaviate sync
- `REFACTORING_SCHEMA.md` - Architecture documentation
- `REFACTORING_COMPLETE.md` - This file

### Modified Files
- `app.py` - UI updated (lines 112, 543-810)

### Unchanged Files
- `pd_websites_config.json` - Same format, same usage

### Deprecated Files (can be archived)
- `monthly_pd_summary_agent.py` - Replaced by `scrape_websites.py`
- `pd_to_weaviate.py` - Replaced by `website_to_weaviate.py`
- `pd_content_enhancer.py` - Functionality merged into sync script
- `run_pd_pipeline.sh` - Needs updating for new scripts
- `view_pd_summaries.py` - Old schema viewer

---

## Next Steps

1. ✅ **Test the Pipeline**
   ```bash
   # From UI or CLI
   python scrape_websites.py
   python website_to_weaviate.py --limit 10
   ```

2. ✅ **Verify Weaviate**
   - Check Streamlit UI: "Get Collection Stats"
   - Verify fulltext is stored (not just excerpts)

3. ✅ **Test RAG Queries**
   - Use Research panel to ask questions
   - Verify citations include full article context

4. ⏳ **Schedule Automation** (optional)
   ```cron
   # Weekly website scraping
   0 3 * * 0 /usr/bin/python3 /ai/opt/jk-ai-suite/apps/sciai/acquisition/websites/scrape_websites.py

   # Daily fulltext sync
   0 4 * * * /usr/bin/python3 /ai/opt/jk-ai-suite/apps/sciai/acquisition/websites/website_to_weaviate.py --limit 100
   ```

5. ⏳ **Archive Old Scripts** (when confident)
   ```bash
   mkdir -p archived
   mv monthly_pd_summary_agent.py archived/
   mv pd_to_weaviate.py archived/
   mv pd_content_enhancer.py archived/
   ```

---

## Questions?

- Architecture: See [REFACTORING_SCHEMA.md](REFACTORING_SCHEMA.md)
- Schema: See [schema.sql](schema.sql)
- Config: See [pd_websites_config.json](pd_websites_config.json)
- Issues: Check PostgreSQL logs and fetch_error field

**Status**: ✅ Refactoring Complete - Ready for Testing
