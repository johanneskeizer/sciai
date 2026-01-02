# Website Monitoring Refactoring Schema

## Architecture Overview

### PostgreSQL (Metadata Storage)
- **Purpose**: Store website configurations and article metadata only
- **No fulltext content** - keeps database lean
- **Fast queries** for article lists, tracking, statistics

### Weaviate (Content Storage + Vector Search)
- **Purpose**: Store fulltext content with embeddings
- **Complete provenance** metadata for citation
- **Direct RAG retrieval** without joining external databases

---

## PostgreSQL Schema Design

### Table: `website_monitoring.websites`
```sql
CREATE SCHEMA IF NOT EXISTS website_monitoring;

CREATE TABLE IF NOT EXISTS website_monitoring.websites (
    id SERIAL PRIMARY KEY,
    name TEXT NOT NULL,
    url TEXT NOT NULL,
    type TEXT NOT NULL,  -- research, news, foundation, clinical_trials
    priority INT NOT NULL DEFAULT 5,
    enabled BOOLEAN NOT NULL DEFAULT true,
    verify_ssl BOOLEAN NOT NULL DEFAULT true,
    selectors JSONB,  -- CSS selectors configuration
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_scraped_at TIMESTAMPTZ,
    UNIQUE(url)
);

CREATE INDEX idx_websites_enabled ON website_monitoring.websites(enabled);
CREATE INDEX idx_websites_type ON website_monitoring.websites(type);
```

### Table: `website_monitoring.articles`
```sql
CREATE TABLE IF NOT EXISTS website_monitoring.articles (
    id BIGSERIAL PRIMARY KEY,
    website_id INT NOT NULL REFERENCES website_monitoring.websites(id),
    title TEXT NOT NULL,
    url TEXT NOT NULL,
    content_hash TEXT NOT NULL,  -- SHA256 of URL for deduplication
    publication_date DATE,
    discovered_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    fulltext_fetched BOOLEAN NOT NULL DEFAULT false,
    fulltext_fetched_at TIMESTAMPTZ,
    synced_to_weaviate BOOLEAN NOT NULL DEFAULT false,
    synced_at TIMESTAMPTZ,
    fetch_error TEXT,  -- Store error if fulltext fetch failed
    UNIQUE(content_hash)
);

CREATE INDEX idx_articles_website ON website_monitoring.articles(website_id);
CREATE INDEX idx_articles_discovered ON website_monitoring.articles(discovered_at DESC);
CREATE INDEX idx_articles_fulltext ON website_monitoring.articles(fulltext_fetched);
CREATE INDEX idx_articles_synced ON website_monitoring.articles(synced_to_weaviate);
CREATE INDEX idx_articles_hash ON website_monitoring.articles(content_hash);
```

### Table: `website_monitoring.scrape_log` (Optional - for monitoring)
```sql
CREATE TABLE IF NOT EXISTS website_monitoring.scrape_log (
    id BIGSERIAL PRIMARY KEY,
    website_id INT NOT NULL REFERENCES website_monitoring.websites(id),
    scraped_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    articles_found INT NOT NULL DEFAULT 0,
    articles_new INT NOT NULL DEFAULT 0,
    success BOOLEAN NOT NULL,
    error_message TEXT
);

CREATE INDEX idx_scrape_log_website ON website_monitoring.scrape_log(website_id);
CREATE INDEX idx_scrape_log_time ON website_monitoring.scrape_log(scraped_at DESC);
```

---

## Weaviate Schema Design

### Collection: `ClSciAI_WebsiteContent`
(Renamed from ClSciAI_PDMonitoring for generic use)

```python
{
    "name": "ClSciAI_WebsiteContent",
    "description": "Website monitoring content with fulltext and embeddings",
    "vectorizer_config": Configure.Vectorizer.none(),  # Custom embeddings
    "properties": [
        # Provenance
        Property(name="article_id", data_type=DataType.INT),  # FK to PG
        Property(name="content_hash", data_type=DataType.TEXT),
        Property(name="website_name", data_type=DataType.TEXT),
        Property(name="website_url", data_type=DataType.TEXT),
        Property(name="website_type", data_type=DataType.TEXT),

        # Article metadata
        Property(name="title", data_type=DataType.TEXT),
        Property(name="url", data_type=DataType.TEXT),
        Property(name="publication_date", data_type=DataType.DATE),
        Property(name="discovered_at", data_type=DataType.DATE),

        # Content (for vectorization and retrieval)
        Property(name="fulltext", data_type=DataType.TEXT),  # Full article content
        Property(name="word_count", data_type=DataType.INT),

        # AI-enhanced metadata (optional)
        Property(name="summary", data_type=DataType.TEXT),
        Property(name="key_points", data_type=DataType.TEXT_ARRAY),
        Property(name="topics", data_type=DataType.TEXT_ARRAY),

        # Metadata
        Property(name="priority", data_type=DataType.INT),
        Property(name="fetched_at", data_type=DataType.DATE),
    ]
}
```

**Key Differences from Old Schema:**
1. `fulltext` field replaces limited `content_text` excerpt
2. `article_id` links back to PostgreSQL for metadata
3. Removed `content_id` (was PG id of excerpt table)
4. Added `word_count` for quality filtering
5. Cleaner separation of concerns

---

## Data Flow

### 1. Scraping Phase
```
monthly_website_scraper.py
    ↓
Load websites from website_monitoring.websites (enabled=true)
    ↓
For each website:
    - Scrape article listings (title + URL + date)
    - Generate content_hash from URL
    - INSERT into website_monitoring.articles (if not exists)
    - Mark website.last_scraped_at
    ↓
Log scrape results to scrape_log
```

### 2. Fulltext Fetch + Weaviate Sync Phase
```
website_to_weaviate.py
    ↓
SELECT articles WHERE fulltext_fetched=false AND synced_to_weaviate=false
    ↓
For each article:
    - Fetch fulltext from article.url
    - Generate embedding from fulltext
    - Upload to Weaviate with all metadata
    - UPDATE articles SET fulltext_fetched=true, synced_to_weaviate=true
    ↓
Handle fetch errors gracefully (store in fetch_error field)
```

### 3. Research/RAG Query
```
User question → Weaviate semantic search
    ↓
Returns: fulltext + provenance (website_name, url, title, date)
    ↓
LLM generates answer with citations
```

---

## Benefits of New Architecture

1. **PostgreSQL Stays Lean**
   - No large text fields
   - Fast metadata queries
   - Easy tracking and statistics

2. **Weaviate Contains Everything for RAG**
   - No joins needed during retrieval
   - Fulltext available immediately
   - Complete citation information

3. **Clear State Management**
   - Track: discovered → fulltext_fetched → synced
   - Retry failed fetches separately
   - No duplicate work

4. **Scalable**
   - PostgreSQL: millions of article refs (small)
   - Weaviate: embedding cost paid once per article
   - Can reprocess/re-embed without re-scraping

5. **Generic Design**
   - Not PD-specific
   - Any topic via website configuration
   - Easy to add new sources

---

## Migration Strategy

### For Existing Data:
1. Keep old `pd_monitoring` schema (read-only)
2. Create new `website_monitoring` schema
3. Migrate websites from config → `websites` table
4. Migrate articles from `website_content` → `articles` table
5. Keep existing Weaviate collection (backward compatible)
6. New scrapes use new pipeline
7. Eventually archive old schema

### No Data Loss:
- Old vectors remain searchable
- New pipeline runs in parallel
- Gradual transition over time
