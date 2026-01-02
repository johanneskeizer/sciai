# Parkinson's Disease Monitoring System

Automated monthly monitoring of Parkinson's Disease (PD) research, clinical trials, and news from multiple sources, with semantic search capabilities via Weaviate.

## Overview

This system provides:
- **Automated web scraping** of 10+ PD information sources (foundations, research sites, news)
- **PostgreSQL storage** for raw content and summaries
- **Weaviate integration** for semantic search across PD content
- **AI-generated summaries** using DeepSeek
- **Web UI** for management and monitoring

## Architecture

```
PD Websites → Scraper → PostgreSQL → Weaviate
                ↓
          Monthly Summaries
```

### Components

1. **`monthly_pd_summary_agent.py`** - Main scraper that collects content from configured websites
2. **`pd_to_weaviate.py`** - Syncs PostgreSQL content to Weaviate with embeddings
3. **`pd_websites_config.json`** - Configurable list of monitored websites
4. **`pd_content_enhancer.py`** - Fetches full article content and generates summaries
5. **`run_pd_pipeline.sh`** - Automation script for scheduled runs
6. **UI Integration** - Streamlit interface in `app.py` (PD Monitoring panel)

## Database Schema

### PostgreSQL (`pd_monitoring` schema)

**`website_content`** - Scraped articles
- id, website_name, website_url, content_type
- title, content_text, full_url
- publication_date, scraped_at, content_hash
- priority

**`article_details`** - Enhanced content
- content_hash (FK), full_content, summary
- key_points (JSONB), topics (JSONB)
- word_count, reading_time_minutes

**`monthly_summaries`** - AI-generated monthly summaries
- summary_month, summary_text, key_findings (JSONB)
- website_count, content_count, generated_at

**`weaviate_sync`** - Tracking table
- content_hash (PK), synced_at

### Weaviate Collection

**`ClSciAI_PDMonitoring`** - Vector searchable PD content
- content_id, content_hash, website_name, website_type
- title, content_text, full_url
- publication_date, scraped_at, priority
- summary, key_points, topics
- text (combined for embedding)
- Vector dimension: 768 (S-PubMedBert)

## Usage

### Web UI (Recommended)

1. Open Streamlit app: `streamlit run app.py`
2. Go to "PD Monitoring" panel
3. Use buttons to:
   - **Scrape PD Sources** - Collect new content
   - **Sync to Weaviate** - Upload to vector DB
   - **Run Full Pipeline** - Both in sequence
   - **Manage Websites** - Add/remove sources
   - **View Recent Content** - Browse scraped articles

### Command Line

**Scrape websites:**
```bash
python monthly_pd_summary_agent.py
```

**Sync to Weaviate:**
```bash
python pd_to_weaviate.py --limit 1000
```

**Run full pipeline:**
```bash
./run_pd_pipeline.sh
```

**Create Weaviate schema only:**
```bash
python pd_to_weaviate.py --create-schema-only
```

**Rebuild entire Weaviate collection:**
```bash
python pd_to_weaviate.py --rebuild --limit 10000
```

## Automation

### Monthly Cron Job

Add to crontab to run on the 1st of each month at 2 AM:

```bash
crontab -e
```

Add line:
```
0 2 1 * * /ai/opt/jk-ai-suite/apps/sciai/acquisition/websites/run_pd_pipeline.sh
```

### Custom Schedule

The pipeline can run as frequently as daily or weekly:

```bash
# Weekly (every Sunday at 3 AM)
0 3 * * 0 /ai/opt/jk-ai-suite/apps/sciai/acquisition/websites/run_pd_pipeline.sh

# Daily (every day at 4 AM)
0 4 * * * /ai/opt/jk-ai-suite/apps/sciai/acquisition/websites/run_pd_pipeline.sh
```

## Managing Websites

### Via UI

1. Go to PD Monitoring panel
2. Expand "Manage Monitored Websites"
3. Fill form to add new website
4. Submit to save

### Via Configuration File

Edit `pd_websites_config.json`:

```json
{
  "websites": [
    {
      "name": "My PD Source",
      "url": "https://example.com/pd-news",
      "type": "news",
      "priority": 7,
      "enabled": true,
      "verify_ssl": true,
      "selectors": {
        "articles": ".news-item, article",
        "title": "h2, .title",
        "date": ".date, time",
        "content": ".content, p",
        "link": "a"
      }
    }
  ],
  "settings": {
    "batch_size": 50,
    "request_timeout": 30,
    "auto_sync_to_weaviate": true
  }
}
```

### CSS Selectors

The scraper uses CSS selectors to extract content. Common patterns:

- **Articles**: `article`, `.post`, `.news-item`, `.card`
- **Title**: `h1`, `h2`, `h3`, `.title`, `.entry-title`
- **Date**: `.date`, `time`, `.post-date`, `[datetime]`
- **Content**: `.content`, `.excerpt`, `.summary`, `p`
- **Link**: `a`, `.read-more`

For RSS/XML feeds, use XML element names: `item`, `title`, `description`, `link`, `pubDate`

## Environment Variables

Required:
- `PG_DSN` or `PG_DSN_SCIAI` - PostgreSQL connection string
- `DEEPSEEK_API_KEY` - For AI summaries (optional)

Optional:
- `PD_BATCH_SIZE` - Batch size for processing (default: 50)
- `PD_TIMEOUT` - Request timeout in seconds (default: 30)
- `PD_SUMMARY_MODEL` - AI model for summaries (default: "deepseek-chat")
- `EMBED_MODEL_NAME` - Embedding model (default: "pritamdeka/S-PubMedBert-MS-MARCO")

## Monitored Sources

Current default sources (10 websites):

**Foundations (4):**
- Michael J. Fox Foundation
- Parkinson's Foundation
- American Parkinson Disease Association
- Parkinson's UK

**Research (2):**
- PubMed PD Latest (RSS)
- NIH NINDS PD Updates

**Clinical Trials (1):**
- ClinicalTrials.gov PD (RSS)

**News (3):**
- Medical News Today - PD
- Science Daily PD News
- Davis Phinney Foundation

## Troubleshooting

### Scraping Issues

**Problem**: No articles found
- Check CSS selectors in config
- Website may have changed structure
- Try viewing source HTML to identify correct selectors

**Problem**: SSL errors
- Set `verify_ssl: false` in config for that website

**Problem**: Blocked by website
- Increase `scrape_delay` in settings
- Check if website allows scraping (robots.txt)

### Weaviate Sync Issues

**Problem**: Collection doesn't exist
- Run: `python pd_to_weaviate.py --create-schema-only`

**Problem**: Duplicates
- Uses content_hash for deduplication
- Check if hash generation is consistent

### Database Issues

**Problem**: Schema errors
- Run monthly_pd_summary_agent.py once to create schema
- Or manually run DDL from script

## Performance

**Scraping**: ~1-2 minutes for 10 websites (with 1s delay)
**Embedding**: ~5-10 seconds per 100 articles (GPU)
**Upload**: ~2-3 seconds per 100 vectors
**Total Pipeline**: 3-5 minutes for ~100-200 new articles

## Future Enhancements

- [ ] Support for dynamic JavaScript sites (Selenium/Playwright)
- [ ] Multi-language support
- [ ] Custom scraping rules per website
- [ ] Alerting for important developments
- [ ] Integration with email notifications
- [ ] Automatic website addition via discovery

## Support

For issues or questions:
1. Check logs in `/tmp/pd_pipeline_*.log`
2. Review database content via UI
3. Test individual components separately
4. Check Weaviate collection stats via UI
