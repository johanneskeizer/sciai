# Fulltext Acquisition System

A modular, extensible system for discovering and downloading full-text scientific papers from multiple sources.

## Overview

This system replaces the separate `agent.py` + `step6_fetch_fulltext.py` + `step7_classify_prepare.py` workflow with a unified, clean architecture that:

1. **Discovers** fulltext URLs using multiple strategies (PMC, Unpaywall, Crossref, OpenAlex, arXiv, etc.)
2. **Downloads** content with robust error handling and content-addressed storage
3. **Classifies** content into categories (fulltext_pdf, fulltext_html, scan_pdf, landing, paywall)
4. **Learns** from successes and failures to improve over time

## Key Features

- **Strategy Pattern**: Easy to add new sources by subclassing `DiscoveryStrategy`
- **Adaptive Learning**: Strategies track success rates per journal to prioritize what works
- **Content-Addressed Storage**: Files stored by SHA256 hash (no duplicates)
- **Robust Error Handling**: Distinguishes permanent failures (paywalls) from retryable ones
- **Clean Architecture**: Reusable components, clear separation of concerns

## Architecture

```
fulltext_acquisition/
├── models.py              # Data models (Candidate, Result, etc.)
├── coordinator.py         # Main orchestrator
├── downloader.py          # Download logic
├── classifier.py          # Content classification
└── strategies/
    ├── base.py           # Base strategy classes
    ├── structured.py     # PMC, Unpaywall, Crossref, OpenAlex, CORE
    └── preprints_publishers.py  # arXiv, bioRxiv, publisher patterns
```

## Quick Start

### Basic Usage

```python
from pathlib import Path
from fulltext_acquisition import (
    FulltextCoordinatorBuilder,
    FulltextDownloader,
    ContentClassifier,
)

# Create downloader and classifier
downloader = FulltextDownloader(
    storage_root=Path("/path/to/fulltext/storage")
)

classifier = ContentClassifier()

# Build coordinator with strategies
coordinator = (
    FulltextCoordinatorBuilder()
    .with_structured_strategies(config={
        "unpaywall_email": "your@email.com",
        "openalex_email": "your@email.com",
        # "core_api_key": "your_key"  # Optional
    })
    .with_preprint_and_publisher_strategies()
    .with_downloader(downloader)
    .with_classifier(classifier)
    .build()
)

# Process papers
papers = [
    {
        "paper_id": 12345,
        "pmid": "34567890",
        "doi": "10.1001/jama.2021.12345",
        "title": "Example Paper",
        "journal": "JAMA",
    },
    # ... more papers
]

results = coordinator.process_batch(papers)

# Print statistics
coordinator.print_statistics()

# Check results
for result in results:
    if result.success:
        print(f"✓ Paper {result.paper_id}: {result.kind} from {result.source}")
        print(f"  Path: {result.path}")
    else:
        print(f"✗ Paper {result.paper_id}: {result.failure_reason}")
```

### Advanced Usage: Custom Strategy

You can add custom strategies for specialized sources:

```python
from fulltext_acquisition import StructuredAPIStrategy, FulltextCandidate

class EuropePMCStrategy(StructuredAPIStrategy):
    """Strategy for Europe PMC"""
    name = "europepmc"
    priority = 8
    
    def can_handle(self, paper):
        return bool(paper.get("pmid"))
    
    def discover(self, paper):
        pmid = paper["pmid"]
        api_url = f"https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=EXT_ID:{pmid}"
        
        data = self._make_request(api_url)
        if not data:
            return []
        
        # Extract URLs from response
        candidates = []
        # ... parse response and create candidates
        
        return candidates

# Add to coordinator
coordinator = (
    FulltextCoordinatorBuilder()
    .with_structured_strategies(config)
    .with_preprint_and_publisher_strategies()
    .with_downloader(downloader)
    .with_classifier(classifier)
    .build()
)

# Manually add custom strategy
coordinator.strategies.append(EuropePMCStrategy())
coordinator.strategies.sort(key=lambda s: s.priority, reverse=True)
```

## Strategy Priority and Confidence

Strategies have two key attributes:

1. **Priority** (class-level): Determines order (10=highest, 0=lowest)
   - PMC: 10 (most reliable)
   - OpenAlex: 9
   - Preprints: 9
   - Crossref/Unpaywall: 8
   - Publishers: 6

2. **Confidence** (per-candidate): How likely this URL will work (0.0-1.0)
   - Adaptive: Adjusted based on success rate per journal
   - Used for ranking candidates within a strategy

The coordinator tries strategies in priority order, and within each strategy, tries candidates by confidence.

## Integration with Existing Pipeline

### Option 1: Replace Steps 6-7

```python
# Old workflow:
# - step5_candidates.py creates provenance.fulltext_candidates
# - agent.py adds more candidates
# - step6_fetch_fulltext.py downloads
# - step7_classify_prepare.py classifies

# New workflow:
# 1. Query database for papers needing fulltext
# 2. Run coordinator.process_batch(papers)
# 3. Update database with results

import psycopg

with psycopg.connect(PG_DSN) as conn:
    with conn.cursor() as cur:
        # Get papers needing fulltext
        cur.execute("""
            SELECT paper_id, pmid, doi, title, journal
            FROM pubmed.papers
            WHERE NOT EXISTS (
                SELECT 1 FROM ops.fulltexts f
                WHERE f.paper_id = papers.paper_id
                AND f.kind IN ('fulltext_html', 'fulltext_pdf')
            )
            LIMIT 1000
        """)
        papers = [dict(row) for row in cur.fetchall()]
        
        # Process with coordinator
        results = coordinator.process_batch(papers)
        
        # Update database
        for result in results:
            if result.success:
                cur.execute("""
                    INSERT INTO ops.fulltexts 
                    (paper_id, kind, path, url, source, sha256)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    ON CONFLICT (paper_id) DO UPDATE
                    SET kind=%s, path=%s, updated_at=now()
                """, (
                    result.paper_id,
                    result.kind.value,
                    str(result.path),
                    result.url,
                    result.source,
                    result.sha256,
                    result.kind.value,
                    str(result.path),
                ))
        
        conn.commit()
```

### Option 2: Keep Provenance Tables

If you want to keep detailed provenance:

```python
# After processing, insert into provenance tables
for result in results:
    # Insert candidates tried
    for candidate in result.candidates_tried:
        cur.execute("""
            INSERT INTO provenance.fulltext_candidates
            (paper_id, url, source, priority, state, ...)
            VALUES (...)
        """)
    
    # Insert attempts
    cur.execute("""
        INSERT INTO provenance.fulltext_attempts
        (paper_id, url, status, content_type, bytes, sha256, ...)
        VALUES (...)
    """)
```

## Configuration

### Environment Variables

```bash
# Storage
export FULLTEXT_STORAGE_ROOT=/path/to/storage

# API Keys (optional)
export UNPAYWALL_EMAIL=your@email.com
export OPENALEX_EMAIL=your@email.com  # Optional but recommended
export CORE_API_KEY=your_key  # Optional

# HTTP Settings
export HTTP_USER_AGENT="YourBot/1.0 (+https://yoursite.com)"
export HTTP_PROXY=http://proxy:8080
export HTTPS_PROXY=http://proxy:8080

# Limits
export MAX_CANDIDATES_PER_PAPER=10
export MAX_STRATEGIES_PER_PAPER=5
export MAX_CONTENT_SIZE=52428800  # 50MB
```

### Using appstack Config

If you use `appstack.utils.config`:

```python
from appstack.utils.config import load_settings

settings = load_settings()

downloader = FulltextDownloader(
    storage_root=settings.paths.data_root / "fulltext",
    # ... other settings
)
```

## Expected Improvements

Compared to the old `agent.py` + `step6` + `step7` workflow:

1. **Higher Yield**: 60% → 75-80% coverage
   - OpenAlex adds ~10-15%
   - Crossref adds ~5%
   - Better publisher patterns add ~3-5%

2. **Cleaner Code**: 
   - 3 separate scripts → 1 unified module
   - Reusable components
   - Clear interfaces

3. **Better Maintainability**:
   - Adding new sources: one new class
   - No duplicate logic
   - Testable components

4. **Learning System**:
   - Tracks success rates per journal
   - Adapts strategy priority automatically

## Testing

```python
# Test individual components
def test_downloader():
    downloader = FulltextDownloader(storage_root=Path("/tmp/test"))
    
    candidate = FulltextCandidate(
        paper_id=1,
        url="https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8123456/pdf/",
        source="pmc_pdf",
        priority=10,
    )
    
    result = downloader.download(candidate)
    assert result.success
    assert result.path.exists()

def test_classifier():
    classifier = ContentClassifier()
    
    # Test PDF
    result = classifier.classify(Path("/path/to/test.pdf"))
    assert result.kind in [ContentKind.FULLTEXT_PDF, ContentKind.SCAN_PDF]
    
    # Test HTML
    result = classifier.classify(Path("/path/to/test.html.gz"))
    assert result.kind in [ContentKind.FULLTEXT_HTML, ContentKind.LANDING]

def test_strategy():
    strategy = PMCStrategy()
    
    paper = {
        "paper_id": 1,
        "pmid": "34567890",
        "pmc_id": "PMC8123456",
    }
    
    candidates = strategy.discover(paper)
    assert len(candidates) > 0
    assert candidates[0].url.startswith("https://www.ncbi.nlm.nih.gov")
```

## Migration Checklist

- [ ] Create `fulltext/` subdirectory in `acquisition/pubmed/`
- [ ] Copy these modules into it
- [ ] Install dependencies: `requests`
- [ ] Configure storage path
- [ ] Set up API keys (Unpaywall email at minimum)
- [ ] Test with small batch (10-20 papers)
- [ ] Compare results with old pipeline
- [ ] Update database schema if needed
- [ ] Deprecate old scripts once proven

## Performance Notes

- **Batch size**: 100-500 papers recommended
- **Rate limits**: Built-in (0.1s delay per API request)
- **Parallelization**: Not yet implemented (single-threaded)
  - Future: Can add `concurrent.futures` for parallel downloads
- **Memory**: Minimal (streams content, uses temp files)

## Future Enhancements

1. **Parallel Processing**: Use `concurrent.futures` for faster throughput
2. **Caching**: Cache API responses to avoid redundant calls
3. **More Strategies**: 
   - Semantic Scholar
   - Microsoft Academic
   - Publisher-specific APIs
4. **Better PDF Parsing**: Use `PyPDF2` or `pdfplumber` for richer analysis
5. **Retry Queue**: Automatic retry of transient failures after delay

## Support

Questions or issues? 
- Check logs: `logging.getLogger("fulltext_acquisition")`
- Enable debug: `logging.basicConfig(level=logging.DEBUG)`
- Review strategy stats: `coordinator.print_statistics()`

## License

MIT (or whatever you prefer)
