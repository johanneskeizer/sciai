# Document Upload System

Simple file upload facility for adding documents to SciAI that aren't covered by PubMed or PD monitoring channels.

## Overview

This system allows you to manually upload documents (PDF, TXT, MD, HTML, DOCX) which are:
- Extracted and chunked
- Stored in PostgreSQL (`uploads` schema)
- Embedded and synced to Weaviate (`ClSciAI_Uploads` collection)
- Available for semantic search alongside PubMed papers and PD content

## Supported File Types

- **PDF** - Multi-page documents with text extraction
- **TXT** - Plain text files
- **MD** - Markdown files
- **HTML** - Web pages with HTML parsing
- **DOCX** - Microsoft Word documents

## Architecture

```
Upload File → Extract Text → Chunk → PostgreSQL → Embed → Weaviate
```

### Database Schema

**PostgreSQL (`uploads` schema)**:
- `documents` - Original uploaded files with metadata
- `chunks` - Text chunks for vector search
- `chunk_embeddings` - 768-dim embeddings (S-PubMedBert)
- `weaviate_sync` - Sync tracking

**Weaviate Collection**: `ClSciAI_Uploads`
- Document chunks with embeddings
- Searchable metadata (title, author, tags, filename, type)

## Usage

### Via Web UI (Recommended)

1. Open Streamlit app: `streamlit run app.py`
2. Go to **"Uploads"** panel
3. Upload a file:
   - Choose file (PDF, TXT, MD, HTML, DOCX)
   - Add optional metadata (title, author, tags)
   - Click **"Process & Upload"**
   - Automatically syncs to Weaviate

### Via Command Line

**Upload a document:**
```bash
python process_upload.py /path/to/document.pdf \
  --title "My Research Paper" \
  --author "Jane Smith" \
  --tags "parkinson, treatment, clinical" \
  --user "john"
```

**Sync to Weaviate:**
```bash
python uploads_to_weaviate.py --limit 1000
```

**Create Weaviate schema only:**
```bash
python uploads_to_weaviate.py --create-schema-only
```

**Rebuild entire collection:**
```bash
python uploads_to_weaviate.py --limit 100000
```

## Dependencies

Required Python packages:
- `PyPDF2` - PDF text extraction
- `python-docx` - DOCX parsing
- `beautifulsoup4` - HTML parsing
- `sentence-transformers` - Embeddings
- `weaviate-client` - Vector database

Install:
```bash
pip install PyPDF2 python-docx beautifulsoup4 sentence-transformers weaviate-client
```

## Text Processing

### Chunking Strategy

Documents are split into overlapping chunks:
- **Chunk size**: 1000 characters
- **Overlap**: 200 characters
- **Boundary detection**: Attempts to break at sentence boundaries

This ensures:
- Semantic coherence within chunks
- Context preservation across chunk boundaries
- Optimal embedding quality

### Metadata

Each document can have:
- `title` - Document title
- `author` - Author name
- `tags` - List of tags/keywords
- `uploaded_by` - User who uploaded
- `file_size_bytes` - Original file size
- `page_count` - Number of pages (PDF only)
- `word_count` - Total word count

## File Processing Details

### PDF
- Extracts text from all pages
- Preserves page count
- Uses PyPDF2 for extraction

### DOCX
- Extracts paragraph text
- Maintains paragraph structure

### HTML
- Removes scripts and styles
- Extracts clean text content
- Preserves semantic structure

### TXT/MD
- Direct text reading
- UTF-8 encoding with error handling

## Deduplication

Documents are deduplicated using SHA256 content hashing:
- Same file uploaded twice = same `content_hash`
- Database constraint prevents duplicates
- Upload script reports existing document ID

## Searching Uploaded Content

Once synced to Weaviate, uploaded documents are searchable through:

1. **Research Panel** - Include uploads in semantic search
2. **API/SDK** - Query `ClSciAI_Uploads` collection directly
3. **Multi-collection search** - Search across Papers, PD content, and Uploads

Example search query (Python):
```python
import weaviate

client = weaviate.connect_to_local()
collection = client.collections.get("ClSciAI_Uploads")

results = collection.query.near_text(
    query="treatment approaches for Parkinson's",
    limit=10
)

for obj in results.objects:
    print(f"Title: {obj.properties['title']}")
    print(f"Text: {obj.properties['text'][:200]}...")
```

## Monitoring & Statistics

### Via UI

**Uploads Panel** provides:
- Upload count by file type
- Total chunks and embeddings
- Weaviate sync status
- Recent uploads with metadata

### Via Database

**Document count:**
```sql
SELECT COUNT(*) FROM uploads.documents;
```

**Chunk count:**
```sql
SELECT COUNT(*) FROM uploads.chunks;
```

**Sync status:**
```sql
SELECT
    d.title,
    COUNT(c.chunk_id) as total_chunks,
    COUNT(ws.chunk_id) as synced_chunks
FROM uploads.documents d
LEFT JOIN uploads.chunks c ON c.document_id = d.id
LEFT JOIN uploads.weaviate_sync ws ON ws.chunk_id = c.chunk_id
GROUP BY d.id, d.title;
```

## Troubleshooting

### Upload Issues

**Problem**: PDF extraction fails
- Check if PDF is text-based (not scanned image)
- Scanned PDFs require OCR (not currently supported)
- Try converting to text first

**Problem**: File type not supported
- Supported: PDF, TXT, MD, HTML, DOCX
- Convert unsupported formats before upload

**Problem**: Large file processing slow
- Large PDFs (>100 pages) may take time
- Processing happens synchronously in UI
- Use CLI for batch uploads

### Weaviate Sync Issues

**Problem**: Sync fails with schema error
- Run: `python uploads_to_weaviate.py --create-schema-only`
- Then retry sync

**Problem**: Embeddings not generated
- Check GPU availability
- Model downloads on first run (~400MB)
- CPU fallback is slower but works

## Performance

**Upload Processing**:
- Small files (<10 pages): <5 seconds
- Medium files (10-50 pages): 5-30 seconds
- Large files (50-200 pages): 30-120 seconds

**Embedding & Sync**:
- ~1-2 seconds per chunk (GPU)
- ~5-10 seconds per chunk (CPU)
- Batch processing for efficiency

**Storage**:
- PostgreSQL: ~1KB per chunk (text + metadata)
- Weaviate: ~3KB per chunk (vector + metadata)
- 1000 chunks ≈ 1MB PostgreSQL + 3MB Weaviate

## Future Enhancements

- [ ] OCR support for scanned PDFs
- [ ] Automatic metadata extraction (authors, dates)
- [ ] Batch upload interface
- [ ] File conversion pipeline
- [ ] Version tracking for updated documents
- [ ] Full-text search (PostgreSQL FTS)
- [ ] Document preview in UI

## Integration with Existing Channels

The upload system complements existing data channels:

| Channel | Source | Collection | Use Case |
|---------|--------|------------|----------|
| PubMed | Automated scraping | ClSciAI_Papers | Scientific literature |
| PD Monitoring | Website monitoring | ClSciAI_PDMonitoring | PD-specific news/research |
| **Uploads** | **Manual upload** | **ClSciAI_Uploads** | **Custom documents** |

All three channels:
- Use same embedding model (S-PubMedBert)
- Store in separate Weaviate collections
- Can be searched individually or together
- Share PostgreSQL database for raw data

## Support

For issues:
1. Check UI status messages
2. Review logs for errors
3. Verify database schema exists
4. Test with small sample file first
