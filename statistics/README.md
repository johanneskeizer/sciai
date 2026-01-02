# SciAI Statistics Module

This module provides statistics and monitoring for the SciAI Weaviate vector database and PostgreSQL ingestion pipeline.

## Usage

### Command Line

Get human-readable statistics:
```bash
python statistics/weaviate_stats.py
```

Get JSON output (for programmatic use):
```bash
python statistics/weaviate_stats.py --json
```

Specify a different collection:
```bash
python statistics/weaviate_stats.py --class MyCollection
```

### Streamlit UI

Access the Statistics panel from the main SciAI app:
1. Run `streamlit run app.py`
2. Select "Statistics" from the sidebar menu
3. View Weaviate collection statistics and PostgreSQL database stats

## What It Shows

### Weaviate Statistics
- **Total Vectors**: Number of embedded chunks in the collection
- **Vector Dimension**: Dimension of embedding vectors (768 for S-PubMedBert)
- **Storage Usage**: Estimated storage breakdown:
  - Vector data (raw float32 arrays)
  - HNSW index overhead (~25%)
  - Metadata (text, properties, ~500 bytes/object)
- **Properties**: List of all stored properties
- **Replication Factor**: Number of replicas

### Database Statistics (PostgreSQL)
- **Papers**: Total papers in pubmed.papers
- **Chunks**: Total text chunks in ops.chunks
- **Embeddings**: Total embeddings in ops.chunk_embeddings
- **Synced to Weaviate**: Chunks marked as uploaded
- **Fulltexts**: Papers with downloaded fulltext
- **Fulltext Coverage**: Percentage of papers with fulltext

## Storage Estimation

The storage estimates are calculated as:
- **Vector Data**: `total_objects × vector_dimension × 4 bytes` (float32)
- **Index Overhead**: ~25% of vector data (HNSW index structure)
- **Metadata**: ~500 bytes per object (text, properties, IDs)

These are estimates and actual storage may vary based on:
- Text length variation
- HNSW index configuration
- Compression
- Weaviate internal structures
