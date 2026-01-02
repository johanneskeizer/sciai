"""
SciAI (Scientific AI) Weaviate schemas.

Collections:
1. ClSciAI_Papers: PubMed papers (permanent, curated)
2. ClSciAI_Web: Web content from PD monitoring sites (temporary, replaced monthly)

Design rationale:
- Separate collections allow independent lifecycle management
- Papers are permanent research literature
- Web content is ephemeral monitoring data with monthly replacement
"""

SCIAI_SCHEMAS = {
    "papers": {
        "class_name": "ClSciAI_Papers",
        "description": "Scientific paper chunks from PubMed with embeddings",
        "vectorizer": "none",
        "properties": [
            {
                "name": "chunk_id",
                "type": "int",
                "description": "Unique chunk identifier from ops.chunks",
            },
            {
                "name": "paper_id",
                "type": "int",
                "description": "Paper ID from pubmed.papers",
            },
            {
                "name": "pmid",
                "type": "text",
                "description": "PubMed ID (PMID)",
            },
            {
                "name": "text",
                "type": "text",
                "description": "Chunk text content",
            },
            {
                "name": "section",
                "type": "text",
                "description": "Section name (abstract, introduction, methods, results, discussion)",
            },
            {
                "name": "token_len",
                "type": "int",
                "description": "Approximate token count",
            },
            {
                "name": "paper_title",
                "type": "text",
                "description": "Full paper title",
            },
            {
                "name": "journal",
                "type": "text",
                "description": "Journal name",
            },
            {
                "name": "year",
                "type": "int",
                "description": "Publication year",
            },
            {
                "name": "mesh_terms",
                "type": "text[]",
                "description": "MeSH medical subject headings",
            },
        ],
    },
    "web": {
        "class_name": "ClSciAI_Web",
        "description": "Web content from Parkinson's Disease monitoring websites",
        "vectorizer": "none",
        "properties": [
            {
                "name": "content_hash",
                "type": "text",
                "description": "Unique content identifier",
            },
            {
                "name": "chunk_id",
                "type": "int",
                "description": "Chunk sequence number for this content",
            },
            {
                "name": "text",
                "type": "text",
                "description": "Chunk text content",
            },
            {
                "name": "website_name",
                "type": "text",
                "description": "Source website (e.g., Parkinson's Foundation, Michael J Fox Foundation)",
            },
            {
                "name": "url",
                "type": "text",
                "description": "Source URL",
            },
            {
                "name": "title",
                "type": "text",
                "description": "Article/page title",
            },
            {
                "name": "content_type",
                "type": "text",
                "description": "Type: news, research_update, clinical_trial, resource",
            },
            {
                "name": "publication_date",
                "type": "date",
                "description": "Publication date (RFC3339)",
            },
            {
                "name": "scraped_at",
                "type": "date",
                "description": "Scrape timestamp",
            },
            {
                "name": "topics",
                "type": "text[]",
                "description": "Extracted topics/keywords",
            },
            {
                "name": "token_len",
                "type": "int",
                "description": "Approximate token count",
            },
        ],
    },
}

# Collection name constants
COLLECTION_PAPERS = "ClSciAI_Papers"
COLLECTION_WEB = "ClSciAI_Web"

__all__ = ["SCIAI_SCHEMAS", "COLLECTION_PAPERS", "COLLECTION_WEB"]
