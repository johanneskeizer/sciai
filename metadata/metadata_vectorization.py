#!/usr/bin/env python3
"""
metadata_vectorization.py - Vectorize paper metadata to ClSciAI_Metadata collection

ARCHITECTURE (NEW):
- ClSciAI_Metadata: ONE vector per paper (title + abstract + MeSH) - for overview search
- ClSciAI_Fulltext: Multiple chunks per paper from fulltext - for deep search

This script manages ClSciAI_Metadata. It does NOT create chunks in ops.chunks.
Instead, it creates vectors directly in Weaviate with rich metadata properties.

Usage:
    python metadata_vectorization.py --limit 1000      # Process up to 1000 papers
    python metadata_vectorization.py --dry-run        # Preview only
    python metadata_vectorization.py --status         # Show current status
    python metadata_vectorization.py --recreate       # Recreate collection from scratch
"""
import os
import sys
from pathlib import Path
from typing import List, Dict, Any, Set
import logging
import uuid


from store import db as dbh
from store import weav as weav_store
from _infra.config import load_settings
from sentence_transformers import SentenceTransformer
import weaviate
from weaviate.classes.config import Configure, Property, DataType

settings = load_settings()

EMBED_MODEL_NAME = os.getenv("EMBED_MODEL_NAME", "pritamdeka/S-PubMedBert-MS-MARCO")
COLLECTION_NAME = os.getenv("WEAVIATE_CLASS_SCIAI_METADATA", "ClSciAI_Metadata")

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("MetadataVectorization")


# =============================================================================
# COLLECTION MANAGEMENT
# =============================================================================

def create_metadata_collection(client, force_recreate: bool = False) -> bool:
    """
    Create ClSciAI_Metadata collection if it doesn't exist.
    
    Args:
        client: Weaviate client
        force_recreate: Delete and recreate if exists
        
    Returns True if collection exists/created successfully.
    """
    if client.collections.exists(COLLECTION_NAME):
        if force_recreate:
            logger.warning(f"Deleting existing collection '{COLLECTION_NAME}'...")
            client.collections.delete(COLLECTION_NAME)
        else:
            logger.info(f"Collection '{COLLECTION_NAME}' already exists")
            return True
    
    logger.info(f"Creating collection '{COLLECTION_NAME}'...")
    
    try:
        client.collections.create(
            name=COLLECTION_NAME,
            description="Paper metadata - ONE vector per paper (title+abstract+MeSH)",
            
            vectorizer_config=Configure.Vectorizer.none(),
            
            vector_index_config=Configure.VectorIndex.hnsw(
                distance_metric=weaviate.classes.config.VectorDistances.COSINE,
                ef_construction=128,
                max_connections=64,
            ),
            
            properties=[
                Property(
                    name="paper_id",
                    data_type=DataType.INT,
                    description="Internal paper ID from PostgreSQL",
                    index_filterable=True,
                ),
                Property(
                    name="pmid",
                    data_type=DataType.TEXT,
                    description="PubMed ID",
                    index_searchable=True,
                    index_filterable=True,
                ),
                Property(
                    name="title",
                    data_type=DataType.TEXT,
                    description="Paper title",
                    index_searchable=True,
                ),
                Property(
                    name="abstract",
                    data_type=DataType.TEXT,
                    description="Paper abstract",
                    index_searchable=True,
                ),
                Property(
                    name="year",
                    data_type=DataType.INT,
                    description="Publication year",
                    index_filterable=True,
                ),
                Property(
                    name="journal",
                    data_type=DataType.TEXT,
                    description="Journal name",
                    index_filterable=True,
                ),
                Property(
                    name="mesh_terms",
                    data_type=DataType.TEXT_ARRAY,
                    description="MeSH terms (descriptors)",
                    index_filterable=True,
                    index_searchable=True,
                ),
                Property(
                    name="authors",
                    data_type=DataType.TEXT_ARRAY,
                    description="Author names",
                    index_filterable=True,
                ),
                Property(
                    name="has_fulltext",
                    data_type=DataType.BOOL,
                    description="Whether fulltext is available in ClSciAI_Fulltext",
                    index_filterable=True,
                ),
            ]
        )
        logger.info(f"✓ Created collection '{COLLECTION_NAME}'")
        return True
        
    except Exception as e:
        logger.error(f"Failed to create collection: {e}")
        return False


# =============================================================================
# DATA RETRIEVAL
# =============================================================================

def get_papers_in_weaviate(client, conn=None) -> Set[int]:
    """Get set of paper_ids already in ClSciAI_Metadata.

    Uses ops.metadata_embeddings tracking table if available,
    falls back to Weaviate iteration.
    """
    # Fast path: use tracking table
    if conn is not None:
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT paper_id FROM ops.metadata_embeddings WHERE weav_synced = TRUE")
                paper_ids = {row[0] for row in cur.fetchall()}
                if paper_ids:
                    logger.info(f"Loaded {len(paper_ids):,} paper_ids from ops.metadata_embeddings")
                    return paper_ids
        except Exception as e:
            logger.warning(f"Could not read ops.metadata_embeddings, falling back to Weaviate: {e}")
            conn.rollback()

    if not client.collections.exists(COLLECTION_NAME):
        return set()

    collection = client.collections.get(COLLECTION_NAME)
    paper_ids = set()

    try:
        for obj in collection.iterator(include_vector=False):
            paper_id = obj.properties.get('paper_id')
            if paper_id:
                paper_ids.add(int(paper_id))
    except Exception as e:
        logger.warning(f"Error fetching existing papers: {e}")

    return paper_ids


def get_papers_needing_vectorization(conn, existing_paper_ids: Set[int], limit: int = 1000) -> List[Dict[str, Any]]:
    """
    Get papers with abstracts that aren't in ClSciAI_Metadata yet.
    
    Returns list of paper dictionaries with all metadata.
    """
    with conn.cursor() as cur:
        # Get papers with abstracts
        cur.execute("""
            SELECT 
                p.paper_id,
                p.pmid,
                p.title,
                p.abstract,
                p.year,
                p.journal
            FROM pubmed.papers p
            WHERE p.abstract IS NOT NULL 
              AND LENGTH(p.abstract) > 50
            ORDER BY p.year DESC NULLS LAST, p.paper_id
        """)
        
        all_papers = cur.fetchall()
        
        # Filter out papers already in Weaviate
        papers_to_process = []
        paper_ids_to_process = []
        pmids_to_process = []
        
        for row in all_papers:
            paper_id = row[0]
            pmid = row[1]
            if paper_id not in existing_paper_ids:
                papers_to_process.append({
                    'paper_id': paper_id,
                    'pmid': str(pmid) if pmid else '',
                    'title': row[2] or '',
                    'abstract': row[3] or '',
                    'year': row[4] or 0,
                    'journal': row[5] or '',
                    'mesh_terms': [],
                    'authors': [],
                    'has_fulltext': False,
                })
                paper_ids_to_process.append(paper_id)
                if pmid:
                    pmids_to_process.append(str(pmid))
                
                if len(papers_to_process) >= limit:
                    break
        
        if not papers_to_process:
            return []
        
        # Create lookup from pmid to paper_id for joining
        pmid_to_paper_id = {p['pmid']: p['paper_id'] for p in papers_to_process if p['pmid']}
        
        # Batch fetch MeSH terms (mesh table uses pmid, not paper_id)
        if pmids_to_process:
            placeholders_pmid = ','.join(['%s'] * len(pmids_to_process))
            
            try:
                cur.execute(f"""
                    SELECT pmid, ARRAY_AGG(descriptor) as mesh_terms
                    FROM pubmed.mesh
                    WHERE pmid IN ({placeholders_pmid})
                    GROUP BY pmid
                """, pmids_to_process)
                
                mesh_by_pmid = {str(row[0]): row[1] for row in cur.fetchall()}
            except Exception as e:
                logger.warning(f"Could not fetch MeSH terms: {e}")
                conn.rollback()
                mesh_by_pmid = {}
        else:
            mesh_by_pmid = {}
        
        # Batch fetch authors (authorships uses paper_id)
        placeholders_pid = ','.join(['%s'] * len(paper_ids_to_process))
        
        try:
            cur.execute(f"""
                SELECT aship.pmid, ARRAY_AGG(DISTINCT a.full_name ORDER BY a.full_name) as authors
                FROM pubmed.authorships aship
                JOIN pubmed.authors a ON a.author_id = aship.author_id
                WHERE aship.pmid IN ({placeholders_pmid})
                GROUP BY aship.pmid
            """, pmids_to_process)
            
            authors_by_pmid = {str(row[0]): row[1] for row in cur.fetchall()}
        except Exception as e:
            logger.warning(f"Could not fetch authors: {e}")
            conn.rollback()  # Reset transaction
            authors_by_pmid = {}
        
        # Check fulltext availability (fulltexts uses paper_id)
        try:
            cur.execute(f"""
                SELECT DISTINCT paper_id
                FROM ops.fulltexts
                WHERE paper_id IN ({placeholders_pid})
                  AND bytes > 15000
                  AND kind IN ('fulltext_html', 'fulltext_pdf')
            """, paper_ids_to_process)
            
            papers_with_fulltext = {row[0] for row in cur.fetchall()}
        except Exception as e:
            logger.warning(f"Could not check fulltext availability: {e}")
            conn.rollback()  # Reset transaction
            papers_with_fulltext = set()
        
        # Enrich papers with metadata
        for paper in papers_to_process:
            pid = paper['paper_id']
            pmid = paper['pmid']
            paper['mesh_terms'] = mesh_by_pmid.get(pmid, []) or []
            paper['authors'] = authors_by_pmid.get(pmid, []) or []
            paper['has_fulltext'] = pid in papers_with_fulltext
        
        return papers_to_process


# =============================================================================
# VECTORIZATION
# =============================================================================

def create_combined_text(paper: Dict[str, Any]) -> str:
    """
    Create combined text for embedding: title + abstract + MeSH terms.
    
    This creates a rich semantic representation of the paper.
    """
    parts = []
    
    if paper.get('title'):
        parts.append(paper['title'])
    
    if paper.get('abstract'):
        parts.append(paper['abstract'])
    
    # Add MeSH terms as keywords (limit to top 20)
    if paper.get('mesh_terms'):
        mesh_str = "Keywords: " + ", ".join(paper['mesh_terms'][:20])
        parts.append(mesh_str)
    
    return " ".join(parts)


def generate_paper_uuid(paper_id: int) -> str:
    """Generate deterministic UUID for paper in metadata collection."""
    namespace = uuid.UUID('6ba7b810-9dad-11d1-80b4-00c04fd430c8')
    return str(uuid.uuid5(namespace, f"sciai-metadata-{paper_id}"))


def vectorize_and_upload(
    client,
    papers: List[Dict[str, Any]],
    model: SentenceTransformer,
    batch_size: int = 100,
    pg_conn=None,
) -> Dict[str, int]:
    """
    Vectorize papers and upload directly to ClSciAI_Metadata.
    Writes tracking rows to ops.metadata_embeddings when pg_conn is provided.

    Returns stats dict with counts.
    """
    stats = {'processed': 0, 'uploaded': 0, 'errors': 0}

    collection = client.collections.get(COLLECTION_NAME)

    for i in range(0, len(papers), batch_size):
        batch = papers[i:i + batch_size]

        # Create combined texts for embedding
        texts = [create_combined_text(p) for p in batch]

        # Generate embeddings
        logger.info(f"Embedding batch {i // batch_size + 1} ({len(batch)} papers)...")
        try:
            vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        except Exception as e:
            logger.error(f"Embedding failed: {e}")
            stats['errors'] += len(batch)
            continue

        # Prepare Weaviate objects
        objects = []
        for paper, vector in zip(batch, vectors):
            try:
                props = {
                    "paper_id": int(paper['paper_id']),
                    "pmid": paper['pmid'],
                    "title": paper['title'][:5000] if paper['title'] else '',
                    "abstract": paper['abstract'][:10000] if paper['abstract'] else '',
                    "year": int(paper['year']) if paper['year'] else 0,
                    "journal": paper['journal'] or '',
                    "mesh_terms": paper['mesh_terms'][:30] if paper['mesh_terms'] else [],
                    "authors": paper['authors'][:50] if paper['authors'] else [],
                    "has_fulltext": paper['has_fulltext'],
                }

                objects.append({
                    "uuid": generate_paper_uuid(paper['paper_id']),
                    "properties": props,
                    "vector": vector.tolist() if hasattr(vector, 'tolist') else list(vector),
                })
                stats['processed'] += 1

            except Exception as e:
                logger.warning(f"Failed to prepare paper {paper['paper_id']}: {e}")
                stats['errors'] += 1

        # Track embedding in ops.metadata_embeddings (weav_synced=FALSE)
        if pg_conn and objects:
            try:
                with pg_conn.cursor() as cur:
                    cur.executemany("""
                        INSERT INTO ops.metadata_embeddings
                            (paper_id, pmid, embedded_at, weav_synced, weaviate_uuid)
                        VALUES (%s, %s, now(), FALSE, %s)
                        ON CONFLICT (paper_id) DO UPDATE SET
                            embedded_at = now(),
                            weaviate_uuid = EXCLUDED.weaviate_uuid
                    """, [
                        (o["properties"]["paper_id"], o["properties"]["pmid"], o["uuid"])
                        for o in objects
                    ])
                pg_conn.commit()
            except Exception as e:
                logger.warning(f"Failed to write embedding tracking rows: {e}")
                pg_conn.rollback()

        # Batch upload to Weaviate
        if objects:
            try:
                weav_store.insert_many(collection, objects)
                stats['uploaded'] += len(objects)

                # Mark synced in ops.metadata_embeddings
                if pg_conn:
                    try:
                        with pg_conn.cursor() as cur:
                            cur.executemany("""
                                UPDATE ops.metadata_embeddings
                                SET weav_synced = TRUE, weav_synced_at = now()
                                WHERE paper_id = %s
                            """, [(o["properties"]["paper_id"],) for o in objects])
                        pg_conn.commit()
                    except Exception as e:
                        logger.warning(f"Failed to mark synced: {e}")
                        pg_conn.rollback()

            except Exception as e:
                logger.error(f"Upload failed: {e}")
                stats['errors'] += len(objects)
                stats['uploaded'] -= len(objects)

        # Progress logging
        if stats['uploaded'] % 500 == 0 or stats['uploaded'] == len(papers):
            logger.info(f"Progress: {stats['uploaded']:,}/{len(papers):,} papers uploaded...")

    return stats


# =============================================================================
# STATUS & REPORTING
# =============================================================================

def get_status(client, conn) -> Dict[str, Any]:
    """Get current vectorization status."""
    status = {}
    
    # Papers in PostgreSQL with abstracts
    with conn.cursor() as cur:
        cur.execute("""
            SELECT COUNT(*) FROM pubmed.papers 
            WHERE abstract IS NOT NULL AND LENGTH(abstract) > 50
        """)
        status['total_papers_with_abstract'] = cur.fetchone()[0]
        
        cur.execute("SELECT COUNT(*) FROM pubmed.papers")
        status['total_papers'] = cur.fetchone()[0]
    
    # Papers in Weaviate metadata collection
    if client.collections.exists(COLLECTION_NAME):
        collection = client.collections.get(COLLECTION_NAME)
        agg = collection.aggregate.over_all(total_count=True)
        status['papers_in_metadata'] = agg.total_count
    else:
        status['papers_in_metadata'] = 0
    
    status['papers_pending'] = status['total_papers_with_abstract'] - status['papers_in_metadata']
    status['collection_exists'] = client.collections.exists(COLLECTION_NAME)
    
    return status


# =============================================================================
# MAIN
# =============================================================================

def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Vectorize paper metadata to ClSciAI_Metadata collection"
    )
    parser.add_argument('--limit', type=int, default=1000,
                        help='Max papers to process (default: 1000)')
    parser.add_argument('--batch-size', type=int, default=32,
                        help='Batch size for embedding/upload (default: 100)')
    parser.add_argument('--dry-run', action='store_true',
                        help='Show what would be done without doing it')
    parser.add_argument('--status', action='store_true',
                        help='Show current status only')
    parser.add_argument('--recreate', action='store_true',
                        help='Delete and recreate the collection')
    
    args = parser.parse_args()
    
    logger.info("=" * 70)
    logger.info("METADATA VECTORIZATION → ClSciAI_Metadata")
    logger.info(f"Collection: {COLLECTION_NAME}")
    logger.info(f"Model: {EMBED_MODEL_NAME}")
    logger.info("=" * 70)
    
    try:
        # Connect to databases
        conn = dbh.connect()
        client = weav_store.connect()
        
        # Status only mode
        if args.status:
            status = get_status(client, conn)
            print(f"\n{'='*50}")
            print(f"Metadata Vectorization Status")
            print(f"{'='*50}")
            print(f"  Collection:             {COLLECTION_NAME}")
            print(f"  Collection exists:      {status['collection_exists']}")
            print(f"  Total papers:           {status['total_papers']:,}")
            print(f"  Papers with abstract:   {status['total_papers_with_abstract']:,}")
            print(f"  Papers in Weaviate:     {status['papers_in_metadata']:,}")
            print(f"  Pending vectorization:  {status['papers_pending']:,}")
            print(f"{'='*50}\n")
            return 0
        
        # Create/recreate collection
        if not create_metadata_collection(client, force_recreate=args.recreate):
            return 1
        
        # Get papers already in Weaviate
        logger.info("Checking existing papers in Weaviate...")
        existing_paper_ids = get_papers_in_weaviate(client, conn=conn)
        logger.info(f"Found {len(existing_paper_ids):,} papers already vectorized")
        
        # Get papers needing vectorization
        logger.info("Finding papers needing vectorization...")
        papers = get_papers_needing_vectorization(conn, existing_paper_ids, limit=args.limit)
        
        if not papers:
            logger.info("✓ All papers are already vectorized!")
            return 0
        
        logger.info(f"Found {len(papers):,} papers to vectorize")
        
        # Dry run mode
        if args.dry_run:
            logger.info(f"\n[DRY RUN] Would vectorize {len(papers):,} papers")
            logger.info(f"Sample: PMID {papers[0]['pmid']} - {papers[0]['title'][:60]}...")
            return 0
        
        # Load embedding model
        logger.info(f"Loading embedding model: {EMBED_MODEL_NAME}")
        # Use CPU to avoid GPU memory issues (or set device='cuda' if GPU is free)
        device = 'cuda'
        model = SentenceTransformer(EMBED_MODEL_NAME, device=device)
        logger.info(f"Using device: {device}")
        
        # Vectorize and upload
        stats = vectorize_and_upload(client, papers, model, batch_size=args.batch_size, pg_conn=conn)
        
        # Final report
        logger.info("\n" + "=" * 70)
        logger.info("VECTORIZATION COMPLETE")
        logger.info("=" * 70)
        logger.info(f"  Processed: {stats['processed']:,}")
        logger.info(f"  Uploaded:  {stats['uploaded']:,}")
        logger.info(f"  Errors:    {stats['errors']:,}")
        
        # Final status
        status = get_status(client, conn)
        logger.info(f"\nFinal state:")
        logger.info(f"  Papers in {COLLECTION_NAME}: {status['papers_in_metadata']:,}")
        logger.info(f"  Remaining to vectorize: {status['papers_pending']:,}")
        
        print(f"METADATA_VECTORIZATION_SUCCESS processed={stats['processed']} uploaded={stats['uploaded']}")
        return 0
        
    except Exception as e:
        logger.error(f"Vectorization failed: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    finally:
        if 'conn' in locals():
            conn.close()
        if 'client' in locals():
            client.close()


if __name__ == "__main__":
    sys.exit(main())