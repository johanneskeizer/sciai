from __future__ import annotations
from typing import List, Tuple
import os
from sentence_transformers import SentenceTransformer
import weaviate
from weaviate.classes.query import MetadataQuery

# Collection names - use environment variables with sensible defaults
DEFAULT_FULLTEXT_CLASS = os.getenv("WEAVIATE_CLASS_SCIAI_FULLTEXT", "ClSciAI_Fulltext")
DEFAULT_METADATA_CLASS = os.getenv("WEAVIATE_CLASS_SCIAI_METADATA", "ClSciAI_Metadata")


class WeavRetriever:
    """
    Retriever for SciAI vector search.
    
    Supports two collection types:
    - ClSciAI_Fulltext: Chunked fulltext content (many vectors per paper)
    - ClSciAI_Metadata: Paper metadata with abstract (one vector per paper)
    """
    
    def __init__(self, weav_url: str, class_chunk=None,
                 embed_model="pritamdeka/S-PubMedBert-MS-MARCO", normalize=True):
        self.weav_url = weav_url
        # Use provided class or default to fulltext collection
        self.class_chunk = class_chunk or DEFAULT_FULLTEXT_CLASS
        self.normalize = normalize

        # Try GPU first, fall back to CPU if CUDA out of memory
        try:
            self.model = SentenceTransformer(embed_model)
        except RuntimeError as e:
            if "CUDA" in str(e) or "out of memory" in str(e):
                self.model = SentenceTransformer(embed_model, device="cpu")
                print("[WeavRetriever] GPU unavailable, using CPU for embeddings")
            else:
                raise

    def _embed(self, text: str) -> List[float]:
        v = self.model.encode([text], normalize_embeddings=self.normalize)[0]
        return v.tolist() if hasattr(v, "tolist") else list(v)

    def _get_client(self):
        """Get Weaviate client from URL."""
        host = self.weav_url.replace("http://", "").replace("https://", "").split(":")[0]
        port = 8080
        if ":" in self.weav_url.replace("http://", "").replace("https://", ""):
            port = int(self.weav_url.replace("http://", "").replace("https://", "").split(":")[1])
        return weaviate.connect_to_local(host=host, port=port)

    def search_chunks(self, query: str, k: int = 20, hybrid: bool = True, alpha: float = 0.7) -> List[dict]:
        """
        Search for chunks using Weaviate v4 client API.

        Args:
            query: Search query text
            k: Number of results to return
            hybrid: If True, use hybrid search (vector + BM25 keyword). Default True.
            alpha: Balance between vector (1.0) and keyword (0.0). Default 0.7 = favor vectors.
        """
        vec = self._embed(query)

        client = self._get_client()

        try:
            collection = client.collections.get(self.class_chunk)

            if hybrid:
                # Hybrid search: combines vector similarity with BM25 keyword matching
                # alpha=0.7 means 70% vector, 30% keyword
                response = collection.query.hybrid(
                    query=query,
                    vector=vec,
                    alpha=alpha,
                    limit=k,
                    return_metadata=MetadataQuery(distance=True, score=True)
                )
            else:
                # Pure vector search
                response = collection.query.near_vector(
                    near_vector=vec,
                    limit=k,
                    return_metadata=MetadataQuery(distance=True)
                )

            # Convert to the expected format - include all properties for flexibility
            # Works for both SciAI (paper_id, pmid, etc.) and PA (source_type, source_id, etc.)
            results = []
            for i, obj in enumerate(response.objects):
                # Start with all properties from the object
                result = dict(obj.properties)

                # Extract metadata - handle different Weaviate versions
                # Initialize ALL variables BEFORE conditional to avoid NameError
                distance = None
                score = None
                certainty = None

                if obj.metadata:
                    distance = getattr(obj.metadata, 'distance', None)
                    score = getattr(obj.metadata, 'score', None)
                    certainty = getattr(obj.metadata, 'certainty', None)

                result["distance"] = distance
                result["score"] = score

                # Convert to similarity with multiple fallbacks:
                # Priority: 1) score (for hybrid), 2) certainty, 3) distance, 4) rank-based
                # IMPORTANT: rank-based is the FINAL fallback - we MUST have a non-zero similarity
                similarity = None

                if score is not None and score > 0:
                    # Hybrid search: score is relevance (higher=better, 0-1 range)
                    similarity = score
                elif distance is not None:
                    # Pure vector search: convert distance to similarity
                    # Cosine distance: 0=identical, 2=opposite
                    similarity = max(0.0, 1.0 - distance)
                elif certainty is not None and certainty > 0:
                    # Some Weaviate versions return certainty (0-1 range)
                    similarity = certainty
                elif distance is not None:
                    # Vector search: convert distance to similarity
                    # Cosine distance: 0=identical, 2=opposite
                    similarity = max(0.0, 1.0 - distance)

                # ALWAYS apply rank-based fallback if we still have no similarity
                if similarity is None or similarity == 0:
                    # Rank-based: first result gets 0.95, decreasing by 0.01
                    similarity = max(0.10, 0.95 - (i * 0.01))

                result["similarity"] = similarity

                results.append(result)

            return results

        finally:
            client.close()

    def search_metadata(self, query: str, k: int = 20) -> List[dict]:
        """
        Search the metadata collection (one vector per paper).
        
        Returns paper-level results with abstract, title, MeSH terms, etc.
        """
        vec = self._embed(query)

        client = self._get_client()

        try:
            collection = client.collections.get(DEFAULT_METADATA_CLASS)

            response = collection.query.near_vector(
                near_vector=vec,
                limit=k,
                return_metadata=MetadataQuery(distance=True)
            )

            results = []
            for obj in response.objects:
                distance = obj.metadata.distance if hasattr(obj.metadata, 'distance') else None
                result = {
                    "paper_id": obj.properties.get("paper_id"),
                    "pmid": obj.properties.get("pmid", ""),
                    "title": obj.properties.get("title", ""),
                    "abstract": obj.properties.get("abstract", ""),
                    "year": obj.properties.get("year"),
                    "journal": obj.properties.get("journal", ""),
                    "mesh_terms": obj.properties.get("mesh_terms", []),
                    "authors": obj.properties.get("authors", []),
                    "has_fulltext": obj.properties.get("has_fulltext", False),
                    "distance": distance,
                    # Convert distance to similarity
                    "similarity": max(0.0, 1.0 - distance) if distance is not None else 0.0,
                }
                results.append(result)

            return results

        finally:
            client.close()

    def hybrid_search(self, query: str, k_metadata: int = 10, k_chunks: int = 20) -> dict:
        """
        Combined search: find relevant papers first, then get detailed chunks.
        
        Returns:
            {
                'papers': [...],  # Top papers by abstract similarity
                'chunks': [...],  # Detailed chunks from fulltext
            }
        """
        return {
            'papers': self.search_metadata(query, k=k_metadata),
            'chunks': self.search_chunks(query, k=k_chunks),
        }