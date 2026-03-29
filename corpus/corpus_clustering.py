"""
Clustering for corpus exploration.
Wraps existing clustering code for use in corpus definition workflow.
"""
from __future__ import annotations

from typing import List, Dict, Any, Optional, Tuple
import numpy as np

from store.db import connect as db_connect


def cluster_corpus_papers(
    pmids: List[int],
    n_clusters: Optional[int] = None,
    method: str = 'hdbscan',
    include_adjacent: bool = True,
    adjacent_sample_size: int = 200,
    specific_adjacent_pmids: Optional[List[int]] = None
) -> Dict[str, Any]:
    """
    Cluster papers for visualization and exploration.

    Args:
        pmids: Papers to cluster (the main corpus)
        n_clusters: Number of clusters (for kmeans; ignored for hdbscan)
        method: 'hdbscan' or 'kmeans'
        include_adjacent: If True, also include nearby papers not in corpus
        adjacent_sample_size: How many random adjacent papers to sample
        specific_adjacent_pmids: Specific PMIDs to include as adjacent (e.g., semantic-only papers)
            These will be shown in the visualization and can be added to the corpus

    Returns:
        {
            'clusters': [
                {
                    'cluster_id': int,
                    'pmids': [int],
                    'size': int,
                    'label': str,  # Auto-generated from top MeSH terms
                    'top_mesh': [str],
                    'centroid_papers': [int]  # Most representative papers
                }
            ],
            'coordinates': {pmid: (x, y)},  # UMAP coordinates for plotting
            'adjacent_coordinates': {pmid: (x, y)},  # Adjacent papers not in corpus
            'noise_pmids': [int]  # Papers not assigned to any cluster (hdbscan)
        }
    """
    if len(pmids) < 5:
        return {
            'clusters': [{
                'cluster_id': 0,
                'pmids': pmids,
                'size': len(pmids),
                'label': 'All papers',
                'top_mesh': [],
                'centroid_papers': pmids[:3]
            }],
            'coordinates': {pmid: (0, 0) for pmid in pmids},
            'adjacent_coordinates': {},
            'noise_pmids': []
        }

    # Get embeddings for corpus papers
    embeddings, pmid_list = _get_paper_embeddings(pmids)

    # Get adjacent papers - first specific ones, then random sampling
    adjacent_embeddings = []
    adjacent_pmids = []
    corpus_pmid_set = set(str(p) for p in pmid_list)

    # First, get specific adjacent PMIDs (e.g., semantic-only papers)
    if specific_adjacent_pmids:
        # Filter out any that are already in corpus
        specific_to_fetch = [p for p in specific_adjacent_pmids if str(p) not in corpus_pmid_set]
        if specific_to_fetch:
            spec_embeddings, spec_pmids = _get_paper_embeddings(specific_to_fetch)
            if len(spec_embeddings) > 0:
                adjacent_embeddings = list(spec_embeddings)
                adjacent_pmids = spec_pmids
                print(f"[DEBUG] Added {len(spec_pmids)} specific adjacent papers (semantic-only)")

    # Then add random adjacent papers if requested
    if include_adjacent and len(embeddings) >= 5:
        # Exclude both corpus and already-added specific pmids
        exclude_set = corpus_pmid_set | set(str(p) for p in adjacent_pmids)
        random_embeddings, random_pmids = _get_adjacent_paper_embeddings(
            corpus_pmids=exclude_set,
            sample_size=adjacent_sample_size
        )
        if len(random_embeddings) > 0:
            if len(adjacent_embeddings) > 0:
                adjacent_embeddings = adjacent_embeddings + list(random_embeddings)
                adjacent_pmids = adjacent_pmids + random_pmids
            else:
                adjacent_embeddings = list(random_embeddings)
                adjacent_pmids = random_pmids

    # Convert to numpy array if we have data
    if adjacent_embeddings is not None and len(adjacent_embeddings) > 0:
        adjacent_embeddings = np.array(adjacent_embeddings)

    if len(embeddings) < 5:
        return {
            'clusters': [{
                'cluster_id': 0,
                'pmids': pmid_list,
                'size': len(pmid_list),
                'label': 'All papers',
                'top_mesh': [],
                'centroid_papers': pmid_list[:3]
            }],
            'coordinates': {pmid: (0, 0) for pmid in pmid_list},
            'adjacent_coordinates': {},
            'noise_pmids': []
        }

    # Combine corpus + adjacent embeddings for joint UMAP projection
    n_corpus = len(embeddings)
    n_adjacent = len(adjacent_embeddings) if isinstance(adjacent_embeddings, np.ndarray) else 0
    if n_adjacent > 0:
        all_embeddings = np.vstack([embeddings, adjacent_embeddings])
        print(f"[DEBUG] UMAP on {n_corpus} corpus + {n_adjacent} adjacent papers")
    else:
        all_embeddings = embeddings
        print(f"[DEBUG] UMAP on {n_corpus} corpus papers (no adjacent)")

    # Reduce dimensions with UMAP
    try:
        import umap
        n_neighbors = min(15, len(all_embeddings) - 1)
        reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=n_neighbors)
        all_coords_2d = reducer.fit_transform(all_embeddings)
    except Exception as e:
        print(f"[DEBUG] UMAP failed ({e}), using PCA fallback")
        from sklearn.decomposition import PCA
        pca = PCA(n_components=2)
        all_coords_2d = pca.fit_transform(all_embeddings)

    # Split coordinates back into corpus and adjacent
    coords_2d = all_coords_2d[:n_corpus]
    coordinates = {pmid: (float(coords_2d[i, 0]), float(coords_2d[i, 1]))
                   for i, pmid in enumerate(pmid_list)}

    adjacent_coordinates = {}
    if n_adjacent > 0:
        adj_coords_2d = all_coords_2d[n_corpus:]
        adjacent_coordinates = {pmid: (float(adj_coords_2d[i, 0]), float(adj_coords_2d[i, 1]))
                               for i, pmid in enumerate(adjacent_pmids)}

    # Cluster
    if method == 'hdbscan':
        try:
            import hdbscan
            clusterer = hdbscan.HDBSCAN(min_cluster_size=max(3, len(pmid_list) // 20))
            labels = clusterer.fit_predict(embeddings)
        except ImportError:
            # Fallback to kmeans
            method = 'kmeans'

    if method == 'kmeans':
        from sklearn.cluster import KMeans
        n_clusters = n_clusters or min(10, max(2, len(pmid_list) // 20))
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = kmeans.fit_predict(embeddings)

    # Group papers by cluster
    cluster_papers = {}
    noise_pmids = []

    for i, (pmid, label) in enumerate(zip(pmid_list, labels)):
        if label == -1:  # Noise in HDBSCAN
            noise_pmids.append(pmid)
        else:
            if label not in cluster_papers:
                cluster_papers[label] = []
            cluster_papers[label].append((pmid, embeddings[i]))

    # Build cluster info
    clusters = []
    for cluster_id, papers in cluster_papers.items():
        cluster_pmids = [p[0] for p in papers]
        cluster_embeddings = np.array([p[1] for p in papers])

        # Find centroid papers (closest to cluster center)
        centroid = cluster_embeddings.mean(axis=0)
        distances = np.linalg.norm(cluster_embeddings - centroid, axis=1)
        centroid_indices = np.argsort(distances)[:3]
        centroid_papers = [cluster_pmids[i] for i in centroid_indices]

        # Get top MeSH terms for this cluster
        top_mesh = _get_top_mesh_for_papers(cluster_pmids, limit=5)

        # Generate label from MeSH terms
        label = _generate_cluster_label(top_mesh) if top_mesh else f"Cluster {cluster_id + 1}"

        clusters.append({
            'cluster_id': cluster_id,
            'pmids': cluster_pmids,
            'size': len(cluster_pmids),
            'label': label,
            'top_mesh': top_mesh,
            'centroid_papers': centroid_papers
        })

    # Sort by size
    clusters.sort(key=lambda x: x['size'], reverse=True)

    # Track which adjacent papers are semantic-only (vs random)
    semantic_only_set = set(str(p) for p in (specific_adjacent_pmids or []))
    semantic_only_adjacent = [p for p in adjacent_pmids if str(p) in semantic_only_set]

    return {
        'clusters': clusters,
        'coordinates': coordinates,
        'adjacent_coordinates': adjacent_coordinates,
        'noise_pmids': noise_pmids,
        'semantic_only_pmids': semantic_only_adjacent,  # Papers from semantic search not in keyword
    }


def find_adjacent_clusters(
    corpus_pmids: List[int],
    expansion_limit: int = 500
) -> List[Dict[str, Any]]:
    """
    Find papers NOT in corpus that are semantically close.

    Returns clusters of potentially related papers the user might want to add.

    Returns:
        [
            {
                'suggested_pmids': [int],
                'similarity_to_corpus': float,
                'common_mesh': [str],
                'reason': str  # "Related to cluster 3: GLP-1 signaling"
            }
        ]
    """
    if len(corpus_pmids) < 10:
        return []

    # Get corpus embeddings
    corpus_embeddings, corpus_pmid_list = _get_paper_embeddings(corpus_pmids)
    if len(corpus_embeddings) < 10:
        return []

    # Compute corpus centroid
    corpus_centroid = np.mean(corpus_embeddings, axis=0)

    # Find papers near the corpus but not in it
    # This requires searching the embedding space
    import os
    try:
        from rag.retriever import WeavRetriever
        weav_url = os.getenv("WEAVIATE_URL", "http://127.0.0.1:8080")
        retriever = WeavRetriever(
            weav_url=weav_url,
            class_chunk="ClSciAI_Fulltext"
        )

        # Search for similar papers
        # Note: This is a simplified approach - in practice we'd need
        # to search using the centroid embedding directly
        adjacent_pmids = set()

        # Sample some corpus papers and find their neighbors
        sample_pmids = corpus_pmid_list[:min(20, len(corpus_pmid_list))]
        corpus_set = set(corpus_pmids)

        for pmid in sample_pmids:
            # Get paper title for semantic search
            with db_connect() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT title FROM pubmed.papers WHERE pmid = %s", (pmid,))
                    row = cur.fetchone()
                    if row and row[0]:
                        results = retriever.search_chunks(query=row[0], k=20)
                        for r in results:
                            neighbor_pmid = r.get('pmid') or r.get('paper_id')
                            if neighbor_pmid and int(neighbor_pmid) not in corpus_set:
                                adjacent_pmids.add(int(neighbor_pmid))

        if not adjacent_pmids:
            return []

        # Limit and analyze
        adjacent_list = list(adjacent_pmids)[:expansion_limit]
        adjacent_embeddings, adjacent_pmid_list = _get_paper_embeddings(adjacent_list)

        if len(adjacent_embeddings) == 0:
            return []

        # Calculate similarity to corpus
        similarities = []
        for i, emb in enumerate(adjacent_embeddings):
            sim = 1 - np.linalg.norm(emb - corpus_centroid) / (np.linalg.norm(emb) + np.linalg.norm(corpus_centroid))
            similarities.append((adjacent_pmid_list[i], sim))

        # Filter by similarity threshold
        threshold = 0.3
        similar_pmids = [p for p, s in similarities if s >= threshold]

        if not similar_pmids:
            return []

        # Get common MeSH terms
        common_mesh = _get_top_mesh_for_papers(similar_pmids, limit=5)

        avg_similarity = np.mean([s for p, s in similarities if p in similar_pmids])

        return [{
            'suggested_pmids': similar_pmids[:100],  # Limit suggestions
            'similarity_to_corpus': float(avg_similarity),
            'common_mesh': common_mesh,
            'reason': f"Found {len(similar_pmids)} semantically related papers"
        }]

    except Exception as e:
        print(f"Adjacent cluster search error: {e}")
        return []


def _get_paper_embeddings(pmids: List[int]) -> Tuple[np.ndarray, List[int]]:
    """Get embeddings for papers from Weaviate.

    Fetches one representative embedding per paper (first chunk).
    Uses batched filter queries for efficiency.

    Args:
        pmids: List of PMIDs to fetch embeddings for

    Returns:
        Tuple of (embeddings array, list of pmids that have embeddings)
    """
    if not pmids:
        return np.array([]), []

    import os
    try:
        from store.weav import connect as weav_connect
        from weaviate.classes.query import Filter
    except ImportError:
        print("[WARN] Weaviate store not available, clustering disabled.")
        return np.array([]), []

    embeddings = []
    found_pmids = []
    seen_pmids = set()

    try:
        client = weav_connect()
        collection_name = os.getenv("WEAVIATE_CLASS_SCIAI_FULLTEXT", "ClSciAI_Fulltext")
        print(f"[DEBUG] Fetching embeddings from collection: {collection_name}")
        collection = client.collections.get(collection_name)

        # Process in batches - smaller batches for OR filters
        batch_size = 20  # Smaller batches with higher limit per paper
        pmid_list = [str(p) for p in pmids]
        print(f"[DEBUG] Looking for {len(pmid_list)} PMIDs, sample: {pmid_list[:5]}")

        for i in range(0, len(pmid_list), batch_size):
            batch_pmids = pmid_list[i:i + batch_size]

            # Build OR filter for batch lookup (contains_any doesn't work for text properties)
            try:
                from functools import reduce
                from operator import or_

                # Create individual equal filters and combine with OR
                pmid_filters = [Filter.by_property("pmid").equal(p) for p in batch_pmids]
                combined_filter = reduce(or_, pmid_filters)

                response = collection.query.fetch_objects(
                    filters=combined_filter,
                    include_vector=True,
                    limit=len(batch_pmids) * 100,  # Higher limit - some papers have 50+ chunks
                )

                print(f"[DEBUG] Batch {i//batch_size + 1}: queried {len(batch_pmids)} pmids, got {len(response.objects)} objects")

                for obj in response.objects:
                    pmid = obj.properties.get("pmid")
                    if pmid is None:
                        continue

                    pmid_str = str(pmid)
                    if pmid_str in seen_pmids:
                        continue

                    vector = obj.vector
                    if vector:
                        if isinstance(vector, dict):
                            vector = vector.get('default', list(vector.values())[0] if vector else None)

                        if vector:
                            seen_pmids.add(pmid_str)
                            embeddings.append(list(vector))
                            found_pmids.append(int(pmid_str))

            except Exception as batch_err:
                # Fallback to iteration if filter query fails
                print(f"[DEBUG] Filter query failed ({batch_err}), using iteration fallback")
                pmid_set = set(batch_pmids)
                for item in collection.iterator(
                    include_vector=True,
                    return_properties=["pmid"],
                ):
                    pmid = item.properties.get("pmid")
                    if pmid is None:
                        continue

                    pmid_str = str(pmid)
                    if pmid_str not in pmid_set or pmid_str in seen_pmids:
                        continue

                    vector = item.vector
                    if vector:
                        if isinstance(vector, dict):
                            vector = vector.get('default', list(vector.values())[0] if vector else None)

                        if vector:
                            seen_pmids.add(pmid_str)
                            embeddings.append(list(vector))
                            found_pmids.append(int(pmid_str))

                    if len(seen_pmids) >= len(pmids):
                        break

        client.close()

        if found_pmids:
            print(f"[INFO] Retrieved {len(found_pmids)}/{len(pmids)} paper embeddings from Weaviate")
        else:
            print(f"[WARN] No embeddings found in Weaviate for the requested {len(pmids)} PMIDs")

        return np.array(embeddings), found_pmids

    except Exception as e:
        print(f"[ERROR] Failed to fetch embeddings from Weaviate: {e}")
        return np.array([]), []


def _get_adjacent_paper_embeddings(
    corpus_pmids: set,
    sample_size: int = 200
) -> Tuple[np.ndarray, List[int]]:
    """Get embeddings for papers NOT in the corpus (for context visualization).

    Samples random papers from Weaviate that aren't in the corpus.

    Args:
        corpus_pmids: Set of PMID strings already in corpus
        sample_size: How many adjacent papers to sample

    Returns:
        Tuple of (embeddings array, list of pmids)
    """
    import os
    try:
        from store.weav import connect as weav_connect
    except ImportError:
        return np.array([]), []

    embeddings = []
    found_pmids = []
    seen_pmids = set()

    try:
        client = weav_connect()
        collection_name = os.getenv("WEAVIATE_CLASS_SCIAI_FULLTEXT", "ClSciAI_Fulltext")
        collection = client.collections.get(collection_name)

        # Iterate through collection, sampling papers not in corpus
        for item in collection.iterator(
            include_vector=True,
            return_properties=["pmid"],
        ):
            pmid = item.properties.get("pmid")
            if pmid is None:
                continue

            pmid_str = str(pmid)

            # Skip if in corpus or already seen
            if pmid_str in corpus_pmids or pmid_str in seen_pmids:
                continue

            vector = item.vector
            if vector:
                if isinstance(vector, dict):
                    vector = vector.get('default', list(vector.values())[0] if vector else None)

                if vector:
                    seen_pmids.add(pmid_str)
                    embeddings.append(list(vector))
                    found_pmids.append(int(pmid_str))

            # Stop when we have enough
            if len(found_pmids) >= sample_size:
                break

        client.close()

        if found_pmids:
            print(f"[INFO] Sampled {len(found_pmids)} adjacent papers from Weaviate")

        return np.array(embeddings), found_pmids

    except Exception as e:
        print(f"[ERROR] Failed to fetch adjacent embeddings: {e}")
        return np.array([]), []


def _get_top_mesh_for_papers(pmids: List[int], limit: int = 5) -> List[str]:
    """Get top MeSH terms for a set of papers."""
    if not pmids:
        return []

    generic_terms = ['Humans', 'Animals', 'Male', 'Female', 'Adult', 'Aged',
                     'Middle Aged', 'Rats', 'Mice', 'Young Adult', 'Adolescent']

    with db_connect() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT descriptor, COUNT(*) as cnt
                FROM pubmed.mesh
                WHERE pmid = ANY(%s::text[]) AND descriptor != ALL(%s)
                GROUP BY descriptor
                ORDER BY cnt DESC
                LIMIT %s
            """, (pmids, generic_terms, limit))

            return [row[0] for row in cur.fetchall()]


def _generate_cluster_label(mesh_terms: List[str]) -> str:
    """Generate a human-readable label from MeSH terms."""
    if not mesh_terms:
        return "Unlabeled cluster"

    if len(mesh_terms) == 1:
        return mesh_terms[0]

    # Take top 2-3 terms
    return " / ".join(mesh_terms[:min(3, len(mesh_terms))])
