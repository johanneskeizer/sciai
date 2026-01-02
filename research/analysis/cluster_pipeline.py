"""
Clustering Pipeline for SciAI Vector Space Analysis (Weaviate v4)

Usage:
    from analysis.cluster_pipeline import ClusterPipeline, ClusterConfig
    
    pipeline = ClusterPipeline(db_module, llm_client)
    run_id = pipeline.run()
"""

from __future__ import annotations
import uuid
import logging
from typing import List, Dict, Any, Optional, Literal, Tuple
from dataclasses import dataclass
import os

logger = logging.getLogger(__name__)


@dataclass
class ClusterConfig:
    """Configuration for clustering pipeline."""
    collection_name: str = "ClSciAI_Fulltext"
    algorithm: Literal["kmeans", "hdbscan"] = "hdbscan"
    
    # Weaviate connection
    weaviate_host: str = "localhost"
    weaviate_port: int = 8080
    
    # UMAP parameters
    umap_n_neighbors: int = 15
    umap_min_dist: float = 0.1
    umap_n_components: int = 2
    umap_metric: str = "cosine"
    
    # Clustering parameters
    kmeans_n_clusters: int = 20
    hdbscan_min_cluster_size: int = 50
    hdbscan_min_samples: int = 10
    
    # Sampling
    max_vectors: int = 50000
    random_seed: int = 42
    
    # Batch sizes
    db_insert_batch_size: int = 1000


class ClusterPipeline:
    """Run clustering analysis on vector collection."""
    
    def __init__(
        self,
        db_module,
        llm_client=None,
        config: ClusterConfig = None,
    ):
        self.db = db_module
        self.llm = llm_client
        self.config = config or ClusterConfig()
        self._weaviate_client = None
        
    def _get_weaviate_client(self):
        """Get or create Weaviate v4 client."""
        if self._weaviate_client is None:
            import weaviate
            self._weaviate_client = weaviate.connect_to_local(
                host=self.config.weaviate_host,
                port=self.config.weaviate_port,
            )
        return self._weaviate_client
    
    def _close_weaviate_client(self):
        """Close Weaviate client connection."""
        if self._weaviate_client is not None:
            self._weaviate_client.close()
            self._weaviate_client = None
        
    def run(self, progress_callback=None) -> uuid.UUID:
        """Execute full clustering pipeline."""
        import numpy as np
        
        run_id = uuid.uuid4()
        logger.info(f"Starting clustering run: {run_id}")
        
        def progress(step, msg):
            logger.info(f"[{step}] {msg}")
            if progress_callback:
                progress_callback(step, msg)
        
        try:
            # Step 1: Export embeddings
            progress("export", "Exporting embeddings from Weaviate...")
            embeddings, pmids, metadata = self._export_embeddings()
            progress("export", f"Exported {len(pmids)} embeddings")
            
            if len(pmids) < 10:
                raise ValueError(f"Too few vectors ({len(pmids)}) for clustering")
            
            # Step 2: Dimensionality reduction
            progress("reduce", "Reducing dimensions with UMAP...")
            coords_2d = self._reduce_dimensions(np.array(embeddings))
            progress("reduce", f"Reduced to 2D: shape {coords_2d.shape}")
            
            # Step 3: Clustering
            progress("cluster", f"Clustering with {self.config.algorithm}...")
            labels, n_clusters = self._cluster(coords_2d)
            progress("cluster", f"Found {n_clusters} clusters")
            
            # Step 4: Generate cluster labels
            progress("label", "Generating cluster labels...")
            cluster_info = self._label_clusters(pmids, labels, coords_2d, metadata)
            progress("label", f"Generated labels for {len(cluster_info)} clusters")
            
            # Step 5: Store results
            progress("store", "Storing results in database...")
            self._store_results(run_id, pmids, labels, coords_2d, cluster_info, metadata)
            progress("store", f"Stored results for run {run_id}")
            
            # Step 6: Mark as current
            self._set_current_run(run_id)
            progress("complete", f"Clustering complete: {run_id}")
            
        finally:
            self._close_weaviate_client()
        
        return run_id
    
    def _export_embeddings(self) -> Tuple[List, List[str], List[Dict]]:
        """Export embeddings from Weaviate collection (v4 API)."""
        client = self._get_weaviate_client()
        
        all_embeddings = []
        all_pmids = []
        all_metadata = []
        seen_pmids = set()  # Deduplicate by PMID (fulltext has multiple chunks per paper)
        
        try:
            collection = client.collections.get(self.config.collection_name)
            
            # Use iterator - only request properties that exist in ClSciAI_Fulltext
            for item in collection.iterator(
                include_vector=True,
                return_properties=["pmid"],  # Only pmid exists, no title
            ):
                pmid = item.properties.get("pmid")
                vector = item.vector
                
                # Skip if already seen this PMID (take first chunk's vector as representative)
                if pmid in seen_pmids:
                    continue
                
                if pmid and vector:
                    # Handle vector format (could be dict with 'default' key in v4)
                    if isinstance(vector, dict):
                        vector = vector.get('default', list(vector.values())[0] if vector else None)
                    
                    if vector:
                        seen_pmids.add(pmid)
                        all_pmids.append(str(pmid))
                        all_embeddings.append(list(vector))
                        all_metadata.append({
                            "pmid": pmid,
                            "title": "",  # Will be filled from PostgreSQL later
                        })
                
                if len(all_pmids) >= self.config.max_vectors:
                    logger.warning(f"Reached max_vectors limit ({self.config.max_vectors})")
                    break
                
                if len(all_pmids) % 5000 == 0 and len(all_pmids) > 0:
                    logger.info(f"Exported {len(all_pmids)} unique papers...")
            
            # Fetch titles from PostgreSQL
            logger.info(f"Fetching titles for {len(all_pmids)} papers from PostgreSQL...")
            titles = self._fetch_titles_from_db(all_pmids)
            
            # Update metadata with titles
            for meta in all_metadata:
                meta["title"] = titles.get(meta["pmid"], "")
                    
        except Exception as e:
            logger.error(f"Export error: {e}")
            raise
        
        return all_embeddings, all_pmids, all_metadata
    
    def _fetch_titles_from_db(self, pmids: List[str]) -> Dict[str, str]:
        """Fetch paper titles from PostgreSQL pubmed.papers table."""
        if not pmids:
            return {}
        
        titles = {}
        
        try:
            with self.db.connect() as conn:
                with conn.cursor() as cur:
                    # Batch fetch in chunks of 1000
                    for i in range(0, len(pmids), 1000):
                        batch = pmids[i:i+1000]
                        placeholders = ",".join(["%s"] * len(batch))
                        
                        cur.execute(f"""
                            SELECT pmid, title 
                            FROM pubmed.papers 
                            WHERE pmid IN ({placeholders})
                        """, batch)
                        
                        for row in cur.fetchall():
                            titles[str(row[0])] = row[1] or ""
                            
        except Exception as e:
            logger.warning(f"Could not fetch titles from DB: {e}")
        
        logger.info(f"Fetched {len(titles)} titles from PostgreSQL")
        return titles
    
    def _reduce_dimensions(self, embeddings):
        """Reduce embeddings to 2D using UMAP."""
        try:
            import umap
            reducer = umap.UMAP(
                n_neighbors=self.config.umap_n_neighbors,
                min_dist=self.config.umap_min_dist,
                n_components=self.config.umap_n_components,
                random_state=self.config.random_seed,
                metric=self.config.umap_metric,
            )
            return reducer.fit_transform(embeddings)
        except ImportError:
            logger.warning("UMAP not available, using PCA fallback")
            from sklearn.decomposition import PCA
            reducer = PCA(n_components=2, random_state=self.config.random_seed)
            return reducer.fit_transform(embeddings)
    
    def _cluster(self, coords) -> Tuple[Any, int]:
        """Perform clustering on 2D coordinates."""
        import numpy as np
        
        if self.config.algorithm == "hdbscan":
            try:
                import hdbscan
                clusterer = hdbscan.HDBSCAN(
                    min_cluster_size=self.config.hdbscan_min_cluster_size,
                    min_samples=self.config.hdbscan_min_samples,
                )
                labels = clusterer.fit_predict(coords)
                n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
                return labels, n_clusters
            except ImportError:
                logger.warning("HDBSCAN not available, falling back to k-means")
        
        # K-means fallback
        from sklearn.cluster import KMeans
        kmeans = KMeans(
            n_clusters=self.config.kmeans_n_clusters,
            random_state=self.config.random_seed,
            n_init=10,
        )
        labels = kmeans.fit_predict(coords)
        return labels, self.config.kmeans_n_clusters
    
    def _label_clusters(self, pmids, labels, coords, metadata) -> List[Dict]:
        """Generate descriptive labels for each cluster."""
        import numpy as np
        cluster_info = []
        unique_labels = set(labels)
        
        for label in unique_labels:
            if label == -1:  # Noise in HDBSCAN
                cluster_info.append({
                    "cluster_num": -1,
                    "label": "Unclustered",
                    "paper_count": int(np.sum(labels == -1)),
                    "centroid_x": 0.0,
                    "centroid_y": 0.0,
                })
                continue
            
            mask = labels == label
            cluster_metadata = [m for m, msk in zip(metadata, mask) if msk]
            cluster_coords = coords[mask]
            
            centroid = cluster_coords.mean(axis=0)
            sample_titles = [m.get("title", "") for m in cluster_metadata[:10] if m.get("title")]
            cluster_label = self._generate_cluster_label(sample_titles)
            
            cluster_info.append({
                "cluster_num": int(label),
                "label": cluster_label,
                "paper_count": int(np.sum(mask)),
                "centroid_x": float(centroid[0]),
                "centroid_y": float(centroid[1]),
            })
        
        return cluster_info
    
    def _generate_cluster_label(self, titles: List[str]) -> str:
        """Use LLM to generate cluster label."""
        if not titles:
            return "General"
        
        if self.llm:
            try:
                prompt = f"""These paper titles form a research cluster:

{chr(10).join(f'- {t}' for t in titles[:7])}

Generate a short (3-6 word) label describing this research area.
Return ONLY the label, no quotes or explanation."""
                
                response = self.llm.chat(prompt, temperature=0.3, max_tokens=50)
                return response.strip().strip('"\'').strip()
            except Exception as e:
                logger.warning(f"LLM labeling failed: {e}")
        
        # Fallback: extract common words
        import re
        from collections import Counter
        
        words = []
        stopwords = {'the', 'and', 'for', 'with', 'from', 'that', 'this', 'are', 'was', 'were', 'been', 'disease', 'patients', 'study'}
        for title in titles:
            title_words = re.findall(r'\b[a-zA-Z]{4,}\b', title.lower())
            words.extend([w for w in title_words if w not in stopwords])
        
        if words:
            common = Counter(words).most_common(3)
            return " ".join([w[0].title() for w in common])
        
        return f"Cluster ({len(titles)} papers)"
    
    def _store_results(self, run_id, pmids, labels, coords, cluster_info, metadata):
        """Store clustering results in PostgreSQL."""
        import json
        
        with self.db.connect() as conn:
            with conn.cursor() as cur:
                cur.execute("CREATE SCHEMA IF NOT EXISTS analysis")
                
                # Create tables
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS analysis.cluster_runs (
                        run_id UUID PRIMARY KEY,
                        collection_name VARCHAR(100),
                        algorithm VARCHAR(50),
                        n_clusters INTEGER,
                        n_papers INTEGER,
                        parameters JSONB,
                        created_at TIMESTAMP DEFAULT NOW(),
                        is_current BOOLEAN DEFAULT FALSE
                    )
                """)
                
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS analysis.clusters (
                        cluster_id SERIAL PRIMARY KEY,
                        run_id UUID NOT NULL,
                        cluster_num INTEGER NOT NULL,
                        label VARCHAR(200),
                        paper_count INTEGER,
                        centroid_x FLOAT,
                        centroid_y FLOAT
                    )
                """)
                
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS analysis.paper_clusters (
                        id SERIAL PRIMARY KEY,
                        run_id UUID NOT NULL,
                        pmid VARCHAR(20) NOT NULL,
                        cluster_id INTEGER,
                        cluster_num INTEGER,
                        umap_x FLOAT,
                        umap_y FLOAT,
                        title TEXT
                    )
                """)
                
                # Insert run
                cur.execute("""
                    INSERT INTO analysis.cluster_runs 
                    (run_id, collection_name, algorithm, n_clusters, n_papers, parameters)
                    VALUES (%s, %s, %s, %s, %s, %s)
                """, (
                    str(run_id),
                    self.config.collection_name,
                    self.config.algorithm,
                    len([c for c in cluster_info if c["cluster_num"] != -1]),
                    len(pmids),
                    json.dumps({"umap_n_neighbors": self.config.umap_n_neighbors}),
                ))
                
                # Insert clusters
                cluster_id_map = {}
                for info in cluster_info:
                    cur.execute("""
                        INSERT INTO analysis.clusters
                        (run_id, cluster_num, label, paper_count, centroid_x, centroid_y)
                        VALUES (%s, %s, %s, %s, %s, %s)
                        RETURNING cluster_id
                    """, (
                        str(run_id), info["cluster_num"], info["label"],
                        info["paper_count"], info["centroid_x"], info["centroid_y"],
                    ))
                    cluster_id_map[info["cluster_num"]] = cur.fetchone()[0]
                
                # Insert papers in batches using executemany
                values = []
                for pmid, label, coord, meta in zip(pmids, labels, coords, metadata):
                    values.append((
                        str(run_id), pmid, cluster_id_map.get(int(label)),
                        int(label), float(coord[0]), float(coord[1]),
                        meta.get("title", "")[:500],
                    ))
                    
                    if len(values) >= self.config.db_insert_batch_size:
                        cur.executemany("""
                            INSERT INTO analysis.paper_clusters 
                            (run_id, pmid, cluster_id, cluster_num, umap_x, umap_y, title) 
                            VALUES (%s, %s, %s, %s, %s, %s, %s)
                        """, values)
                        values = []
                
                if values:
                    cur.executemany("""
                        INSERT INTO analysis.paper_clusters 
                        (run_id, pmid, cluster_id, cluster_num, umap_x, umap_y, title) 
                        VALUES (%s, %s, %s, %s, %s, %s, %s)
                    """, values)
                
                conn.commit()
    
    def _set_current_run(self, run_id):
        """Mark this run as current."""
        with self.db.connect() as conn:
            with conn.cursor() as cur:
                cur.execute("UPDATE analysis.cluster_runs SET is_current = FALSE")
                cur.execute(
                    "UPDATE analysis.cluster_runs SET is_current = TRUE WHERE run_id = %s",
                    (str(run_id),)
                )
                conn.commit()
    
    def get_current_run(self) -> Optional[Dict]:
        """Get current clustering run metadata."""
        with self.db.connect() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT run_id, collection_name, algorithm, n_clusters, n_papers, created_at
                    FROM analysis.cluster_runs WHERE is_current = TRUE
                """)
                row = cur.fetchone()
                if row:
                    return {
                        "run_id": row[0], "collection_name": row[1],
                        "algorithm": row[2], "n_clusters": row[3],
                        "n_papers": row[4], "created_at": row[5],
                    }
        return None
    
    def get_visualization_data(self, run_id=None):
        """Get data for visualization as DataFrame."""
        import pandas as pd
        
        if run_id is None:
            current = self.get_current_run()
            if not current:
                return None
            run_id = current["run_id"]
        
        with self.db.connect() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT pc.pmid, pc.umap_x AS x, pc.umap_y AS y,
                           pc.cluster_num, COALESCE(c.label, 'Unclustered') AS cluster_label,
                           pc.title
                    FROM analysis.paper_clusters pc
                    LEFT JOIN analysis.clusters c ON pc.cluster_id = c.cluster_id
                    WHERE pc.run_id = %s
                """, (str(run_id),))
                
                return pd.DataFrame(
                    cur.fetchall(),
                    columns=["pmid", "x", "y", "cluster_num", "cluster_label", "title"]
                )
    
    def get_cluster_summary(self, run_id=None) -> List[Dict]:
        """Get summary of clusters."""
        if run_id is None:
            current = self.get_current_run()
            if not current:
                return []
            run_id = current["run_id"]
        
        with self.db.connect() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT cluster_num, label, paper_count, centroid_x, centroid_y
                    FROM analysis.clusters WHERE run_id = %s
                    ORDER BY paper_count DESC
                """, (str(run_id),))
                
                return [
                    {"cluster_num": r[0], "label": r[1], "paper_count": r[2],
                     "centroid_x": r[3], "centroid_y": r[4]}
                    for r in cur.fetchall()
                ]