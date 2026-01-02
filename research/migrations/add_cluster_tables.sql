-- ============================================================================
-- SciAI Cluster Analysis Schema
-- Migration: add_cluster_tables.sql
-- 
-- This creates the schema and tables for storing vector clustering results
-- used in the Research Cluster Map visualization.
-- 
-- Run with: psql -d your_database -f add_cluster_tables.sql
-- ============================================================================

-- Create schema for analysis results
CREATE SCHEMA IF NOT EXISTS analysis;

-- ============================================================================
-- Clustering Runs - Metadata about each clustering execution
-- ============================================================================
CREATE TABLE IF NOT EXISTS analysis.cluster_runs (
    run_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    collection_name VARCHAR(100) NOT NULL,      -- e.g., 'ClSciAI_Fulltext'
    algorithm VARCHAR(50) NOT NULL,              -- 'kmeans', 'hdbscan'
    n_clusters INTEGER,                          -- Number of clusters found
    n_papers INTEGER,                            -- Total papers processed
    parameters JSONB,                            -- Configuration parameters
    created_at TIMESTAMP DEFAULT NOW(),
    is_current BOOLEAN DEFAULT FALSE             -- Only one run is "current"
);

-- Index for finding current run quickly
CREATE INDEX IF NOT EXISTS idx_cluster_runs_current 
    ON analysis.cluster_runs(is_current) 
    WHERE is_current = TRUE;

-- ============================================================================
-- Clusters - Individual cluster definitions with labels and centroids
-- ============================================================================
CREATE TABLE IF NOT EXISTS analysis.clusters (
    cluster_id SERIAL PRIMARY KEY,
    run_id UUID NOT NULL REFERENCES analysis.cluster_runs(run_id) ON DELETE CASCADE,
    cluster_num INTEGER NOT NULL,                -- Cluster number from algorithm
    label VARCHAR(200),                          -- Human-readable label (LLM generated)
    description TEXT,                            -- Optional longer description
    paper_count INTEGER,                         -- Papers in this cluster
    centroid_x FLOAT,                            -- UMAP x-coordinate of centroid
    centroid_y FLOAT,                            -- UMAP y-coordinate of centroid
    avg_similarity FLOAT,                        -- Average intra-cluster similarity
    created_at TIMESTAMP DEFAULT NOW(),
    
    UNIQUE(run_id, cluster_num)
);

-- Index for cluster lookups
CREATE INDEX IF NOT EXISTS idx_clusters_run 
    ON analysis.clusters(run_id);

-- ============================================================================
-- Paper Clusters - Assignment of papers to clusters with coordinates
-- ============================================================================
CREATE TABLE IF NOT EXISTS analysis.paper_clusters (
    id SERIAL PRIMARY KEY,
    run_id UUID NOT NULL,                        -- Links to cluster_runs
    pmid VARCHAR(20) NOT NULL,                   -- Paper identifier
    cluster_id INTEGER REFERENCES analysis.clusters(cluster_id) ON DELETE SET NULL,
    cluster_num INTEGER,                         -- Cluster number (-1 for noise/unclustered)
    umap_x FLOAT NOT NULL,                       -- UMAP x-coordinate for visualization
    umap_y FLOAT NOT NULL,                       -- UMAP y-coordinate for visualization
    distance_to_centroid FLOAT,                  -- Distance from cluster centroid
    title TEXT,                                  -- Cached paper title for display
    
    UNIQUE(run_id, pmid)
);

-- Indexes for fast lookups
CREATE INDEX IF NOT EXISTS idx_paper_clusters_run 
    ON analysis.paper_clusters(run_id);
CREATE INDEX IF NOT EXISTS idx_paper_clusters_pmid 
    ON analysis.paper_clusters(pmid);
CREATE INDEX IF NOT EXISTS idx_paper_clusters_cluster 
    ON analysis.paper_clusters(cluster_id);

-- ============================================================================
-- Helper function to get current run
-- ============================================================================
CREATE OR REPLACE FUNCTION analysis.get_current_run()
RETURNS TABLE (
    run_id UUID,
    collection_name VARCHAR,
    algorithm VARCHAR,
    n_clusters INTEGER,
    n_papers INTEGER,
    created_at TIMESTAMP
) AS $$
BEGIN
    RETURN QUERY
    SELECT cr.run_id, cr.collection_name, cr.algorithm, 
           cr.n_clusters, cr.n_papers, cr.created_at
    FROM analysis.cluster_runs cr
    WHERE cr.is_current = TRUE
    LIMIT 1;
END;
$$ LANGUAGE plpgsql;

-- ============================================================================
-- Helper function to set a run as current (unsets all others)
-- ============================================================================
CREATE OR REPLACE FUNCTION analysis.set_current_run(target_run_id UUID)
RETURNS VOID AS $$
BEGIN
    -- Unset all
    UPDATE analysis.cluster_runs SET is_current = FALSE;
    -- Set target
    UPDATE analysis.cluster_runs SET is_current = TRUE WHERE run_id = target_run_id;
END;
$$ LANGUAGE plpgsql;

-- ============================================================================
-- View for easy cluster visualization queries
-- ============================================================================
CREATE OR REPLACE VIEW analysis.v_current_clusters AS
SELECT 
    pc.pmid,
    pc.umap_x AS x,
    pc.umap_y AS y,
    pc.cluster_num,
    COALESCE(c.label, 'Unclustered') AS cluster_label,
    pc.title,
    cr.created_at AS run_date
FROM analysis.paper_clusters pc
JOIN analysis.cluster_runs cr ON pc.run_id = cr.run_id
LEFT JOIN analysis.clusters c ON pc.cluster_id = c.cluster_id
WHERE cr.is_current = TRUE;

-- ============================================================================
-- View for cluster summary statistics
-- ============================================================================
CREATE OR REPLACE VIEW analysis.v_cluster_summary AS
SELECT 
    c.cluster_num,
    c.label,
    c.paper_count,
    c.centroid_x,
    c.centroid_y,
    cr.algorithm,
    cr.created_at
FROM analysis.clusters c
JOIN analysis.cluster_runs cr ON c.run_id = cr.run_id
WHERE cr.is_current = TRUE
ORDER BY c.paper_count DESC;

-- ============================================================================
-- Cleanup function to remove old runs (keep last N)
-- ============================================================================
CREATE OR REPLACE FUNCTION analysis.cleanup_old_runs(keep_count INTEGER DEFAULT 5)
RETURNS INTEGER AS $$
DECLARE
    deleted_count INTEGER;
BEGIN
    WITH runs_to_delete AS (
        SELECT run_id
        FROM analysis.cluster_runs
        WHERE is_current = FALSE
        ORDER BY created_at DESC
        OFFSET keep_count
    )
    DELETE FROM analysis.cluster_runs
    WHERE run_id IN (SELECT run_id FROM runs_to_delete);
    
    GET DIAGNOSTICS deleted_count = ROW_COUNT;
    RETURN deleted_count;
END;
$$ LANGUAGE plpgsql;

-- ============================================================================
-- Grant permissions (adjust as needed for your setup)
-- ============================================================================
-- GRANT USAGE ON SCHEMA analysis TO your_app_user;
-- GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA analysis TO your_app_user;
-- GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA analysis TO your_app_user;

-- ============================================================================
-- Example queries
-- ============================================================================

-- Get all papers in current visualization:
-- SELECT * FROM analysis.v_current_clusters;

-- Get cluster summary:
-- SELECT * FROM analysis.v_cluster_summary;

-- Get papers in a specific cluster:
-- SELECT pmid, title FROM analysis.v_current_clusters WHERE cluster_label = 'Nicotinic Receptors';

-- List all runs:
-- SELECT run_id, n_clusters, n_papers, created_at, is_current FROM analysis.cluster_runs ORDER BY created_at DESC;

-- Cleanup old runs (keep last 5):
-- SELECT analysis.cleanup_old_runs(5);

COMMENT ON SCHEMA analysis IS 'Schema for vector clustering analysis and visualization';
COMMENT ON TABLE analysis.cluster_runs IS 'Metadata for each clustering execution';
COMMENT ON TABLE analysis.clusters IS 'Cluster definitions with labels and centroids';
COMMENT ON TABLE analysis.paper_clusters IS 'Paper-to-cluster assignments with UMAP coordinates';