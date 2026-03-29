-- Step 6: Post-rebuild diagnostic queries
-- Run this after the rechunk (Step 5) completes

-- 1. Basic stats
SELECT 'papers_with_chunks' AS metric, COUNT(DISTINCT paper_id)::text AS val FROM ops.chunks
UNION ALL SELECT 'total_chunks', COUNT(*)::text FROM ops.chunks
UNION ALL SELECT 'avg_chunks_per_paper', ROUND(AVG(cnt), 2)::text FROM (SELECT COUNT(*) cnt FROM ops.chunks GROUP BY paper_id) t
UNION ALL SELECT 'median_chunks_per_paper', PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY cnt)::text FROM (SELECT COUNT(*) cnt FROM ops.chunks GROUP BY paper_id) t;

-- 2. Single-chunk papers
SELECT 'single_chunk_papers' AS metric, COUNT(*)::text AS val
FROM (SELECT paper_id FROM ops.chunks GROUP BY paper_id HAVING COUNT(*) = 1) t;

-- 3. Fulltext coverage
SELECT f.kind,
    COUNT(*) AS total_classified,
    SUM(CASE WHEN EXISTS (SELECT 1 FROM ops.chunks c WHERE c.paper_id = f.paper_id) THEN 1 ELSE 0 END) AS has_chunks,
    ROUND(100.0 * SUM(CASE WHEN EXISTS (SELECT 1 FROM ops.chunks c WHERE c.paper_id = f.paper_id) THEN 1 ELSE 0 END) / COUNT(*), 1) AS coverage_pct
FROM ops.fulltexts f
WHERE f.kind IN ('fulltext_pdf', 'fulltext_html')
GROUP BY f.kind;

-- 4. Correlation
WITH pc AS (SELECT paper_id, COUNT(*) cnt FROM ops.chunks GROUP BY paper_id)
SELECT f.kind,
    ROUND(CORR(f.bytes, pc.cnt)::numeric, 4) AS correlation,
    COUNT(*) AS n
FROM ops.fulltexts f
JOIN pc ON pc.paper_id = f.paper_id
WHERE f.kind IN ('fulltext_pdf', 'fulltext_html') AND f.bytes > 0
GROUP BY f.kind;

-- 5. Landing page contamination check (should be 0)
SELECT COUNT(*) AS landing_chunks
FROM ops.chunks c
JOIN ops.fulltexts f ON f.paper_id = c.paper_id
WHERE f.kind = 'landing';

-- 6. Unchunkable/error papers
SELECT status, COUNT(*) FROM docs.files WHERE status IS NOT NULL GROUP BY status ORDER BY COUNT(*) DESC;

-- 7. Single-chunk fulltext PDF breakdown
WITH single AS (SELECT paper_id FROM ops.chunks GROUP BY paper_id HAVING COUNT(*) = 1)
SELECT f.kind, COUNT(*) AS single_chunk_fulltexts
FROM single s
JOIN ops.fulltexts f ON f.paper_id = s.paper_id
WHERE f.kind IN ('fulltext_pdf', 'fulltext_html')
GROUP BY f.kind;
