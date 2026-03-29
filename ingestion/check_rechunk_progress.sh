#!/bin/bash
# Quick progress check for the rechunk operation
PGPASSWORD=jkpwPSTGRS_1955 psql -h 127.0.0.1 -p 5433 -U jk -d sciai -t -A -c "
SELECT
    COUNT(DISTINCT paper_id) AS papers_chunked,
    COUNT(*) AS total_chunks,
    ROUND(COUNT(*)::numeric / NULLIF(COUNT(DISTINCT paper_id), 0), 1) AS avg_chunks_per_paper,
    69407 - COUNT(DISTINCT paper_id) AS papers_remaining
FROM ops.chunks
"
echo "---"
PGPASSWORD=jkpwPSTGRS_1955 psql -h 127.0.0.1 -p 5433 -U jk -d sciai -t -A -c "
SELECT status, COUNT(*) FROM docs.files WHERE status IS NOT NULL GROUP BY status ORDER BY COUNT(*) DESC
"
