#!/bin/bash
# Quick progress check for the embedding run
PGPASSWORD=jkpwPSTGRS_1955 psql -h 127.0.0.1 -p 5433 -U jk -d sciai -t -A -c "
SELECT
    COUNT(*) AS embeddings_done,
    635243 - COUNT(*) AS remaining,
    ROUND(100.0 * COUNT(*) / 635243, 1) AS pct_complete
FROM ops.chunk_embeddings
"
echo "---"
echo "Log tail:"
tail -3 /tmp/sciai_embed_run.log
echo "---"
echo "Process:"
ps aux | grep "embed" | grep -v grep | head -1
