#!/usr/bin/env bash
#
# run_pd_pipeline.sh - Automated PD monitoring pipeline
#
# This script runs the full PD monitoring pipeline:
# 1. Scrapes PD websites for new content
# 2. Syncs content to Weaviate for semantic search
#
# Usage:
#   ./run_pd_pipeline.sh [--log-file PATH]
#
# For monthly automation, add to crontab:
#   0 2 1 * * /ai/opt/jk-ai-suite/apps/sciai/acquisition/websites/run_pd_pipeline.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/ai/opt/.venv/bin/python}"
LOG_FILE="${LOG_FILE:-/tmp/pd_pipeline_$(date +%Y%m%d_%H%M%S).log}"

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --log-file)
            LOG_FILE="$2"
            shift 2
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

echo "==============================================="
echo "PD Monitoring Pipeline - $(date)"
echo "==============================================="
echo "Log file: $LOG_FILE"
echo ""

# Function to log with timestamp
log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG_FILE"
}

# Step 1: Scrape PD websites
log "Step 1: Scraping PD websites..."
if "$PYTHON_BIN" "$SCRIPT_DIR/monthly_pd_summary_agent.py" 2>&1 | tee -a "$LOG_FILE"; then
    log "✓ Scraping completed successfully"
else
    log "✗ Scraping failed with exit code $?"
    exit 1
fi

echo ""

# Step 2: Sync to Weaviate
log "Step 2: Syncing content to Weaviate..."
if "$PYTHON_BIN" "$SCRIPT_DIR/pd_to_weaviate.py" --limit 2000 2>&1 | tee -a "$LOG_FILE"; then
    log "✓ Weaviate sync completed successfully"
else
    log "✗ Weaviate sync failed with exit code $?"
    exit 1
fi

echo ""
log "==============================================="
log "PD Pipeline completed successfully"
log "==============================================="

# Optionally send notification (uncomment if needed)
# echo "PD monitoring pipeline completed at $(date)" | mail -s "PD Pipeline Success" user@example.com
