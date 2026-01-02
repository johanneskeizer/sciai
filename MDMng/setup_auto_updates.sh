#!/usr/bin/env bash
#
# setup_auto_updates.sh - Configure automatic metadata management updates
#
# This script sets up automatic triggers for MDMng updates:
# 1. Cron job for periodic updates
# 2. Post-ingestion hook integration
# 3. Manual trigger commands
#
# Usage:
#   ./setup_auto_updates.sh                    # Show current status
#   ./setup_auto_updates.sh --install-cron     # Install cron job
#   ./setup_auto_updates.sh --remove-cron      # Remove cron job
#   ./setup_auto_updates.sh --all              # Install everything

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/ai/opt/.venv/bin/python}"

# Colors for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

echo "================================================"
echo "SciAI Metadata Management - Auto-Update Setup"
echo "================================================"
echo ""

# Function to install cron job
install_cron() {
    echo -e "${YELLOW}Installing cron job for automatic updates...${NC}"
    
    
    
    # Check if cron job already exists
    if crontab -l 2>/dev/null | grep -q "incremental_update.py"; then
        echo -e "${YELLOW}Cron job already exists. Updating...${NC}"
        # Remove old entry
        crontab -l 2>/dev/null | grep -v "incremental_update.py" | crontab -
    fi
    
    # Add new entry
    (crontab -l 2>/dev/null; echo "$CRON_JOB") | crontab -
    
    echo -e "${GREEN}✓ Cron job installed${NC}"
    echo "  Schedule: Every 6 hours (0 */6 * * *)"
    echo "  Log file: /tmp/sciai_mdmng_cron.log"
    echo ""
}

# Function to remove cron job
remove_cron() {
    echo -e "${YELLOW}Removing cron job...${NC}"
    
    if crontab -l 2>/dev/null | grep -q "incremental_update.py"; then
        crontab -l 2>/dev/null | grep -v "incremental_update.py" | crontab -
        echo -e "${GREEN}✓ Cron job removed${NC}"
    else
        echo "No cron job found"
    fi
    echo ""
}

# Function to show current configuration
show_config() {
    echo "Current Configuration:"
    echo "====================="
    echo ""
    
    # Check cron
    echo "Cron Job Status:"
    if crontab -l 2>/dev/null | grep -q "incremental_update.py"; then
        echo -e "  ${GREEN}✓ Installed${NC}"
        echo "  Schedule:"
        crontab -l 2>/dev/null | grep "incremental_update.py" | sed 's/^/    /'
    else
        echo -e "  ${YELLOW}✗ Not installed${NC}"
    fi
    echo ""
    
    # Check marker files
    echo "Last Update Times:"
    MARKER_DIR="/tmp/sciai_mdmng"
    if [ -f "$MARKER_DIR/auto_update_last_run.txt" ]; then
        echo "  Last auto-update: $(cat $MARKER_DIR/auto_update_last_run.txt)"
    else
        echo "  No auto-updates run yet"
    fi
    if [ -f "$MARKER_DIR/hook_last_run.txt" ]; then
        echo "  Last hook run: $(cat $MARKER_DIR/hook_last_run.txt)"
    fi
    echo ""
    
    # Check environment
    echo "Environment Variables:"
    echo "  WEAVIATE_CLASS_SCIAI_METADATA=${WEAVIATE_CLASS_SCIAI_METADATA:-ClSciAI_Metadata}"
    echo "  WEAVIATE_CLASS_SCIAI_FULLTEXT=${WEAVIATE_CLASS_SCIAI_FULLTEXT:-ClSciAI_Fulltext}"
    echo ""
    

}

# Function to create manual trigger aliases
create_aliases() {
    ALIAS_FILE="$HOME/.sciai_mdmng_aliases"
    
    cat > "$ALIAS_FILE" << 'EOF'
# SciAI Metadata Management - Manual Triggers
# Source this file in your .bashrc: source ~/.sciai_mdmng_aliases

export PYTHONPATH="/ai/opt/jk-ai-suite/packages/appstack/src:$PYTHONPATH"

alias sciai-update='python /ai/opt/jk-ai-suite/apps/sciai/MDMng/incremental_update.py'
alias sciai-status='python /ai/opt/jk-ai-suite/apps/sciai/MDMng/incremental_update.py --status-only'
alias sciai-metadata='python /ai/opt/jk-ai-suite/apps/sciai/MDMng/metadata_vectorization.py'
alias sciai-authors='python /ai/opt/jk-ai-suite/apps/sciai/MDMng/normalize_authors.py'
alias sciai-mesh='python /ai/opt/jk-ai-suite/apps/sciai/MDMng/normalize_mesh_terms.py'
alias sciai-pipeline='cd /ai/opt/jk-ai-suite/apps/sciai/MDMng && ./run_full_mdmng_pipeline.sh'
EOF
    
    echo -e "${GREEN}✓ Created manual trigger aliases${NC}"
    echo "  File: $ALIAS_FILE"
    echo ""
    echo "To use, add to your .bashrc:"
    echo "  source $ALIAS_FILE"
    echo ""
    echo "Available commands:"
    echo "  sciai-status     - Check what needs updating"
    echo "  sciai-update     - Run incremental update"
    echo "  sciai-metadata   - Run metadata vectorization"
    echo "  sciai-authors    - Run author normalization"
    echo "  sciai-mesh       - Run MeSH normalization"
    echo "  sciai-pipeline   - Run full pipeline"
    echo ""
}

# Function to show runner.py integration code
show_integration() {
    echo -e "${YELLOW}Runner.py Integration Code${NC}"
    echo ""
    echo "Add this to runner.py after the upload stage completes:"
    echo ""
    cat << 'EOF'
# ============================================================
# POST-INGESTION HOOK - Add after upload stage success
# ============================================================
if stage == "upload" and success:
    # Trigger metadata management update
    import subprocess
    from pathlib import Path
    
    hook_script = Path(__file__).parent / "MDMng/post_ingestion_hook.py"
    if hook_script.exists():
        logger.info("Triggering MDMng post-ingestion hook...")
        try:
            subprocess.run(
                [sys.executable, str(hook_script), "--skip-if-recent"],
                check=False,  # Don't fail ingestion if MDMng fails
                capture_output=True
            )
        except Exception as e:
            logger.warning(f"MDMng hook failed: {e}")
# ============================================================
EOF
    echo ""
}

# Function to verify installation
verify_installation() {
    echo -e "${YELLOW}Verifying MDMng Installation...${NC}"
    echo ""
    
    MISSING=0
    
    # Check required files
    FILES=(
        "metadata_vectorization.py"
        "normalize_authors.py"
        "normalize_mesh_terms.py"
        "incremental_update.py"
        "post_ingestion_hook.py"
        "run_full_mdmng_pipeline.sh"
    )
    
    for f in "${FILES[@]}"; do
        if [ -f "$SCRIPT_DIR/$f" ]; then
            echo -e "  ${GREEN}✓${NC} $f"
        else
            echo -e "  ${RED}✗${NC} $f (MISSING)"
            MISSING=$((MISSING + 1))
        fi
    done
    
    echo ""
    
    if [ $MISSING -eq 0 ]; then
        echo -e "${GREEN}✓ All MDMng files present${NC}"
    else
        echo -e "${RED}✗ $MISSING files missing${NC}"
    fi
    echo ""
}

# Parse arguments
if [ $# -eq 0 ]; then
    show_config
    echo "Options:"
    echo "  --install-cron    Install automatic update cron job"
    echo "  --remove-cron     Remove cron job"
    echo "  --aliases         Create manual trigger aliases"
    echo "  --integrate       Show runner.py integration code"
    echo "  --verify          Verify installation"
    echo "  --all             Install cron + aliases"
    exit 0
fi

while [ $# -gt 0 ]; do
    case $1 in
        --install-cron)
            install_cron
            shift
            ;;
        --remove-cron)
            remove_cron
            shift
            ;;
        --aliases)
            create_aliases
            shift
            ;;
        --integrate)
            show_integration
            shift
            ;;
        --verify)
            verify_installation
            shift
            ;;
        --all)
            install_cron
            create_aliases
            verify_installation
            shift
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

echo -e "${GREEN}================================================${NC}"
echo -e "${GREEN}Setup complete!${NC}"
echo -e "${GREEN}================================================${NC}"