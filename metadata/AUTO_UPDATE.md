# Automatic Analytics Updates

This document describes the automatic update system that keeps analytics synchronized with new data.

## Overview

**Problem**: Every time new papers or authors are added to the database, analytics need to be updated:
- New abstracts need vectorization
- New authors need normalization
- New chunks need upload to Weaviate

**Solution**: Automatic incremental updates triggered by:
1. **Cron schedule** - Every 6 hours
2. **Post-ingestion hook** - After pipeline runs
3. **Manual trigger** - On demand

## Components

### 1. incremental_update.py

**Main update script** that processes only new/changed data.

```bash
# Check what needs updating
python incremental_update.py --status-only

# Run incremental update (up to 100 abstracts, 1000 authors)
python incremental_update.py --max-abstracts 100 --max-authors 1000

# Force update everything
python incremental_update.py --force

# Auto mode (respects 24h threshold)
python incremental_update.py --auto
```

**What it does:**
- Detects new abstracts needing vectorization
- Detects new authors needing normalization
- Detects unsynced chunks needing Weaviate upload
- Processes in configurable batches
- Tracks last update time to avoid duplicate work

**Typical output:**
```
2025-11-09 10:00:00 - INFO - Checking for updates...
2025-11-09 10:00:00 - INFO - Status: 247 abstracts, 1523 authors, 315 chunks pending
2025-11-09 10:00:01 - INFO - Vectorizing 100 new abstracts...
2025-11-09 10:02:15 - INFO - Processed 100 papers, 487 chunks
2025-11-09 10:02:16 - INFO - Normalized 1000 new authors
2025-11-09 10:02:45 - INFO - Weaviate upload completed
2025-11-09 10:02:45 - INFO - ✓ Update complete: 100 abstracts, 1000 authors, 487 chunks
UPDATE_SUCCESS abstracts=100 authors=1000 chunks=487
```

---

### 2. post_ingestion_hook.py

**Post-ingestion trigger** that runs after successful data ingestion.

```bash
# Run after ingestion completes
python post_ingestion_hook.py

# Skip if run within last hour
python post_ingestion_hook.py --skip-if-recent

# Custom batch sizes
python post_ingestion_hook.py --max-abstracts 200 --max-authors 2000
```

**Integration with ingestion pipeline:**

Add to [ingestion/runner.py](../ingestion/runner.py) at the end of successful upload:

```python
if stage == "upload" and success:
    # Trigger analytics update
    import subprocess
    from pathlib import Path

    hook_script = Path(__file__).parent.parent / "analytics/post_ingestion_hook.py"
    if hook_script.exists():
        logger.info("Triggering analytics update...")
        subprocess.run(
            [sys.executable, str(hook_script), "--skip-if-recent"],
            check=False  # Don't fail ingestion if analytics fails
        )
```

---

### 3. setup_auto_updates.sh

**Configuration script** for automatic updates.

```bash
# Show current status
./setup_auto_updates.sh

# Install cron job (runs every 6 hours)
./setup_auto_updates.sh --install-cron

# Remove cron job
./setup_auto_updates.sh --remove-cron

# Create manual trigger aliases
./setup_auto_updates.sh --aliases

# Show ingestion integration code
./setup_auto_updates.sh --integrate

# Install everything
./setup_auto_updates.sh --all
```

---

## Setup Guide

### Quick Setup (Recommended)

```bash
cd /ai/opt/jk-ai-suite/apps/sciai/analytics

# Install auto-updates
./setup_auto_updates.sh --all
```

This will:
1. ✅ Install cron job (every 6 hours)
2. ✅ Create manual trigger aliases
3. ✅ Display integration instructions

### Manual Setup

**Step 1: Install Cron Job**

```bash
./setup_auto_updates.sh --install-cron
```

Cron schedule: `0 */6 * * *` (every 6 hours)
Log file: `/tmp/sciai_analytics_cron.log`

**Step 2: Create Aliases (Optional)**

```bash
./setup_auto_updates.sh --aliases
source ~/.sciai_analytics_aliases
```

Available aliases:
- `sciai-update` - Run incremental update
- `sciai-update-status` - Check what needs updating
- `sciai-update-force` - Force update everything
- `sciai-search <query>` - Search scientists/institutions
- `sciai-cluster` - Run clustering analysis

**Step 3: Integrate with Ingestion (Optional)**

Add hook to [ingestion/runner.py](../ingestion/runner.py):

```bash
./setup_auto_updates.sh --integrate
```

Copy the displayed code to your ingestion runner.

---

## Usage Scenarios

### Scenario 1: Daily Batch Ingestion

You run ingestion daily to add new papers.

**Setup:**
```bash
# Install cron for periodic updates
./setup_auto_updates.sh --install-cron

# Integrate with ingestion pipeline
# (add code from --integrate to runner.py)
```

**Workflow:**
1. Cron runs every 6 hours → processes any new data
2. When ingestion completes → hook triggers update immediately
3. Result: Analytics always up-to-date within 6 hours

---

### Scenario 2: Manual Ad-Hoc Ingestion

You manually add papers occasionally.

**Setup:**
```bash
# Create manual aliases
./setup_auto_updates.sh --aliases
source ~/.sciai_analytics_aliases
```

**Workflow:**
1. Add new papers to database
2. Run: `sciai-update`
3. Result: Analytics updated in ~5-10 minutes

---

### Scenario 3: Continuous Ingestion

You continuously ingest papers throughout the day.

**Setup:**
```bash
# Install cron with shorter interval
crontab -e
```

Add:
```
0 */2 * * * PYTHONPATH=/ai/opt/jk-ai-suite/packages/appstack/src python /ai/opt/jk-ai-suite/apps/sciai/analytics/incremental_update.py --auto >> /tmp/sciai_analytics_cron.log 2>&1
```

**Workflow:**
1. Papers ingested continuously
2. Cron runs every 2 hours → processes accumulated changes
3. Result: Analytics lag < 2 hours

---

## Monitoring

### Check Update Status

```bash
python incremental_update.py --status-only
```

Output:
```
Update Status:
  Abstracts pending: 0
  Authors pending: 0
  Chunks pending upload: 0
  Last abstract update: 2025-11-09 10:15:23.456789
  Last author update: 2025-11-09 10:15:45.123456
  Needs update: False
```

### View Cron Logs

```bash
tail -f /tmp/sciai_analytics_cron.log
```

### Check Last Update Time

```bash
cat /tmp/sciai_analytics/auto_update_last_run.txt
```

### Database Queries

```sql
-- Count pending abstracts
SELECT COUNT(*)
FROM pubmed.papers p
WHERE p.abstract IS NOT NULL
  AND length(p.abstract) > 50
  AND NOT EXISTS (
    SELECT 1 FROM ops.chunks c
    JOIN ops.sections s ON s.section_id = c.section_id
    WHERE c.paper_id = p.paper_id AND s.name = 'ABSTRACT_ONLY'
  );

-- Count pending authors
SELECT COUNT(*)
FROM pubmed.authors a
WHERE NOT EXISTS (
  SELECT 1 FROM pubmed.author_mapping am
  WHERE am.author_id = a.author_id
);

-- Count unsynced chunks
SELECT COUNT(*)
FROM ops.chunks
WHERE weav_synced = FALSE;
```

---

## Performance

**Incremental Update Times:**

| Batch Size | Abstracts | Authors | Total Time |
|-----------|-----------|---------|------------|
| Small | 100 papers | 1000 authors | ~5-8 min |
| Medium | 500 papers | 5000 authors | ~20-30 min |
| Large | 1000 papers | 10000 authors | ~45-60 min |

**Resource Usage:**
- CPU: Moderate during embedding
- GPU: High during embedding (if available)
- Memory: ~2-4 GB
- Disk I/O: Low

**Optimization Tips:**
1. Run during off-peak hours
2. Adjust batch sizes based on available resources
3. Use GPU for faster embedding
4. Monitor log files for bottlenecks

---

## Troubleshooting

### Problem: Updates not running

**Check cron:**
```bash
crontab -l | grep incremental_update
```

**Check logs:**
```bash
tail -100 /tmp/sciai_analytics_cron.log
```

**Manual test:**
```bash
python incremental_update.py --status-only
```

---

### Problem: "No updates needed" but data is stale

**Possible causes:**
1. Marker file preventing updates
2. 24-hour threshold not met

**Solution:**
```bash
# Force update
python incremental_update.py --force

# Or delete marker and retry
rm /tmp/sciai_analytics/auto_update_last_run.txt
python incremental_update.py --auto
```

---

### Problem: Updates fail with errors

**Check error logs:**
```bash
grep ERROR /tmp/sciai_analytics_cron.log
```

**Common issues:**
- Database connection failed → Check PG_DSN
- GPU out of memory → Reduce batch size
- Weaviate unavailable → Start Weaviate service

**Recovery:**
```bash
# Run with smaller batches
python incremental_update.py --max-abstracts 50 --max-authors 500
```

---

### Problem: Duplicate processing

**Cause:** Multiple cron jobs or hooks running simultaneously

**Solution:**
```bash
# Check cron
crontab -l | grep incremental

# Remove duplicates
crontab -e
# (delete duplicate lines)

# Check for running processes
ps aux | grep incremental_update
```

---

## Advanced Configuration

### Custom Update Schedule

**Every 2 hours:**
```bash
0 */2 * * * PYTHONPATH=... python .../incremental_update.py --auto
```

**Daily at 3 AM:**
```bash
0 3 * * * PYTHONPATH=... python .../incremental_update.py --force
```

**After specific ingestion:**
```bash
# In your script
./run_ingestion.sh && python analytics/incremental_update.py
```

### Selective Updates

**Only abstracts:**
```python
# In incremental_update.py, modify check_and_update()
if status['abstracts_pending'] > 0:
    results['abstracts'] = run_incremental_abstracts(batch_size=max_abstracts)
# Comment out author/vector sections
```

**Only Weaviate:**
```bash
python -m ingestion.runner --stage upload
```

### Batch Size Tuning

**Based on available time:**
```bash
# Fast (5 min): Small batches
python incremental_update.py --max-abstracts 50 --max-authors 500

# Moderate (15 min): Medium batches
python incremental_update.py --max-abstracts 200 --max-authors 2000

# Slow (30+ min): Large batches
python incremental_update.py --max-abstracts 500 --max-authors 5000
```

**Based on new data volume:**
```bash
# Check pending first
python incremental_update.py --status-only

# Adjust batch size accordingly
if [ $pending_abstracts -lt 100 ]; then
    python incremental_update.py --max-abstracts 100
else
    python incremental_update.py --max-abstracts 500
fi
```

---

## Integration Examples

### Example 1: Airflow DAG

```python
from airflow import DAG
from airflow.operators.bash import BashOperator

with DAG('sciai_analytics_update', schedule_interval='0 */6 * * *') as dag:
    update_task = BashOperator(
        task_id='incremental_update',
        bash_command='python /ai/opt/jk-ai-suite/apps/sciai/analytics/incremental_update.py --auto'
    )
```

### Example 2: Systemd Timer

Create `/etc/systemd/system/sciai-analytics.service`:
```ini
[Unit]
Description=SciAI Analytics Incremental Update

[Service]
Type=oneshot
ExecStart=/ai/opt/.venv/bin/python /ai/opt/jk-ai-suite/apps/sciai/analytics/incremental_update.py --auto
Environment="PYTHONPATH=/ai/opt/jk-ai-suite/packages/appstack/src"
```

Create `/etc/systemd/system/sciai-analytics.timer`:
```ini
[Unit]
Description=Run SciAI Analytics Updates

[Timer]
OnCalendar=*-*-* 0/6:00:00
Persistent=true

[Install]
WantedBy=timers.target
```

Enable:
```bash
sudo systemctl enable sciai-analytics.timer
sudo systemctl start sciai-analytics.timer
```

### Example 3: Post-Commit Hook (Git)

For development workflows:
```bash
# .git/hooks/post-commit
#!/bin/bash
if [[ $(git diff-tree --no-commit-id --name-only -r HEAD) == *"papers.csv"* ]]; then
    python /ai/opt/jk-ai-suite/apps/sciai/analytics/post_ingestion_hook.py
fi
```

---

## Summary

**Automatic updates ensure:**
- ✅ Analytics always reflect latest data
- ✅ No manual intervention required
- ✅ Efficient incremental processing
- ✅ Configurable schedules and batch sizes

**Best Practices:**
1. Install cron for periodic updates
2. Integrate hook with ingestion pipeline
3. Monitor logs regularly
4. Adjust batch sizes based on data volume
5. Use aliases for manual triggers when needed

**Quick Reference:**
```bash
# Status check
sciai-update-status

# Manual update
sciai-update

# Force full update
sciai-update-force

# Check logs
tail -f /tmp/sciai_analytics_cron.log
```
