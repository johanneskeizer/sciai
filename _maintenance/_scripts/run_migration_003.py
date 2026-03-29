#!/usr/bin/env python3
"""Run migration 003: Research Pipeline Rebuild."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from store.db import connect


def main():
    conn = connect()
    cur = conn.cursor()

    migration_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        'migrations', '003_research_pipeline.sql'
    )

    with open(migration_path, 'r') as f:
        sql = f.read()

    # Split into executable statements (skip pure-comment lines)
    statements = []
    current_lines = []
    for line in sql.split('\n'):
        stripped = line.strip()
        if stripped.startswith('--'):
            continue
        current_lines.append(line)
        if stripped.endswith(';'):
            stmt = '\n'.join(current_lines).strip()
            if stmt and stmt not in ('', ';'):
                statements.append(stmt)
            current_lines = []

    for i, stmt in enumerate(statements):
        if not stmt.strip():
            continue
        try:
            cur.execute(stmt)
            print(f'Statement {i+1}: OK')
        except Exception as e:
            print(f'Statement {i+1}: ERROR - {e}')
            conn.rollback()
            raise

    conn.commit()
    print('\nMigration committed successfully.')

    # Verification
    print('\n--- VERIFICATION ---')
    cur.execute("""
        SELECT area_id, name, array_length(cluster_ids, 1) AS n_collections, display_order
        FROM ops.knowledge_areas ORDER BY display_order
    """)
    for row in cur.fetchall():
        print(f'  Area {row[0]:2d} ({row[3]:2d}): {row[1]:45s} | {row[2]} collections')

    cur.execute("""
        SELECT COUNT(DISTINCT cid)
        FROM (SELECT unnest(cluster_ids) AS cid FROM ops.knowledge_areas) sub
    """)
    total = cur.fetchone()[0]
    print(f'\nTotal assigned clusters: {total} (expected 81, 4 unassigned)')

    # Check new tables exist
    for table in ['reviews.research_questions', 'reviews.batch_syntheses', 'reviews.meta_syntheses']:
        cur.execute(f'SELECT COUNT(*) FROM {table}')
        print(f'{table}: {cur.fetchone()[0]} rows (empty, ready)')

    # Check ALTERs applied
    cur.execute("""
        SELECT column_name FROM information_schema.columns
        WHERE table_schema = 'reviews' AND table_name = 'corpus_definitions'
        AND column_name IN ('cluster_ids', 'question_id', 'knowledge_scope', 'built_at', 'last_updated_at')
        ORDER BY column_name
    """)
    cols = [r[0] for r in cur.fetchall()]
    print(f'corpus_definitions new columns: {cols}')

    cur.execute("""
        SELECT column_name FROM information_schema.columns
        WHERE table_schema = 'reviews' AND table_name = 'corpus_papers'
        AND column_name IN ('discovery_tier', 'discovery_method', 'llm_relevance', 'in_scope')
        ORDER BY column_name
    """)
    cols = [r[0] for r in cur.fetchall()]
    print(f'corpus_papers new columns: {cols}')

    conn.close()
    print('\nDone.')


if __name__ == '__main__':
    main()
