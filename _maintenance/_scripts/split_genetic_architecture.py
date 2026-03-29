#!/usr/bin/env python3
"""
Split ET_Gen_PR (168 papers) into 3 sub-corpora under ET:Genetic Architecture.

Split logic based on gene_variant field in extractions:
  1. PR: LRRK2-Focused    — <=3 genes AND LRRK2 present (~30 papers)
  2. PR: Multi-Gene / GWAS — >=4 genes (~47 papers)
  3. PR: Single-Gene Other — everything else (~91 papers)

All operations in a single transaction with verification before commit.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from store.db import connect as db_connect


def main():
    conn = db_connect()
    try:
        cur = conn.cursor()

        # =====================================================================
        # Step 1: Look up corpus IDs
        # =====================================================================
        cur.execute("""
            SELECT corpus_id, name, parent_corpus_id
            FROM reviews.corpus_definitions
            WHERE name LIKE '%%Genetic%%' OR name LIKE '%%ET_Gen%%'
            ORDER BY corpus_id
        """)
        rows = cur.fetchall()
        print("=== Existing corpora ===")
        grandparent_id = None
        source_id = None
        for cid, name, parent in rows:
            print(f"  corpus_id={cid}  parent={parent}  name={name}")
            name_lower = name.lower()
            if 'genetic' in name_lower and 'arch' in name_lower and 'PR' not in name and 'Review' not in name:
                grandparent_id = cid
            if 'ET_Gen_PR' in name:
                source_id = cid

        if grandparent_id is None:
            print("ERROR: Could not find ET:Genetic Architecture corpus")
            return
        if source_id is None:
            print("ERROR: Could not find ET_Gen_PR corpus")
            return

        print(f"\nGrandparent (ET:Genetic Architecture): corpus_id={grandparent_id}")
        print(f"Source (ET_Gen_PR): corpus_id={source_id}")

        # Verify source paper count
        cur.execute("""
            SELECT COUNT(DISTINCT pmid) FROM reviews.extractions
            WHERE corpus_id = %s
        """, (source_id,))
        total_source = cur.fetchone()[0]
        print(f"Source extraction count: {total_source}")

        # =====================================================================
        # Step 2: Classify PMIDs by split logic
        # =====================================================================

        # LRRK2-Focused: array gene_variant, <=3 genes, contains LRRK2
        cur.execute("""
            SELECT DISTINCT e.pmid
            FROM reviews.extractions e
            WHERE e.corpus_id = %s
              AND jsonb_typeof(e.extraction->'gene_variant') = 'array'
              AND (
                SELECT COUNT(*)
                FROM jsonb_array_elements_text(e.extraction->'gene_variant')
              ) <= 3
              AND e.extraction->'gene_variant' @> '"LRRK2"'
        """, (source_id,))
        lrrk2_pmids = {r[0] for r in cur.fetchall()}

        # Multi-Gene / GWAS: array gene_variant, >=4 genes
        cur.execute("""
            SELECT DISTINCT e.pmid
            FROM reviews.extractions e
            WHERE e.corpus_id = %s
              AND jsonb_typeof(e.extraction->'gene_variant') = 'array'
              AND (
                SELECT COUNT(*)
                FROM jsonb_array_elements_text(e.extraction->'gene_variant')
              ) >= 4
        """, (source_id,))
        multi_pmids = {r[0] for r in cur.fetchall()}

        # Single-Gene Other: everything else from ET_Gen_PR
        cur.execute("""
            SELECT DISTINCT e.pmid
            FROM reviews.extractions e
            WHERE e.corpus_id = %s
        """, (source_id,))
        all_pmids = {r[0] for r in cur.fetchall()}
        single_pmids = all_pmids - lrrk2_pmids - multi_pmids

        # Verify no overlap
        overlap_lm = lrrk2_pmids & multi_pmids
        if overlap_lm:
            print(f"WARNING: {len(overlap_lm)} PMIDs in both LRRK2 and Multi-Gene: {overlap_lm}")
            # A paper with LRRK2 + <=3 genes can't also have >=4 genes, so this shouldn't happen
            return

        total_split = len(lrrk2_pmids) + len(multi_pmids) + len(single_pmids)
        print(f"\n=== Split results ===")
        print(f"  LRRK2-Focused:     {len(lrrk2_pmids)} papers")
        print(f"  Multi-Gene / GWAS: {len(multi_pmids)} papers")
        print(f"  Single-Gene Other: {len(single_pmids)} papers")
        print(f"  Total:             {total_split}")
        print(f"  Source total:       {total_source}")

        if total_split != total_source:
            print(f"ERROR: Split total ({total_split}) != source total ({total_source})")
            return

        # =====================================================================
        # Step 3: Create 3 new corpus_definitions
        # =====================================================================
        subcorpora = [
            ('PR: LRRK2-Focused',
             'Genetic architecture of Parkinson disease: LRRK2-focused studies',
             lrrk2_pmids),
            ('PR: Single-Gene Other',
             'Genetic architecture of Parkinson disease: single-gene studies (non-LRRK2)',
             single_pmids),
            ('PR: Multi-Gene / GWAS',
             'Genetic architecture of Parkinson disease: multi-gene and GWAS studies',
             multi_pmids),
        ]

        new_corpus_ids = {}
        for name, rq, pmids in subcorpora:
            cur.execute("""
                INSERT INTO reviews.corpus_definitions
                  (name, research_question, parent_corpus_id, created_at)
                VALUES (%s, %s, %s, NOW())
                RETURNING corpus_id
            """, (name, rq, grandparent_id))
            new_id = cur.fetchone()[0]
            new_corpus_ids[name] = (new_id, pmids)
            print(f"\nCreated corpus '{name}' -> corpus_id={new_id}")

        # =====================================================================
        # Step 4: Populate corpus_papers
        # =====================================================================
        for name, (new_id, pmids) in new_corpus_ids.items():
            if not pmids:
                continue
            values = [(new_id, pmid, 'split_from_ET_Gen_PR') for pmid in pmids]
            cur.executemany("""
                INSERT INTO reviews.corpus_papers (corpus_id, pmid, inclusion_method)
                VALUES (%s, %s, %s)
            """, values)
            print(f"  Inserted {len(pmids)} papers into corpus_papers for '{name}'")

        # =====================================================================
        # Step 5: Copy extractions
        # =====================================================================
        for name, (new_id, pmids) in new_corpus_ids.items():
            if not pmids:
                continue
            pmid_list = list(pmids)
            cur.execute("""
                INSERT INTO reviews.extractions
                  (corpus_id, schema_id, pmid, title, year, extraction,
                   extraction_confidence, extraction_notes, llm_provider, llm_model,
                   schema_version, schema_snapshot)
                SELECT %s, e.schema_id, e.pmid, e.title, e.year, e.extraction,
                       e.extraction_confidence, e.extraction_notes, e.llm_provider, e.llm_model,
                       e.schema_version, e.schema_snapshot
                FROM reviews.extractions e
                WHERE e.corpus_id = %s
                  AND e.pmid = ANY(%s)
            """, (new_id, source_id, pmid_list))
            copied = cur.rowcount
            print(f"  Copied {copied} extractions for '{name}'")

        # =====================================================================
        # Step 6: Verify before commit
        # =====================================================================
        print("\n=== Verification ===")
        cur.execute("""
            SELECT cd.name, cd.corpus_id, cd.parent_corpus_id,
                   COUNT(DISTINCT cp.pmid) as papers,
                   (SELECT COUNT(*) FROM reviews.extractions e
                    WHERE e.corpus_id = cd.corpus_id) as extractions
            FROM reviews.corpus_definitions cd
            LEFT JOIN reviews.corpus_papers cp ON cd.corpus_id = cp.corpus_id
            WHERE cd.parent_corpus_id = %s
               OR cd.corpus_id = %s
            GROUP BY cd.corpus_id, cd.name, cd.parent_corpus_id
            ORDER BY cd.name
        """, (grandparent_id, grandparent_id))

        print(f"{'Name':<35} {'ID':>4} {'Parent':>6} {'Papers':>7} {'Extractions':>12}")
        print("-" * 70)
        total_new_papers = 0
        for row_name, cid, parent, papers, extractions in cur.fetchall():
            print(f"{row_name:<35} {cid:>4} {parent or '':>6} {papers:>7} {extractions:>12}")
            if row_name.startswith('PR:'):
                total_new_papers += papers

        print(f"\nTotal papers across 3 new sub-corpora: {total_new_papers}")
        if total_new_papers == total_source:
            print("PASS: Total matches source")
        else:
            print(f"FAIL: Expected {total_source}, got {total_new_papers}")
            conn.rollback()
            print("ROLLED BACK")
            return

        # Check each sub-corpus has matching paper/extraction counts
        ok = True
        for name, (new_id, pmids) in new_corpus_ids.items():
            cur.execute("SELECT COUNT(*) FROM reviews.corpus_papers WHERE corpus_id = %s", (new_id,))
            pc = cur.fetchone()[0]
            cur.execute("SELECT COUNT(*) FROM reviews.extractions WHERE corpus_id = %s", (new_id,))
            ec = cur.fetchone()[0]
            if pc != len(pmids) or ec != len(pmids):
                print(f"FAIL: '{name}' expected {len(pmids)} papers/extractions, got {pc}/{ec}")
                ok = False

        if not ok:
            conn.rollback()
            print("ROLLED BACK due to count mismatch")
            return

        conn.commit()
        print("\nCOMMITTED successfully.")

    except Exception as e:
        conn.rollback()
        print(f"ERROR: {e}")
        raise
    finally:
        conn.close()


if __name__ == '__main__':
    main()
