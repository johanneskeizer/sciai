"""
Corpus management: create, build, refresh, query corpora.

A corpus is a defined set of papers that serves as the foundation for
systematic reviews, research questions, and bibliometric analysis.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Optional, List, Dict, Any, Set, Tuple

from psycopg.rows import dict_row
from psycopg.types.json import Json
import re

logger = logging.getLogger(__name__)

from corpus.search_query import (
    SearchQuery, SearchField, BooleanOp,
    parse_query_string, build_multi_field_query,
    build_search_sql, parse_boolean_query as parse_boolean_query_ast
)


# Boolean query parser lives in corpus.search_query (the only active implementation).
# A duplicate parser was removed from here 2026-03-28 (was defined but never called).


@dataclass
class CorpusDefinition:
    """Data class for corpus definition criteria."""
    name: str
    description: Optional[str] = None
    semantic_query: Optional[str] = None
    # New: Boolean keyword query (e.g., "(nicotine OR smoking) AND neuroprotection")
    keyword_query: Optional[str] = None
    # Legacy fields (kept for backwards compatibility)
    keyword_title: List[str] = field(default_factory=list)
    keyword_abstract: List[str] = field(default_factory=list)
    keyword_any: List[str] = field(default_factory=list)
    keyword_exclude: List[str] = field(default_factory=list)
    year_from: Optional[int] = None
    year_to: Optional[int] = None
    study_types: List[str] = field(default_factory=list)
    mesh_include: List[str] = field(default_factory=list)
    mesh_exclude: List[str] = field(default_factory=list)
    mesh_expand: bool = False
    author_names: List[str] = field(default_factory=list)
    journal_names: List[str] = field(default_factory=list)
    semantic_threshold: float = 0.5
    semantic_limit: int = 500
    combine_mode: str = 'intersection'  # or 'union'
    research_question: Optional[str] = None
    parent_corpus_id: Optional[int] = None

    def to_db_params(self) -> Dict[str, Any]:
        """Convert to database insert parameters."""
        return {
            'name': self.name,
            'description': self.description,
            'semantic_query': self.semantic_query,
            'keyword_query': self.keyword_query,
            'keyword_title': self.keyword_title or None,
            'keyword_abstract': self.keyword_abstract or None,
            'keyword_any': self.keyword_any or None,
            'keyword_exclude': self.keyword_exclude or None,
            'year_from': self.year_from,
            'year_to': self.year_to,
            'study_types': self.study_types or None,
            'mesh_include': self.mesh_include or None,
            'mesh_exclude': self.mesh_exclude or None,
            'mesh_expand': self.mesh_expand,
            'author_names': self.author_names or None,
            'journal_names': self.journal_names or None,
            'semantic_threshold': self.semantic_threshold,
            'semantic_limit': self.semantic_limit,
            'combine_mode': self.combine_mode,
            'research_question': self.research_question,
            'parent_corpus_id': self.parent_corpus_id,
        }


REVIEW_PUB_TYPES = {
    'Review', 'Systematic Review', 'Meta-Analysis',
    'Practice Guideline', 'Guideline'
}


def classify_methodology(pub_type) -> str:
    """Classify a paper as 'review' or 'primary' based on pub_type.
    pub_type is a list or None (from pubmed.papers.pub_type).
    """
    if pub_type and any(t in REVIEW_PUB_TYPES for t in pub_type):
        return 'review'
    return 'primary'


class CorpusManager:
    """Manages corpus definitions and membership."""

    def __init__(self, db_connection, weaviate_client=None):
        """
        Initialize CorpusManager.

        Args:
            db_connection: psycopg2 connection or callable returning one
            weaviate_client: Weaviate client for semantic search (optional)
        """
        self._conn_factory = db_connection if callable(db_connection) else lambda: db_connection
        self.weaviate = weaviate_client

    def _conn(self):
        """Get database connection."""
        return self._conn_factory()

    # =========================================================================
    # Corpus CRUD Operations
    # =========================================================================

    def create_corpus(self, definition: CorpusDefinition) -> int:
        """
        Create a new corpus definition.
        Returns corpus_id.
        Does NOT build the corpus (call build_corpus separately).
        """
        params = definition.to_db_params()

        with self._conn() as conn, conn.cursor() as cur:
            cur.execute("""
                INSERT INTO reviews.corpus_definitions (
                    name, description, semantic_query, keyword_query,
                    keyword_title, keyword_abstract, keyword_any, keyword_exclude,
                    year_from, year_to, study_types,
                    mesh_include, mesh_exclude, mesh_expand,
                    author_names, journal_names,
                    semantic_threshold, semantic_limit, combine_mode,
                    research_question, parent_corpus_id
                ) VALUES (
                    %(name)s, %(description)s, %(semantic_query)s, %(keyword_query)s,
                    %(keyword_title)s, %(keyword_abstract)s, %(keyword_any)s, %(keyword_exclude)s,
                    %(year_from)s, %(year_to)s, %(study_types)s,
                    %(mesh_include)s, %(mesh_exclude)s, %(mesh_expand)s,
                    %(author_names)s, %(journal_names)s,
                    %(semantic_threshold)s, %(semantic_limit)s, %(combine_mode)s,
                    %(research_question)s, %(parent_corpus_id)s
                )
                RETURNING corpus_id
            """, params)
            corpus_id = cur.fetchone()[0]
            conn.commit()
            return corpus_id

    def update_corpus_definition(self, corpus_id: int, definition: CorpusDefinition) -> bool:
        """
        Update an existing corpus definition.
        Returns True if successful.
        Does NOT rebuild the corpus (call build_corpus separately).
        """
        params = definition.to_db_params()
        params['corpus_id'] = corpus_id

        with self._conn() as conn, conn.cursor() as cur:
            cur.execute("""
                UPDATE reviews.corpus_definitions SET
                    name = %(name)s,
                    description = %(description)s,
                    semantic_query = %(semantic_query)s,
                    keyword_query = %(keyword_query)s,
                    keyword_title = %(keyword_title)s,
                    keyword_abstract = %(keyword_abstract)s,
                    keyword_any = %(keyword_any)s,
                    keyword_exclude = %(keyword_exclude)s,
                    year_from = %(year_from)s,
                    year_to = %(year_to)s,
                    study_types = %(study_types)s,
                    mesh_include = %(mesh_include)s,
                    mesh_exclude = %(mesh_exclude)s,
                    mesh_expand = %(mesh_expand)s,
                    author_names = %(author_names)s,
                    journal_names = %(journal_names)s,
                    semantic_threshold = %(semantic_threshold)s,
                    semantic_limit = %(semantic_limit)s,
                    combine_mode = %(combine_mode)s,
                    research_question = %(research_question)s,
                    updated_at = NOW()
                WHERE corpus_id = %(corpus_id)s
                RETURNING corpus_id
            """, params)
            result = cur.fetchone()
            conn.commit()
            return result is not None

    def build_corpus(self, corpus_id: int, progress_callback=None) -> Dict[str, Any]:
        """
        Execute corpus definition to populate corpus_papers.

        Steps:
        1. Run keyword search on pubmed.papers
        2. Run semantic search on Weaviate (if semantic_query provided)
        3. Apply MeSH filters
        4. Apply year/author/journal filters
        5. Combine results per combine_mode
        6. Insert into corpus_papers
        7. Compute and cache statistics

        Returns:
            {
                'paper_count': int,
                'by_method': {'keyword': int, 'semantic': int, 'both': int},
                'stats': {...}
            }
        """
        # Get corpus definition
        definition = self._get_definition(corpus_id)
        if not definition:
            raise ValueError(f"Corpus {corpus_id} not found")

        # Clear existing papers (rebuild)
        with self._conn() as conn, conn.cursor() as cur:
            cur.execute("DELETE FROM reviews.corpus_papers WHERE corpus_id = %s", (corpus_id,))
            cur.execute("DELETE FROM reviews.corpus_stats WHERE corpus_id = %s", (corpus_id,))
            conn.commit()

        # Step 1: Keyword search
        keyword_pmids = self._keyword_search(definition)
        if progress_callback:
            progress_callback('keyword', len(keyword_pmids))

        # Step 2: Semantic search
        semantic_results = {}
        if definition.get('semantic_query'):
            semantic_results = self._semantic_search(
                definition['semantic_query'],
                definition.get('semantic_threshold', 0.5),
                definition.get('semantic_limit', 500)
            )
            if progress_callback:
                progress_callback('semantic', len(semantic_results))

        # Step 3 & 4: Apply filters
        all_pmids = keyword_pmids | set(semantic_results.keys())
        filtered_pmids = self._apply_filters(all_pmids, definition)
        if progress_callback:
            progress_callback('filtered', len(filtered_pmids))

        # Step 5: Combine per mode
        if definition.get('combine_mode') == 'intersection':
            if keyword_pmids and semantic_results:
                final_pmids = keyword_pmids & set(semantic_results.keys()) & filtered_pmids
            else:
                final_pmids = (keyword_pmids or set(semantic_results.keys())) & filtered_pmids
        else:  # union
            final_pmids = filtered_pmids

        # Step 6: Insert papers
        by_method = {'keyword': 0, 'semantic': 0, 'both': 0}
        with self._conn() as conn, conn.cursor() as cur:
            # Batch fetch pub_type for methodology classification
            pmid_list = list(final_pmids)
            cur.execute(
                "SELECT pmid, pub_type FROM pubmed.papers WHERE pmid = ANY(%s)",
                ([str(p) for p in pmid_list],)
            )
            pub_type_map = {int(row[0]): row[1] for row in cur.fetchall()}

            for pmid in final_pmids:
                in_keyword = pmid in keyword_pmids
                in_semantic = pmid in semantic_results

                if in_keyword and in_semantic:
                    method = 'both'
                    by_method['both'] += 1
                elif in_semantic:
                    method = 'semantic'
                    by_method['semantic'] += 1
                else:
                    method = 'keyword'
                    by_method['keyword'] += 1

                score = semantic_results.get(pmid)
                methodology = classify_methodology(pub_type_map.get(pmid))

                cur.execute("""
                    INSERT INTO reviews.corpus_papers (corpus_id, pmid, inclusion_method, semantic_score, methodology)
                    VALUES (%s, %s, %s, %s, %s)
                    ON CONFLICT (corpus_id, pmid) DO UPDATE SET
                        inclusion_method = EXCLUDED.inclusion_method,
                        semantic_score = EXCLUDED.semantic_score,
                        methodology = EXCLUDED.methodology
                """, (corpus_id, pmid, method, score, methodology))

            # Update paper count
            cur.execute("""
                UPDATE reviews.corpus_definitions
                SET paper_count = %s, last_refreshed = NOW(), updated_at = NOW()
                WHERE corpus_id = %s
            """, (len(final_pmids), corpus_id))

            conn.commit()

        # Step 7: Compute statistics
        stats = self._compute_stats(corpus_id, list(final_pmids))

        return {
            'paper_count': len(final_pmids),
            'by_method': by_method,
            'stats': stats
        }

    def refresh_corpus(self, corpus_id: int) -> Dict[str, Any]:
        """
        Re-run corpus definition (for when new papers are added to SciAI).
        Preserves manual inclusions/exclusions.
        """
        # Get manually modified papers before rebuild
        with self._conn() as conn, conn.cursor(row_factory=dict_row) as cur:
            cur.execute("""
                SELECT pmid, manually_included, manually_excluded, exclusion_reason
                FROM reviews.corpus_papers
                WHERE corpus_id = %s AND (manually_included OR manually_excluded)
            """, (corpus_id,))
            manual_overrides = {row['pmid']: row for row in cur.fetchall()}

        # Rebuild
        result = self.build_corpus(corpus_id)

        # Restore manual overrides
        if manual_overrides:
            with self._conn() as conn, conn.cursor() as cur:
                # Batch fetch pub_type for methodology classification
                override_pmids = list(manual_overrides.keys())
                cur.execute(
                    "SELECT pmid, pub_type FROM pubmed.papers WHERE pmid = ANY(%s)",
                    ([str(p) for p in override_pmids],)
                )
                pub_type_map = {int(row[0]): row[1] for row in cur.fetchall()}

                for pmid, override in manual_overrides.items():
                    methodology = classify_methodology(pub_type_map.get(pmid))
                    cur.execute("""
                        INSERT INTO reviews.corpus_papers
                            (corpus_id, pmid, inclusion_method, manually_included, manually_excluded, exclusion_reason, methodology)
                        VALUES (%s, %s, 'manual', %s, %s, %s, %s)
                        ON CONFLICT (corpus_id, pmid) DO UPDATE SET
                            manually_included = EXCLUDED.manually_included,
                            manually_excluded = EXCLUDED.manually_excluded,
                            exclusion_reason = EXCLUDED.exclusion_reason,
                            methodology = EXCLUDED.methodology
                    """, (corpus_id, pmid, override['manually_included'],
                          override['manually_excluded'], override['exclusion_reason'],
                          methodology))
                conn.commit()

        return result

    def get_corpus_papers(self, corpus_id: int, include_excluded: bool = False) -> List[int]:
        """Return list of PMIDs in corpus."""
        with self._conn() as conn, conn.cursor() as cur:
            if include_excluded:
                cur.execute("""
                    SELECT pmid FROM reviews.corpus_papers WHERE corpus_id = %s
                """, (corpus_id,))
            else:
                cur.execute("""
                    SELECT pmid FROM reviews.corpus_papers
                    WHERE corpus_id = %s AND NOT manually_excluded
                """, (corpus_id,))
            return [row[0] for row in cur.fetchall()]

    def get_corpus_stats(self, corpus_id: int) -> Dict[str, Any]:
        """Return statistics for corpus from cache."""
        with self._conn() as conn, conn.cursor(row_factory=dict_row) as cur:
            cur.execute("""
                SELECT stat_type, stat_key, stat_count
                FROM reviews.corpus_stats
                WHERE corpus_id = %s
                ORDER BY stat_type, stat_count DESC
            """, (corpus_id,))

            stats = {}
            for row in cur.fetchall():
                stat_type = row['stat_type']
                if stat_type not in stats:
                    stats[stat_type] = []
                stats[stat_type].append({
                    'key': row['stat_key'],
                    'count': row['stat_count']
                })

            return stats

    def add_papers(self, corpus_id: int, pmids: List[int], reason: str = 'manual') -> int:
        """Manually add papers to corpus. Returns count added."""
        added = 0
        with self._conn() as conn, conn.cursor() as cur:
            # Batch fetch pub_type for methodology classification
            cur.execute(
                "SELECT pmid, pub_type FROM pubmed.papers WHERE pmid = ANY(%s)",
                ([str(p) for p in pmids],)
            )
            pub_type_map = {int(row[0]): row[1] for row in cur.fetchall()}

            for pmid in pmids:
                methodology = classify_methodology(pub_type_map.get(pmid))
                cur.execute("""
                    INSERT INTO reviews.corpus_papers
                        (corpus_id, pmid, inclusion_method, manually_included, methodology)
                    VALUES (%s, %s, %s, TRUE, %s)
                    ON CONFLICT (corpus_id, pmid) DO UPDATE SET
                        manually_included = TRUE,
                        manually_excluded = FALSE,
                        methodology = EXCLUDED.methodology
                """, (corpus_id, pmid, reason, methodology))
                added += cur.rowcount

            # Log refinement
            cur.execute("""
                INSERT INTO reviews.corpus_refinements
                    (corpus_id, refinement_type, description, pmids_added)
                VALUES (%s, 'manual_include', %s, %s)
            """, (corpus_id, f"Added {len(pmids)} papers: {reason}", pmids))

            # Update count
            cur.execute("""
                UPDATE reviews.corpus_definitions
                SET paper_count = (
                    SELECT COUNT(*) FROM reviews.corpus_papers
                    WHERE corpus_id = %s AND NOT manually_excluded
                ), updated_at = NOW()
                WHERE corpus_id = %s
            """, (corpus_id, corpus_id))

            conn.commit()

        return added

    def exclude_papers(self, corpus_id: int, pmids: List[int], reason: str) -> int:
        """Manually exclude papers. Returns count excluded."""
        excluded = 0
        with self._conn() as conn, conn.cursor() as cur:
            for pmid in pmids:
                cur.execute("""
                    UPDATE reviews.corpus_papers
                    SET manually_excluded = TRUE, exclusion_reason = %s
                    WHERE corpus_id = %s AND pmid = %s
                """, (reason, corpus_id, pmid))
                excluded += cur.rowcount

            # Log refinement
            cur.execute("""
                INSERT INTO reviews.corpus_refinements
                    (corpus_id, refinement_type, description, pmids_removed)
                VALUES (%s, 'manual_exclude', %s, %s)
            """, (corpus_id, f"Excluded {len(pmids)} papers: {reason}", pmids))

            # Update count
            cur.execute("""
                UPDATE reviews.corpus_definitions
                SET paper_count = (
                    SELECT COUNT(*) FROM reviews.corpus_papers
                    WHERE corpus_id = %s AND NOT manually_excluded
                ), updated_at = NOW()
                WHERE corpus_id = %s
            """, (corpus_id, corpus_id))

            conn.commit()

        return excluded

    def remove_papers(self, corpus_id: int, pmids: List[int]) -> int:
        """Permanently remove papers from corpus. Returns count removed."""
        removed = 0
        with self._conn() as conn, conn.cursor() as cur:
            for pmid in pmids:
                cur.execute("""
                    DELETE FROM reviews.corpus_papers
                    WHERE corpus_id = %s AND pmid = %s
                """, (corpus_id, str(pmid)))
                removed += cur.rowcount

            # Log refinement
            cur.execute("""
                INSERT INTO reviews.corpus_refinements
                    (corpus_id, refinement_type, description, pmids_removed)
                VALUES (%s, 'remove', %s, %s)
            """, (corpus_id, f"Removed {removed} papers", [str(p) for p in pmids]))

            # Update count from DB (authoritative)
            cur.execute("""
                UPDATE reviews.corpus_definitions
                SET paper_count = (
                    SELECT COUNT(*) FROM reviews.corpus_papers
                    WHERE corpus_id = %s AND NOT COALESCE(manually_excluded, FALSE)
                ), updated_at = NOW()
                WHERE corpus_id = %s
            """, (corpus_id, corpus_id))

            conn.commit()
        return removed

    def get_paper_count(self, corpus_id: int) -> int:
        """Get paper count directly from DB (authoritative, never cached)."""
        with self._conn() as conn, conn.cursor() as cur:
            cur.execute("""
                SELECT COUNT(*) FROM reviews.corpus_papers
                WHERE corpus_id = %s AND NOT COALESCE(manually_excluded, FALSE)
            """, (corpus_id,))
            return cur.fetchone()[0]

    def get_corpus_papers_detailed(self, corpus_id: int) -> List[Dict[str, Any]]:
        """Get current corpus papers with full details from DB."""
        with self._conn() as conn, conn.cursor(row_factory=dict_row) as cur:
            cur.execute("""
                SELECT p.pmid, p.title, p.year, p.journal
                FROM reviews.corpus_papers cp
                JOIN pubmed.papers p ON cp.pmid::text = p.pmid
                WHERE cp.corpus_id = %s
                  AND NOT COALESCE(cp.manually_excluded, FALSE)
                ORDER BY p.year DESC
            """, (corpus_id,))
            return [dict(row) for row in cur.fetchall()]

    def search_keywords(self, keyword_query: str) -> Set[str]:
        """Execute keyword search independently. Returns set of PMID strings."""
        if not keyword_query or not keyword_query.strip():
            return set()
        return self._keyword_search({'keyword_query': keyword_query})

    def search_semantic(self, query: str, threshold: float = 0.5, limit: int = 500) -> Dict[str, float]:
        """Execute semantic search independently. Returns {pmid_str: score}."""
        if not query or not query.strip():
            return {}
        return self._semantic_search(query, threshold, limit)

    def save_search_params(self, corpus_id: int, keyword_query: str = None,
                           semantic_query: str = None, semantic_threshold: float = None):
        """Save search parameters to corpus definition (lightweight update)."""
        with self._conn() as conn, conn.cursor() as cur:
            updates = []
            params = []
            if keyword_query is not None:
                updates.append("keyword_query = %s")
                params.append(keyword_query or None)
            if semantic_query is not None:
                updates.append("semantic_query = %s")
                params.append(semantic_query or None)
            if semantic_threshold is not None:
                updates.append("semantic_threshold = %s")
                params.append(semantic_threshold)
            if updates:
                updates.append("updated_at = NOW()")
                params.append(corpus_id)
                cur.execute(f"""
                    UPDATE reviews.corpus_definitions
                    SET {', '.join(updates)}
                    WHERE corpus_id = %s
                """, params)
                conn.commit()

    def list_corpora(self) -> List[Dict[str, Any]]:
        """List all saved corpora with summary stats."""
        with self._conn() as conn, conn.cursor(row_factory=dict_row) as cur:
            cur.execute("""
                SELECT * FROM reviews.v_corpus_summary
                ORDER BY created_at DESC
            """)
            return [dict(row) for row in cur.fetchall()]

    def get_corpus(self, corpus_id: int) -> Optional[Dict[str, Any]]:
        """Get a single corpus definition with stats."""
        with self._conn() as conn, conn.cursor(row_factory=dict_row) as cur:
            cur.execute("""
                SELECT * FROM reviews.corpus_definitions WHERE corpus_id = %s
            """, (corpus_id,))
            row = cur.fetchone()
            return dict(row) if row else None

    def get_children_count(self, corpus_id: int) -> int:
        """Count all descendants (children, grandchildren, etc.) of a corpus."""
        with self._conn() as conn, conn.cursor() as cur:
            cur.execute("""
                WITH RECURSIVE descendants AS (
                    SELECT corpus_id FROM reviews.corpus_definitions
                    WHERE parent_corpus_id = %s
                    UNION ALL
                    SELECT c.corpus_id FROM reviews.corpus_definitions c
                    JOIN descendants d ON c.parent_corpus_id = d.corpus_id
                )
                SELECT COUNT(*) FROM descendants
            """, (corpus_id,))
            return cur.fetchone()[0]

    def delete_corpus(self, corpus_id: int) -> bool:
        """Delete corpus, all descendants, and their associated data.
        Extractions FK doesn't cascade, so we delete those explicitly.
        corpus_papers/corpus_stats/corpus_refinements cascade automatically.
        """
        with self._conn() as conn, conn.cursor() as cur:
            # Delete extractions for this corpus and all descendants
            cur.execute("""
                WITH RECURSIVE descendants AS (
                    SELECT corpus_id FROM reviews.corpus_definitions WHERE corpus_id = %s
                    UNION ALL
                    SELECT c.corpus_id FROM reviews.corpus_definitions c
                    JOIN descendants d ON c.parent_corpus_id = d.corpus_id
                )
                DELETE FROM reviews.extractions
                WHERE corpus_id IN (SELECT corpus_id FROM descendants)
            """, (corpus_id,))
            # Delete corpus (ON DELETE CASCADE handles children + their papers/stats/refinements)
            cur.execute("""
                DELETE FROM reviews.corpus_definitions WHERE corpus_id = %s
                RETURNING corpus_id
            """, (corpus_id,))
            result = cur.fetchone()
            conn.commit()
            return result is not None

    # =========================================================================
    # Corpus Hierarchy / Split Operations
    # =========================================================================

    def list_corpora_tree(self) -> List[Dict[str, Any]]:
        """List all corpora in tree order (parents before children, sorted by name).
        Each row includes depth for indentation. Paper counts from corpus_papers table.
        """
        with self._conn() as conn, conn.cursor(row_factory=dict_row) as cur:
            cur.execute("""
                WITH RECURSIVE corpus_tree AS (
                    SELECT corpus_id, name, parent_corpus_id, research_question,
                           0 AS depth,
                           ARRAY[name] AS sort_path
                    FROM reviews.corpus_definitions
                    WHERE parent_corpus_id IS NULL
                    UNION ALL
                    SELECT c.corpus_id, c.name, c.parent_corpus_id, c.research_question,
                           ct.depth + 1,
                           ct.sort_path || c.name
                    FROM reviews.corpus_definitions c
                    JOIN corpus_tree ct ON c.parent_corpus_id = ct.corpus_id
                ),
                paper_counts AS (
                    SELECT corpus_id, COUNT(*) as paper_count
                    FROM reviews.corpus_papers
                    WHERE NOT COALESCE(manually_excluded, FALSE)
                    GROUP BY corpus_id
                )
                SELECT
                    t.corpus_id,
                    t.name,
                    t.parent_corpus_id,
                    t.research_question,
                    t.depth,
                    COALESCE(pc.paper_count, 0) as paper_count,
                    cd.split_config
                FROM corpus_tree t
                LEFT JOIN paper_counts pc ON t.corpus_id = pc.corpus_id
                LEFT JOIN reviews.corpus_definitions cd ON t.corpus_id = cd.corpus_id
                ORDER BY t.sort_path
            """)
            return [dict(row) for row in cur.fetchall()]

    def get_corpus_pub_types(self, corpus_id: int) -> List[str]:
        """Get distinct publication types across all papers in a corpus."""
        with self._conn() as conn, conn.cursor() as cur:
            cur.execute("""
                SELECT DISTINCT unnest(p.pub_type) as ptype
                FROM reviews.corpus_papers cp
                JOIN pubmed.papers p ON cp.pmid::text = p.pmid
                WHERE cp.corpus_id = %s
                  AND NOT COALESCE(cp.manually_excluded, FALSE)
                  AND p.pub_type IS NOT NULL
                ORDER BY ptype
            """, (corpus_id,))
            return [row[0] for row in cur.fetchall()]

    @staticmethod
    def _build_split_filter_sql(
        corpus_id: int,
        pub_types: List[str] = None,
        year_from: int = None,
        year_to: int = None,
        ft_only: bool = False,
        journal_contains: str = None,
    ) -> Tuple[str, str, List]:
        """Build WHERE clause and JOIN for split filter queries.
        Returns (ft_join, where_clause, params).
        """
        conditions = ["cp.corpus_id = %s", "NOT COALESCE(cp.manually_excluded, FALSE)"]
        params: list = [corpus_id]

        if pub_types:
            conditions.append("p.pub_type && %s")
            params.append(pub_types)
        if year_from is not None:
            conditions.append("p.year >= %s")
            params.append(year_from)
        if year_to is not None:
            conditions.append("p.year <= %s")
            params.append(year_to)
        if journal_contains:
            conditions.append("LOWER(p.journal) LIKE %s")
            params.append(f"%{journal_contains.lower()}%")

        ft_join = ""
        if ft_only:
            ft_join = "JOIN ops.fulltexts ft ON cp.pmid::text = ft.pmid::text"
            conditions.append("ft.path IS NOT NULL")

        where = " AND ".join(conditions)
        return ft_join, where, params

    def count_split_preview(self, corpus_id: int,
                            pub_types: List[str] = None,
                            year_from: int = None,
                            year_to: int = None,
                            ft_only: bool = False,
                            journal_contains: str = None) -> int:
        """Count papers in corpus matching the given split filters."""
        ft_join, where, params = self._build_split_filter_sql(
            corpus_id, pub_types, year_from, year_to, ft_only, journal_contains
        )
        sql = f"""
            SELECT COUNT(DISTINCT cp.pmid)
            FROM reviews.corpus_papers cp
            JOIN pubmed.papers p ON cp.pmid::text = p.pmid
            {ft_join}
            WHERE {where}
        """
        with self._conn() as conn, conn.cursor() as cur:
            cur.execute(sql, params)
            return cur.fetchone()[0]

    def create_child_corpus(self, parent_corpus_id: int,
                            name: str, research_question: str,
                            pub_types: List[str] = None,
                            year_from: int = None,
                            year_to: int = None,
                            ft_only: bool = False,
                            journal_contains: str = None) -> tuple:
        """Create a child corpus with filtered papers from parent.
        Returns (child_corpus_id, paper_count).
        Saves split filters in split_config for later re-sync.
        """
        parent = self.get_corpus(parent_corpus_id)
        if not parent:
            raise ValueError(f"Parent corpus {parent_corpus_id} not found")

        child_def = CorpusDefinition(
            name=name,
            research_question=research_question,
            semantic_query=parent.get('semantic_query'),
            keyword_query=parent.get('keyword_query'),
            semantic_threshold=parent.get('semantic_threshold', 0.5) or 0.5,
            combine_mode=parent.get('combine_mode', 'intersection') or 'intersection',
            parent_corpus_id=parent_corpus_id,
        )
        child_id = self.create_corpus(child_def)

        ft_join, where, params = self._build_split_filter_sql(
            parent_corpus_id, pub_types, year_from, year_to, ft_only, journal_contains
        )

        with self._conn() as conn, conn.cursor() as cur:
            cur.execute(f"""
                INSERT INTO reviews.corpus_papers (corpus_id, pmid, inclusion_method, methodology)
                SELECT %s, cp.pmid, 'split',
                    CASE WHEN EXISTS (
                        SELECT 1 FROM unnest(p.pub_type) t
                        WHERE t IN ('Review','Systematic Review','Meta-Analysis',
                                    'Practice Guideline','Guideline')
                    ) THEN 'review' ELSE 'primary' END
                FROM reviews.corpus_papers cp
                JOIN pubmed.papers p ON cp.pmid::text = p.pmid
                {ft_join}
                WHERE {where}
            """, [child_id] + params)
            paper_count = cur.rowcount

            # Save split config for re-sync
            split_config = {
                "source_corpus_id": parent_corpus_id,
                "filters": {
                    "pub_type": pub_types,
                    "year_from": year_from,
                    "year_to": year_to,
                    "fulltext_only": ft_only,
                    "journal_contains": journal_contains,
                },
                "created_at": datetime.now(timezone.utc).isoformat(),
                "paper_count_at_split": paper_count,
            }

            cur.execute("""
                UPDATE reviews.corpus_definitions
                SET paper_count = %s, last_refreshed = NOW(), updated_at = NOW(),
                    split_config = %s
                WHERE corpus_id = %s
            """, (paper_count, Json(split_config), child_id))
            conn.commit()

        return child_id, paper_count

    def resync_child_corpus(self, child_corpus_id: int,
                             dry_run: bool = True) -> Dict[str, Any]:
        """Re-sync a child corpus against its parent using stored split filters.

        Args:
            child_corpus_id: The child corpus to re-sync.
            dry_run: If True, only compute diffs without executing changes.

        Returns dict with keys:
            to_add: list of PMIDs to add
            to_remove: list of PMIDs to remove
            extractions_to_delete: count of extractions that will be deleted
            already_in_sync: True if no changes needed
            no_split_config: True if split_config is NULL (legacy child)
        """
        child = self.get_corpus(child_corpus_id)
        if not child:
            raise ValueError(f"Child corpus {child_corpus_id} not found")

        split_config = child.get('split_config')
        if not split_config:
            return {
                'to_add': [], 'to_remove': [],
                'extractions_to_delete': 0,
                'already_in_sync': False,
                'no_split_config': True,
            }

        parent_id = child.get('parent_corpus_id')
        if not parent_id:
            raise ValueError(f"Corpus {child_corpus_id} has split_config but no parent_corpus_id")

        filters = split_config.get('filters', {})

        # Get PMIDs that currently match the filter against the parent
        ft_join, where, params = self._build_split_filter_sql(
            parent_id,
            pub_types=filters.get('pub_type'),
            year_from=filters.get('year_from'),
            year_to=filters.get('year_to'),
            ft_only=filters.get('fulltext_only', False),
            journal_contains=filters.get('journal_contains'),
        )

        with self._conn() as conn, conn.cursor() as cur:
            cur.execute(f"""
                SELECT DISTINCT cp.pmid
                FROM reviews.corpus_papers cp
                JOIN pubmed.papers p ON cp.pmid::text = p.pmid
                {ft_join}
                WHERE {where}
            """, params)
            filtered_parent_pmids = {row[0] for row in cur.fetchall()}

            # Get current child PMIDs
            cur.execute("""
                SELECT pmid FROM reviews.corpus_papers
                WHERE corpus_id = %s AND NOT COALESCE(manually_excluded, FALSE)
            """, (child_corpus_id,))
            current_child_pmids = {row[0] for row in cur.fetchall()}

        to_add = sorted(filtered_parent_pmids - current_child_pmids)
        to_remove = sorted(current_child_pmids - filtered_parent_pmids)

        # Count extractions that would be deleted
        extractions_to_delete = 0
        if to_remove:
            with self._conn() as conn, conn.cursor() as cur:
                cur.execute("""
                    SELECT COUNT(*) FROM reviews.extractions
                    WHERE corpus_id = %s AND pmid = ANY(%s)
                """, (child_corpus_id, to_remove))
                extractions_to_delete = cur.fetchone()[0]

        already_in_sync = len(to_add) == 0 and len(to_remove) == 0

        if dry_run:
            return {
                'to_add': to_add,
                'to_remove': to_remove,
                'extractions_to_delete': extractions_to_delete,
                'already_in_sync': already_in_sync,
                'no_split_config': False,
            }

        # Execute the re-sync
        with self._conn() as conn, conn.cursor() as cur:
            if to_remove:
                cur.execute("""
                    DELETE FROM reviews.extractions
                    WHERE corpus_id = %s AND pmid = ANY(%s)
                """, (child_corpus_id, to_remove))
                cur.execute("""
                    DELETE FROM reviews.corpus_papers
                    WHERE corpus_id = %s AND pmid = ANY(%s)
                """, (child_corpus_id, to_remove))

            if to_add:
                for pmid in to_add:
                    cur.execute("""
                        INSERT INTO reviews.corpus_papers (corpus_id, pmid, inclusion_method, methodology)
                        SELECT %s, %s, 'resync',
                            CASE WHEN EXISTS (
                                SELECT 1 FROM pubmed.papers p, unnest(p.pub_type) t
                                WHERE p.pmid = %s::text
                                AND t IN ('Review','Systematic Review','Meta-Analysis',
                                          'Practice Guideline','Guideline')
                            ) THEN 'review' ELSE 'primary' END
                        ON CONFLICT (corpus_id, pmid) DO NOTHING
                    """, (child_corpus_id, pmid, pmid))

            # Update paper count
            cur.execute("""
                UPDATE reviews.corpus_definitions
                SET paper_count = (
                    SELECT COUNT(*) FROM reviews.corpus_papers
                    WHERE corpus_id = %s AND NOT COALESCE(manually_excluded, FALSE)
                ), updated_at = NOW()
                WHERE corpus_id = %s
            """, (child_corpus_id, child_corpus_id))
            conn.commit()

        return {
            'to_add': to_add,
            'to_remove': to_remove,
            'extractions_to_delete': extractions_to_delete,
            'already_in_sync': already_in_sync,
            'no_split_config': False,
        }

    def preview_corpus(self, definition: CorpusDefinition) -> Dict[str, Any]:
        """
        Preview what a corpus definition would produce WITHOUT saving.
        Used in UI for iterative refinement.

        Returns detailed pipeline information for transparency.
        """
        # Convert to dict for internal methods
        def_dict = definition.to_db_params()

        # Run searches
        keyword_pmids = self._keyword_search(def_dict)
        semantic_results = {}

        if definition.semantic_query:
            semantic_results = self._semantic_search(
                definition.semantic_query,
                definition.semantic_threshold,
                definition.semantic_limit
            )

        logger.debug(f"preview_corpus: keyword_pmids={len(keyword_pmids)}, semantic_results={len(semantic_results)}")

        # Apply filters to get filtered_pmids
        all_pmids = keyword_pmids | set(semantic_results.keys())
        filtered_pmids = self._apply_filters(all_pmids, def_dict)

        # Track keyword-only and semantic-only BEFORE year filter
        keyword_only_raw = keyword_pmids - set(semantic_results.keys())
        semantic_only_raw = set(semantic_results.keys()) - keyword_pmids
        in_both_raw = keyword_pmids & set(semantic_results.keys())

        # Track what passes year filter
        keyword_filtered = keyword_pmids & filtered_pmids
        semantic_filtered = set(semantic_results.keys()) & filtered_pmids

        # Combine per mode
        if definition.combine_mode == 'intersection':
            if keyword_pmids and semantic_results:
                final_pmids = keyword_pmids & set(semantic_results.keys()) & filtered_pmids
            else:
                final_pmids = (keyword_pmids or set(semantic_results.keys())) & filtered_pmids
        else:
            final_pmids = filtered_pmids

        # Count by method in final result
        by_method = {
            'keyword': 0,      # keyword only in final
            'semantic': 0,     # semantic only in final
            'both': 0,         # in both in final
            'keyword_total': len(keyword_pmids),      # Total from keyword search
            'semantic_total': len(semantic_results),  # Total from semantic search
        }
        for pmid in final_pmids:
            in_keyword = pmid in keyword_pmids
            in_semantic = pmid in semantic_results
            if in_keyword and in_semantic:
                by_method['both'] += 1
            elif in_semantic:
                by_method['semantic'] += 1
            else:
                by_method['keyword'] += 1

        # Get sample papers for preview (increased limit for pagination)
        sample_pmids = list(final_pmids)[:500]
        sample_papers = self._get_paper_details(sample_pmids) if sample_pmids else []

        # Pipeline transparency: return all intermediate counts
        pipeline = {
            'keyword_raw': len(keyword_pmids),
            'semantic_raw': len(semantic_results),
            'union_raw': len(all_pmids),
            'keyword_only_raw': len(keyword_only_raw),
            'semantic_only_raw': len(semantic_only_raw),
            'in_both_raw': len(in_both_raw),
            'after_year_filter': len(filtered_pmids),
            'keyword_after_filter': len(keyword_filtered),
            'semantic_after_filter': len(semantic_filtered),
            'combine_mode': definition.combine_mode,
            'final_count': len(final_pmids),
        }

        # Also provide the raw sets for clustering exploration
        # These allow the UI to show semantic-only papers even in intersection mode
        all_results = {
            'keyword_pmids': list(keyword_pmids),
            'semantic_pmids': list(semantic_results.keys()),
            'semantic_scores': semantic_results,  # pmid -> score
            'keyword_only': list(keyword_only_raw & filtered_pmids),
            'semantic_only': list(semantic_only_raw & filtered_pmids),
            'in_both': list(in_both_raw & filtered_pmids),
        }

        return {
            'paper_count': len(final_pmids),
            'by_method': by_method,
            'sample_papers': sample_papers,
            'pmids': list(final_pmids),
            'pipeline': pipeline,
            'all_results': all_results,
        }

    # =========================================================================
    # Internal Search Methods
    # =========================================================================

    def _get_definition(self, corpus_id: int) -> Optional[Dict[str, Any]]:
        """Get corpus definition as dict."""
        with self._conn() as conn, conn.cursor(row_factory=dict_row) as cur:
            cur.execute("""
                SELECT * FROM reviews.corpus_definitions WHERE corpus_id = %s
            """, (corpus_id,))
            row = cur.fetchone()
            return dict(row) if row else None

    def _keyword_search(self, definition: Dict[str, Any]) -> Set[str]:
        """Search pubmed.papers by keywords. Returns set of pmid strings.

        Supports two modes:
        1. Boolean query mode: If 'keyword_query' is provided, use advanced search
        2. Legacy mode: Use separate keyword_title, keyword_abstract, keyword_any fields
        """
        # Get weights from definition or use defaults
        weights = definition.get('search_weights', {
            'title': 4.0,
            'abstract': 2.0,
            'mesh': 3.0,
            'any': 1.0
        })

        # Check if we should use full-text search (default False for reliability)
        # Set use_fts=True in corpus definition to enable FTS with ranking
        use_fts = definition.get('use_fts', False)

        # NEW: Boolean query mode with AST-based parser (supports parenthetical grouping)
        if definition.get('keyword_query'):
            query_str = definition['keyword_query']
            logger.debug(f"Advanced search query: {query_str}")

            try:
                # Use new AST-based parser with full parenthetical support
                sql, params = build_search_sql(query_str)

                if not sql or sql.strip() == '':
                    logger.debug("No SQL generated from query")
                    return set()

                logger.debug(f"Generated SQL: {sql[:200]}...")
                logger.debug(f"Params: {params}")

                with self._conn() as conn, conn.cursor() as cur:
                    cur.execute(sql, params)
                    results = {row[0] for row in cur.fetchall()}
                    logger.debug(f"Found {len(results)} results")
                    return results

            except Exception as e:
                import traceback
                logger.debug(f"Advanced search failed: {e}")
                logger.debug(f"Traceback: {traceback.format_exc()}")
                # Fall through to LIKE-based fallback
                return self._keyword_search_fallback_query(query_str)

        # LEGACY: Separate keyword fields using build_multi_field_query
        title_terms = definition.get('keyword_title', [])
        abstract_terms = definition.get('keyword_abstract', [])
        any_terms = definition.get('keyword_any', [])
        exclude_terms = definition.get('keyword_exclude', [])

        # Ensure terms are lists
        if isinstance(title_terms, str):
            title_terms = [title_terms] if title_terms else []
        if isinstance(abstract_terms, str):
            abstract_terms = [abstract_terms] if abstract_terms else []
        if isinstance(any_terms, str):
            any_terms = [any_terms] if any_terms else []
        if isinstance(exclude_terms, str):
            exclude_terms = [exclude_terms] if exclude_terms else []

        if not any([title_terms, abstract_terms, any_terms]):
            return set()

        try:
            sql, params = build_multi_field_query(
                title_terms=title_terms if title_terms else None,
                abstract_terms=abstract_terms if abstract_terms else None,
                any_terms=any_terms if any_terms else None,
                exclude_terms=exclude_terms if exclude_terms else None,
                term_operator="AND",
                field_operator="AND",
                weights=weights
            )

            if not sql:
                return set()

            logger.debug(f"Legacy search SQL: {sql[:200]}...")

            with self._conn() as conn, conn.cursor() as cur:
                cur.execute(sql, params)
                results = {row[0] for row in cur.fetchall()}
                logger.debug(f"Found {len(results)} results")
                return results

        except Exception as e:
            logger.debug(f"Multi-field search failed, using simple LIKE: {e}")
            # Ultimate fallback to simple LIKE search
            return self._keyword_search_fallback(definition)

    def _keyword_search_fallback(self, definition: Dict[str, Any]) -> Set[str]:
        """Fallback LIKE-based keyword search when FTS fails."""
        conditions = []
        params = []

        # Title keywords (all must match)
        if definition.get('keyword_title'):
            for kw in definition['keyword_title']:
                conditions.append("LOWER(title) LIKE %s")
                params.append(f"%{kw.lower()}%")

        # Abstract keywords (all must match)
        if definition.get('keyword_abstract'):
            for kw in definition['keyword_abstract']:
                conditions.append("LOWER(abstract) LIKE %s")
                params.append(f"%{kw.lower()}%")

        # Any keywords (at least one must match in title OR abstract)
        if definition.get('keyword_any'):
            any_conds = []
            for kw in definition['keyword_any']:
                any_conds.append("(LOWER(title) LIKE %s OR LOWER(abstract) LIKE %s)")
                params.extend([f"%{kw.lower()}%", f"%{kw.lower()}%"])
            if any_conds:
                conditions.append(f"({' OR '.join(any_conds)})")

        # Exclude keywords
        if definition.get('keyword_exclude'):
            for kw in definition['keyword_exclude']:
                conditions.append("LOWER(title) NOT LIKE %s")
                conditions.append("LOWER(abstract) NOT LIKE %s")
                params.extend([f"%{kw.lower()}%", f"%{kw.lower()}%"])

        if not conditions:
            return set()

        query = f"""
            SELECT pmid FROM pubmed.papers p
            WHERE {' AND '.join(conditions)}
        """

        with self._conn() as conn, conn.cursor() as cur:
            cur.execute(query, params)
            return {row[0] for row in cur.fetchall()}

    def _keyword_search_fallback_query(self, query_str: str) -> Set[str]:
        """Simple LIKE-based search fallback for query strings."""
        # Extract words from query, ignoring operators
        import re
        # Remove field prefixes and operators
        clean_query = re.sub(r'\b(title|abstract|mesh|fulltext|any):', '', query_str, flags=re.IGNORECASE)
        clean_query = re.sub(r'\b(AND|OR|NOT)\b', ' ', clean_query, flags=re.IGNORECASE)
        clean_query = re.sub(r'[()"]', ' ', clean_query)

        # Extract individual terms
        terms = [t.strip() for t in clean_query.split() if t.strip() and len(t.strip()) > 1]

        if not terms:
            return set()

        logger.debug(f"Fallback search terms: {terms}")

        # Build simple LIKE query - all terms must match in title OR abstract
        conditions = []
        params = []

        for term in terms:
            conditions.append("(LOWER(title) LIKE %s OR LOWER(abstract) LIKE %s)")
            params.extend([f"%{term.lower()}%", f"%{term.lower()}%"])

        query = f"""
            SELECT pmid FROM pubmed.papers p
            WHERE {' AND '.join(conditions)}
        """

        logger.debug(f"Fallback SQL: {query[:200]}...")

        with self._conn() as conn, conn.cursor() as cur:
            cur.execute(query, params)
            results = {row[0] for row in cur.fetchall()}
            logger.debug(f"Fallback found {len(results)} results")
            return results

    def _semantic_search(self, query: str, threshold: float, limit: int) -> Dict[str, float]:
        """Search Weaviate, return {pmid_str: score}."""
        import os
        try:
            # Use the retriever for semantic search
            from rag.retriever import WeavRetriever
            weav_url = os.getenv("WEAVIATE_URL", "http://127.0.0.1:8080")
            logger.debug(f"Semantic search: query='{query[:50]}...', threshold={threshold}, limit={limit}")
            logger.debug(f"Connecting to Weaviate at {weav_url}")

            retriever_ft = WeavRetriever(
                weav_url=weav_url,
                class_chunk="ClSciAI_Fulltext"
            )
            retriever_md = WeavRetriever(
                weav_url=weav_url,
                class_chunk="ClSciAI_Metadata"
            )

            results_ft = retriever_ft.search_chunks(query=query, k=limit)
            results_md = retriever_md.search_chunks(query=query, k=limit)
            results = results_ft + results_md
            logger.debug(f"Got {len(results_ft)} fulltext + {len(results_md)} metadata results from Weaviate")

            if results:
                # Show first few results for debugging
                logger.debug(f"First result keys: {list(results[0].keys())}")
                for i, r in enumerate(results[:5]):
                    logger.debug(f"Result {i}: pmid={r.get('pmid')}, similarity={r.get('similarity')}, distance={r.get('distance')}, score={r.get('score')}")

            # Collect scores per collection separately
            ft_scores = {}
            for r in results_ft:
                pmid = r.get('pmid') or r.get('paper_id')
                similarity = r.get('similarity', 0)
                if pmid and similarity >= threshold:
                    key = str(pmid)
                    ft_scores[key] = max(ft_scores.get(key, 0), similarity)

            md_scores = {}
            for r in results_md:
                pmid = r.get('pmid') or r.get('paper_id')
                similarity = r.get('similarity', 0)
                if pmid and similarity >= threshold:
                    key = str(pmid)
                    md_scores[key] = max(md_scores.get(key, 0), similarity)

            # Merge with cross-collection bonus: papers found in both
            # collections get a +0.10 relevance boost (capped at 1.0)
            all_pmids = set(ft_scores.keys()) | set(md_scores.keys())
            pmid_scores = {}
            for key in all_pmids:
                best = max(ft_scores.get(key, 0), md_scores.get(key, 0))
                if key in ft_scores and key in md_scores:
                    best = min(1.0, best + 0.10)
                pmid_scores[key] = best

            in_both = len(set(ft_scores.keys()) & set(md_scores.keys()))
            logger.debug(f"After threshold filter ({threshold}): "
                  f"{len(pmid_scores)} papers ({in_both} in both collections, +0.10 bonus)")
            return pmid_scores

        except Exception as e:
            import traceback
            logger.error(f"Semantic search error: {e}")
            traceback.print_exc()
            return {}

    def _apply_filters(self, pmids: Set[str], definition: Dict[str, Any]) -> Set[str]:
        """Apply year, MeSH, author, journal filters. Works with pmid strings."""
        if not pmids:
            return set()

        conditions = ["pmid = ANY(%s::text[])"]
        params = [list(pmids)]

        # Year filter
        if definition.get('year_from'):
            conditions.append("year >= %s")
            params.append(int(definition['year_from']))
        if definition.get('year_to'):
            conditions.append("year <= %s")
            params.append(int(definition['year_to']))

        # Journal filter
        if definition.get('journal_names'):
            conditions.append("journal = ANY(%s)")
            params.append(definition['journal_names'])

        query = f"""
            SELECT pmid FROM pubmed.papers
            WHERE {' AND '.join(conditions)}
        """

        with self._conn() as conn, conn.cursor() as cur:
            cur.execute(query, params)
            filtered = {row[0] for row in cur.fetchall()}

        # MeSH filters (require joining mesh table)
        if definition.get('mesh_include') or definition.get('mesh_exclude'):
            filtered = self._apply_mesh_filters(
                filtered,
                definition.get('mesh_include', []),
                definition.get('mesh_exclude', [])
            )

        # Author filter
        if definition.get('author_names'):
            filtered = self._apply_author_filter(filtered, definition['author_names'])

        return filtered

    def _apply_mesh_filters(self, pmids: Set[str], include: List[str], exclude: List[str]) -> Set[str]:
        """Apply MeSH term filters."""
        if not pmids:
            return set()

        result = pmids.copy()

        # Include filter: paper must have at least one of these MeSH terms
        if include:
            with self._conn() as conn, conn.cursor() as cur:
                cur.execute("""
                    SELECT DISTINCT pmid FROM pubmed.mesh
                    WHERE pmid = ANY(%s::text[]) AND descriptor = ANY(%s)
                """, (list(pmids), include))
                result = {row[0] for row in cur.fetchall()}

        # Exclude filter: paper must NOT have any of these MeSH terms
        if exclude and result:
            with self._conn() as conn, conn.cursor() as cur:
                cur.execute("""
                    SELECT DISTINCT pmid FROM pubmed.mesh
                    WHERE pmid = ANY(%s::text[]) AND descriptor = ANY(%s)
                """, (list(result), exclude))
                to_exclude = {row[0] for row in cur.fetchall()}
                result = result - to_exclude

        return result

    def _apply_author_filter(self, pmids: Set[str], author_names: List[str]) -> Set[str]:
        """Apply author name filter."""
        if not pmids or not author_names:
            return pmids

        with self._conn() as conn, conn.cursor() as cur:
            # Search in authorships table
            cur.execute("""
                SELECT DISTINCT a.pmid
                FROM pubmed.authorships a
                JOIN pubmed.authors au ON a.author_id = au.author_id
                WHERE a.pmid = ANY(%s::text[])
                  AND (au.lastname = ANY(%s) OR au.fullname = ANY(%s))
            """, (list(pmids), author_names, author_names))
            return {row[0] for row in cur.fetchall()}

    def _compute_stats(self, corpus_id: int, pmids: List[str]) -> Dict[str, Any]:
        """Compute and cache statistics for corpus."""
        if not pmids:
            return {}

        stats = {}

        with self._conn() as conn, conn.cursor() as cur:
            # Year distribution
            cur.execute("""
                SELECT year::text, COUNT(*) as cnt
                FROM pubmed.papers
                WHERE pmid = ANY(%s::text[]) AND year IS NOT NULL
                GROUP BY year
                ORDER BY year
            """, (pmids,))
            stats['year'] = [{'key': r[0], 'count': r[1]} for r in cur.fetchall()]

            # Journal distribution (top 20)
            cur.execute("""
                SELECT journal, COUNT(*) as cnt
                FROM pubmed.papers
                WHERE pmid = ANY(%s::text[]) AND journal IS NOT NULL
                GROUP BY journal
                ORDER BY cnt DESC
                LIMIT 20
            """, (pmids,))
            stats['journal'] = [{'key': r[0], 'count': r[1]} for r in cur.fetchall()]

            # MeSH distribution (top 30, excluding generic terms)
            generic_mesh = ['Humans', 'Animals', 'Male', 'Female', 'Adult', 'Aged',
                           'Middle Aged', 'Rats', 'Mice', 'Young Adult', 'Adolescent']
            cur.execute("""
                SELECT descriptor, COUNT(*) as cnt
                FROM pubmed.mesh
                WHERE pmid = ANY(%s::text[]) AND descriptor != ALL(%s)
                GROUP BY descriptor
                ORDER BY cnt DESC
                LIMIT 30
            """, (pmids, generic_mesh))
            stats['mesh'] = [{'key': r[0], 'count': r[1]} for r in cur.fetchall()]

            # Cache stats
            for stat_type, entries in stats.items():
                for entry in entries:
                    cur.execute("""
                        INSERT INTO reviews.corpus_stats (corpus_id, stat_type, stat_key, stat_count)
                        VALUES (%s, %s, %s, %s)
                        ON CONFLICT (corpus_id, stat_type, stat_key) DO UPDATE SET
                            stat_count = EXCLUDED.stat_count,
                            computed_at = NOW()
                    """, (corpus_id, stat_type, entry['key'], entry['count']))

            conn.commit()

        return stats

    def _get_paper_details(self, pmids: List[str]) -> List[Dict[str, Any]]:
        """Get paper details for preview."""
        if not pmids:
            return []

        with self._conn() as conn, conn.cursor(row_factory=dict_row) as cur:
            cur.execute("""
                SELECT pmid, title, year, journal
                FROM pubmed.papers
                WHERE pmid = ANY(%s::text[])
                ORDER BY year DESC
            """, (pmids,))
            return [dict(row) for row in cur.fetchall()]
