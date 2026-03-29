"""
reviews/question_manager.py - CRUD for persistent research questions.

Research questions persist across sessions and depth modes (B1/B2/B3).
They carry optional collection scope and link to corpora when B3 is used.
"""

from typing import Dict, List, Optional


def save_question(conn, text: str, cluster_ids: Optional[List[int]] = None) -> int:
    """
    Save a new research question. Returns question_id.

    If a question with identical text already exists, returns its ID
    and updates the cluster_ids and updated_at.

    Strips leading/trailing quote marks from text before saving (bug 6.5).
    """
    # Strip wrapping quotes (bug 6.5)
    text = text.strip().strip('"').strip("'").strip()

    with conn.cursor() as cur:
        # Check for existing question with same text
        cur.execute(
            "SELECT question_id FROM reviews.research_questions WHERE question_text = %s",
            (text,),
        )
        existing = cur.fetchone()
        if existing:
            cur.execute("""
                UPDATE reviews.research_questions
                SET cluster_ids = %s, updated_at = NOW()
                WHERE question_id = %s
            """, (cluster_ids, existing[0]))
            conn.commit()
            return existing[0]

        cur.execute("""
            INSERT INTO reviews.research_questions (question_text, cluster_ids)
            VALUES (%s, %s)
            RETURNING question_id
        """, (text, cluster_ids))
        qid = cur.fetchone()[0]
        conn.commit()
        return qid


def load_questions(conn) -> List[Dict]:
    """Load all saved research questions, most recent first."""
    with conn.cursor() as cur:
        cur.execute("""
            SELECT question_id, question_text, cluster_ids, last_mode,
                   corpus_id, created_at, updated_at
            FROM reviews.research_questions
            ORDER BY updated_at DESC
        """)
        return [
            {
                'question_id': r[0],
                'question_text': r[1],
                'cluster_ids': r[2],
                'last_mode': r[3],
                'corpus_id': r[4],
                'created_at': r[5],
                'updated_at': r[6],
            }
            for r in cur.fetchall()
        ]


def get_question(conn, question_id: int) -> Optional[Dict]:
    """Load a single question by ID."""
    with conn.cursor() as cur:
        cur.execute("""
            SELECT question_id, question_text, cluster_ids, last_mode,
                   corpus_id, created_at, updated_at
            FROM reviews.research_questions
            WHERE question_id = %s
        """, (question_id,))
        r = cur.fetchone()
        if not r:
            return None
        return {
            'question_id': r[0],
            'question_text': r[1],
            'cluster_ids': r[2],
            'last_mode': r[3],
            'corpus_id': r[4],
            'created_at': r[5],
            'updated_at': r[6],
        }


def update_question_mode(conn, question_id: int, mode: str):
    """Update the last_mode for a question (quick/research/systematic)."""
    with conn.cursor() as cur:
        cur.execute("""
            UPDATE reviews.research_questions
            SET last_mode = %s, updated_at = NOW()
            WHERE question_id = %s
        """, (mode, question_id))
        conn.commit()


def update_question_scope(conn, question_id: int, cluster_ids: Optional[List[int]]):
    """Update the collection scope for a question."""
    with conn.cursor() as cur:
        cur.execute("""
            UPDATE reviews.research_questions
            SET cluster_ids = %s, updated_at = NOW()
            WHERE question_id = %s
        """, (cluster_ids, question_id))
        conn.commit()


def link_corpus(conn, question_id: int, corpus_id: int):
    """Link a corpus to a research question (when B3 creates a corpus)."""
    with conn.cursor() as cur:
        cur.execute("""
            UPDATE reviews.research_questions
            SET corpus_id = %s, updated_at = NOW()
            WHERE question_id = %s
        """, (corpus_id, question_id))
        conn.commit()


def delete_question(conn, question_id: int):
    """Delete a research question."""
    with conn.cursor() as cur:
        cur.execute(
            "DELETE FROM reviews.research_questions WHERE question_id = %s",
            (question_id,),
        )
        conn.commit()
