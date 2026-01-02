from _infra.config import load_settings
import os
from pathlib import Path

import psycopg
from psycopg.rows import dict_row
from dotenv import load_dotenv, find_dotenv


settings = load_settings()
def load_env() -> str:
    """Load .env heuristically and return PG_DSN."""

    # 1) Search from current working directory upward
    found = find_dotenv(".env", usecwd=True)
    if found:
        load_dotenv(found, override=False)

    if not os.getenv("PG_DSN_SCIAI") and not os.getenv("PG_DSN"):
        here = Path(__file__).resolve()
        # 2) Walk parent directories and load first .env encountered
        for parent in here.parents:
            candidate = parent / ".env"
            if candidate.exists():
                load_dotenv(candidate, override=False)
            if os.getenv("PG_DSN_SCIAI") or os.getenv("PG_DSN"):
                break

    if not os.getenv("PG_DSN_SCIAI") and not os.getenv("PG_DSN"):
        # 3) infrastructure/.env (common location)
        for parent in Path(__file__).resolve().parents:
            candidate = parent / "infrastructure/.env"
            if candidate.exists():
                load_dotenv(candidate, override=False)
                if os.getenv("PG_DSN_SCIAI") or os.getenv("PG_DSN"):
                    break

    # 4) Explicit override
    env_file = os.getenv("ENV_FILE")
    if not os.getenv("PG_DSN_SCIAI") and not os.getenv("PG_DSN") and env_file and Path(env_file).exists():
        load_dotenv(env_file, override=False)

    # Prefer PG_DSN_SCIAI, fall back to PG_DSN
    dsn = os.getenv("PG_DSN_SCIAI") or os.getenv("PG_DSN")
    if not dsn:
        raise RuntimeError("PG_DSN_SCIAI or PG_DSN not set – ensure .env is discoverable or set ENV_FILE")
    return dsn


PG_DSN = load_env()

def main(limit=10000):
    with psycopg.connect(PG_DSN) as conn, conn.cursor(row_factory=dict_row) as cur:
        cur.execute("""
            SELECT
                paper_id,
                path,
                sha256,
                content_type,
                bytes,
                COALESCE(origin_url, url) as origin_url,
                license
            FROM ops.fulltexts
            WHERE (imported IS NOT TRUE OR imported IS NULL)
              AND path IS NOT NULL
              AND bytes >15000
            ORDER BY paper_id
            LIMIT %s
        """, (limit,))
        rows = cur.fetchall()
        if not rows:
            print("IMPORTED files=0")
            return

        # Insert into docs.files
        insert_rows = []
        for r in rows:
            insert_rows.append(
                (
                    str(r["paper_id"]),   # docs.files.paper_id is stored as text
                    r["path"],
                    r["sha256"],
                    r["content_type"],
                    r["bytes"],
                    "pubmed",
                    r["origin_url"],
                    r["license"],
                )
            )

        with conn.cursor() as w:
            for pid, path, sha256, content_type, nbytes, source, origin_url, license in insert_rows:
                w.execute(
                    """
                    INSERT INTO docs.files (paper_id, path, sha256, content_type, bytes, source, origin_url, license)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (sha256) DO NOTHING
                    """,
                    (
                        pid,
                        path,
                        sha256,
                        content_type,
                        nbytes,
                        source,
                        origin_url,
                        license,
                    ),
                )

            # Mark imported
            paper_ids = [(int(r["paper_id"]),) for r in rows]
            w.executemany(
                """
                UPDATE ops.fulltexts
                   SET imported = TRUE, imported_at = now()
                 WHERE paper_id = %s
                """,
                paper_ids,
            )

        conn.commit()
        print(f"IMPORTED files={len(rows)}")

if __name__ == "__main__":
    main()
