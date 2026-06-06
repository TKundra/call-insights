"""Raw psycopg connection management + one-time schema initialization.

We talk to Postgres directly (no ORM). pgvector's psycopg adapter lets us pass
Python lists as `vector` values and read them back as lists/arrays.
"""
import contextlib
import psycopg

from pgvector.psycopg import register_vector
from psycopg_pool import ConnectionPool
from call_insights.core.config import DATABASE_URL, EMBED_DIM

# DDL run by init_db(). IF NOT EXISTS everywhere -> idempotent.
_DDL = [
    "CREATE EXTENSION IF NOT EXISTS vector",
    f"""
    CREATE TABLE IF NOT EXISTS calls (
        id                        SERIAL PRIMARY KEY,
        prospect_id               VARCHAR(64)  NOT NULL,
        salesperson_id            VARCHAR(64)  NOT NULL,
        outcome                   VARCHAR(16)  NOT NULL DEFAULT 'pending',
        created_at                TIMESTAMPTZ  NOT NULL DEFAULT now(),
        audio_path                VARCHAR(512),
        transcript                TEXT         NOT NULL,
        speaker_role_mapping      TEXT         NOT NULL,
        explanation_effectiveness TEXT         NOT NULL,
        sentiment_trend           TEXT         NOT NULL,
        alignment_score           INTEGER      NOT NULL,
        frequent_topics           TEXT[]       NOT NULL,
        primary_goals             TEXT[]       NOT NULL,
        missed_opportunities      TEXT[]       NOT NULL,
        coaching_recommendations  TEXT[]       NOT NULL,
        next_followup_actions     TEXT[]       NOT NULL,
        theme_text                TEXT         NOT NULL,
        theme_embedding           vector({EMBED_DIM}) NOT NULL,
        outcome_note              TEXT
    )
    """,
    "CREATE INDEX IF NOT EXISTS ix_calls_prospect    ON calls (prospect_id)",
    "CREATE INDEX IF NOT EXISTS ix_calls_salesperson ON calls (salesperson_id)",
    f"""
    CREATE TABLE IF NOT EXISTS objections (
        id               SERIAL PRIMARY KEY,
        call_id          INTEGER      NOT NULL REFERENCES calls(id) ON DELETE CASCADE,
        objection_topic  VARCHAR(128) NOT NULL,
        raw_statement    TEXT         NOT NULL,
        was_handled_well BOOLEAN      NOT NULL,
        handling_critique TEXT        NOT NULL,
        embedding        vector({EMBED_DIM}) NOT NULL,
        outcome          VARCHAR(16)  NOT NULL,
        cluster_id       INTEGER,
        cluster_score    DOUBLE PRECISION
    )
    """,
    "CREATE INDEX IF NOT EXISTS ix_obj_call    ON objections (call_id)",
    "CREATE INDEX IF NOT EXISTS ix_obj_topic   ON objections (objection_topic)",
    "CREATE INDEX IF NOT EXISTS ix_obj_outcome ON objections (outcome)",
    "CREATE INDEX IF NOT EXISTS ix_obj_cluster ON objections (cluster_id)",
    """
    CREATE TABLE IF NOT EXISTS users (
        id             SERIAL PRIMARY KEY,
        username       VARCHAR(64)  UNIQUE NOT NULL,
        password_hash  TEXT         NOT NULL,
        name           VARCHAR(128) NOT NULL,
        role           VARCHAR(16)  NOT NULL,   -- salesperson | manager
        salesperson_id VARCHAR(64),             -- links a rep login to their calls
        created_at     TIMESTAMPTZ  NOT NULL DEFAULT now()
    )
    """,
]

def init_db() -> None:
    """Enable pgvector and create tables. Safe to call repeatedly (idempotent).

    Uses a plain connection (no vector adapter) because the extension may not
    exist yet on the very first run.
    """
    conn = psycopg.connect(DATABASE_URL)
    try:
        for statement in _DDL:
            conn.execute(statement)
        conn.commit()
    finally:
        conn.close()

# Lazily-opened pool, shared across the process. Each pooled connection has the
# pgvector adapter registered once via the configure hook (not per checkout).
_pool: ConnectionPool | None = None

def _get_pool() -> ConnectionPool:
    global _pool
    if _pool is None:
        pool = ConnectionPool(
            DATABASE_URL,
            min_size=1,
            max_size=10,
            configure=register_vector,  # runs once per new connection
            open=False,
        )
        pool.open()
        _pool = pool
    return _pool

@contextlib.contextmanager
def get_conn():
    """Connection scope from the shared pool: commits on success, rolls back on
    error, and returns the connection to the pool (never truly closed).
    """
    with _get_pool().connection() as conn:
        yield conn
