"""Persist LLM evaluations (and their embeddings) and query them back.

Raw psycopg — rows are mapped to the dataclasses in db.models. Embeddings are
written/read via pgvector's psycopg adapter (registered in get_conn()).
"""
from psycopg.rows import dict_row

from call_insights.core.embeddings import embed_many, embed_text
from call_insights.core.logging import get_logger
from call_insights.db.connection import get_conn
from call_insights.db.models import Call, Objection, User
from call_insights.schemas.insights import CounselorEvaluation

log = get_logger(__name__)

# --------------------------------------------------------------------------
# Users / auth
# --------------------------------------------------------------------------
_USER_COLS = "id, username, password_hash, name, role, salesperson_id, created_at"

def get_user_by_username(username: str) -> User | None:
    with get_conn() as conn, conn.cursor(row_factory=dict_row) as cur:
        cur.execute(f"SELECT {_USER_COLS} FROM users WHERE username = %s", (username,))
        row = cur.fetchone()
    return User(**row) if row else None

def list_users() -> list[User]:
    with get_conn() as conn, conn.cursor(row_factory=dict_row) as cur:
        cur.execute(f"SELECT {_USER_COLS} FROM users ORDER BY username")
        return [User(**row) for row in cur.fetchall()]

def upsert_user(
    username: str,
    password_hash: str,
    name: str,
    role: str,
    salesperson_id: str | None = None,
) -> int:
    """Create a user, or update name/role/password if the username already exists.

    Idempotent so the seeder can be re-run safely. Returns the user id.
    """
    with get_conn() as conn:
        user_id = conn.execute(
            """
            INSERT INTO users (username, password_hash, name, role, salesperson_id)
            VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (username) DO UPDATE SET
                password_hash = EXCLUDED.password_hash,
                name          = EXCLUDED.name,
                role          = EXCLUDED.role,
                salesperson_id = EXCLUDED.salesperson_id
            RETURNING id
            """,
            (username, password_hash, name, role, salesperson_id),
        ).fetchone()[0]
    log.info("Upserted user %r (role=%s)", username, role)
    return user_id

# Columns selected for normal reads (embeddings omitted — only clustering needs them) [SELECT statement].
_CALL_COLS = (
    "id, prospect_id, salesperson_id, outcome, outcome_note, created_at, audio_path, transcript, "
    "speaker_role_mapping, explanation_effectiveness, sentiment_trend, alignment_score, "
    "frequent_topics, primary_goals, missed_opportunities, coaching_recommendations, "
    "next_followup_actions, theme_text"
)
_OBJ_COLS = (
    "id, call_id, objection_topic, raw_statement, was_handled_well, "
    "handling_critique, outcome, cluster_id, cluster_score"
)

def _theme_text(ev: CounselorEvaluation) -> str:
    """A compact natural-language summary of what the call was about (the
    call-level embedding source — lets us cluster calls by theme / find similar)."""
    return (
        "Topics: " + ", ".join(ev.frequent_topics) + ". "
        "Goals: " + ", ".join(ev.primary_goals) + ". "
        "Objections: " + ", ".join(o.objection_topic for o in ev.objections_tracked) + "."
    )

def save_evaluation(
    evaluation: CounselorEvaluation,
    transcript: str,
    prospect_id: str,
    salesperson_id: str,
    outcome: str = "pending",
    audio_path: str | None = None,
) -> int:
    """Store one call's evaluation + embeddings. Returns the new call id."""
    theme = _theme_text(evaluation)
    theme_vec = embed_text(theme)

    statements = [o.raw_statement for o in evaluation.objections_tracked]
    obj_vecs = embed_many(statements) if statements else []
    log.info("Saving call (prospect=%s, outcome=%s, %d objections)", prospect_id, outcome, len(statements))

    with get_conn() as conn:
        call_id = conn.execute(
            """
            INSERT INTO calls (
                prospect_id,
                salesperson_id,
                outcome,
                audio_path,
                transcript,
                speaker_role_mapping,
                explanation_effectiveness,
                sentiment_trend,
                alignment_score,
                frequent_topics,
                primary_goals,
                missed_opportunities,
                coaching_recommendations,
                next_followup_actions,
                theme_text,
                theme_embedding
            ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
            RETURNING id
            """,
            (
                prospect_id,
                salesperson_id,
                outcome,
                audio_path,
                transcript,
                evaluation.speaker_role_mapping,
                evaluation.explanation_effectiveness,
                evaluation.sentiment_trend,
                evaluation.alignment_score,
                evaluation.frequent_topics,
                evaluation.primary_goals,
                evaluation.missed_opportunities,
                evaluation.coaching_recommendations,
                evaluation.next_followup_actions,
                theme,
                theme_vec,
            ),
        ).fetchone()[0]

        for obj, vec in zip(evaluation.objections_tracked, obj_vecs):
            conn.execute(
                """
                INSERT INTO objections (
                    call_id,
                    objection_topic,
                    raw_statement,
                    was_handled_well,
                    handling_critique,
                    embedding,
                    outcome
                ) VALUES (%s,%s,%s,%s,%s,%s,%s)
                """,
                (
                    call_id,
                    obj.objection_topic,
                    obj.raw_statement,
                    obj.was_handled_well,
                    obj.handling_critique,
                    vec,
                    outcome,
                ),
            )
        log.info("Stored call id=%s", call_id)
        return call_id

def _attach_objections(cur, calls: list[Call]) -> None:
    """Fetch objections for the given calls in one query and attach them."""
    if not calls:
        return
    ids = [c.id for c in calls]
    cur.execute(f"SELECT {_OBJ_COLS} FROM objections WHERE call_id = ANY(%s)", (ids,))
    by_call: dict[int, list[Objection]] = {}
    for row in cur.fetchall():
        by_call.setdefault(row["call_id"], []).append(Objection(**row))
    for c in calls:
        c.objections = by_call.get(c.id, [])

def update_outcome(prospect_id: str, outcome: str, note: str | None = None) -> int:
    """Mark a prospect's deal won/lost/pending (+ optional note).

    Updates every call for the prospect AND the denormalized objections.outcome,
    in one transaction, so analytics stay consistent. Returns calls updated.
    """
    with get_conn() as conn:
        updated = conn.execute(
            "UPDATE calls SET outcome = %s, outcome_note = %s WHERE prospect_id = %s",
            (outcome, note, prospect_id),
        ).rowcount
        conn.execute(
            """
            UPDATE objections SET outcome = %s
            WHERE call_id IN (SELECT id FROM calls WHERE prospect_id = %s)
            """,
            (outcome, prospect_id),
        )
    log.info("Updated outcome for prospect=%s -> %s (%d call(s))", prospect_id, outcome, updated)
    return updated

def get_calls_for_prospect(prospect_id: str) -> list[Call]:
    """All prior calls for a prospect, oldest first."""
    with get_conn() as conn, conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            f"SELECT {_CALL_COLS} FROM calls WHERE prospect_id = %s ORDER BY created_at",
            (prospect_id,),
        )
        calls = [Call(**row) for row in cur.fetchall()]
        _attach_objections(cur, calls)
    return calls

def find_similar_calls(
    query_embedding: list[float],
    exclude_prospect: str | None = None,
    limit: int = 8,
) -> list[Call]:
    """Return past calls most similar to a query vector (pgvector cosine distance).

    Optionally excludes one prospect's own calls (so it's genuine peer learning).
    Results are ordered nearest-first and have their objections attached.
    """
    where = ""
    params: list = []
    if exclude_prospect:
        where = "WHERE prospect_id <> %s"
        params.append(exclude_prospect)
    params.extend([query_embedding, limit])  # for ORDER BY and LIMIT
    sql = (
        f"SELECT {_CALL_COLS} FROM calls {where} "
        "ORDER BY theme_embedding <=> %s::vector LIMIT %s"
    )
    with get_conn() as conn, conn.cursor(row_factory=dict_row) as cur:
        cur.execute(sql, params)
        calls = [Call(**row) for row in cur.fetchall()]
        _attach_objections(cur, calls)
    log.info("Similarity search: %d call(s) (exclude=%s)", len(calls), exclude_prospect)
    return calls

def get_call(call_id: int) -> Call | None:
    with get_conn() as conn, conn.cursor(row_factory=dict_row) as cur:
        cur.execute(f"SELECT {_CALL_COLS} FROM calls WHERE id = %s", (call_id,))
        row = cur.fetchone()
        if row is None:
            return None
        call = Call(**row)
        _attach_objections(cur, [call])
    return call

def list_calls(salesperson_id: str | None = None) -> list[Call]:
    """All calls, optionally filtered to one salesperson (newest first)."""
    with get_conn() as conn, conn.cursor(row_factory=dict_row) as cur:
        if salesperson_id:
            cur.execute(
                f"SELECT {_CALL_COLS} FROM calls WHERE salesperson_id = %s ORDER BY created_at DESC",
                (salesperson_id,),
            )
        else:
            cur.execute(f"SELECT {_CALL_COLS} FROM calls ORDER BY created_at DESC")
        calls = [Call(**row) for row in cur.fetchall()]
        _attach_objections(cur, calls)
    return calls
