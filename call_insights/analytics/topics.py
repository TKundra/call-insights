"""Hot topics across all calls.

Two complementary views:
  * topic_frequency()   -> counts/handle-rates over the LLM's objection_topic labels (SQL)
  * cluster_objections() -> emergent themes discovered by clustering embeddings (semantic)

The semantic view surfaces themes no fixed label anticipated; the SQL view is
exact and cheap. Together they answer "where are most prospects focused" and
"where should reps focus more" (low handle-rate / loss-correlated topics).
"""
import numpy as np
from psycopg.rows import dict_row
from sklearn.cluster import KMeans

from call_insights.core.config import LLM_MODEL, get_llm_client
from call_insights.core.logging import get_logger
from call_insights.db.connection import get_conn

log = get_logger(__name__)

def topic_frequency() -> list[dict]:
    """Aggregate objections by their LLM-assigned topic.

    Returns rows with: topic, count, handled_well_rate, lost_count, won_count.
    A high count with a low handled_well_rate is a coaching priority.
    """
    sql = """
        SELECT objection_topic AS topic,
               COUNT(*)                                        AS count,
               SUM(CASE WHEN was_handled_well THEN 1 ELSE 0 END) AS handled,
               SUM(CASE WHEN outcome = 'lost'  THEN 1 ELSE 0 END) AS lost,
               SUM(CASE WHEN outcome = 'won'   THEN 1 ELSE 0 END) AS won
        FROM objections
        GROUP BY objection_topic
        ORDER BY count DESC
    """
    with get_conn() as conn, conn.cursor(row_factory=dict_row) as cur:
        cur.execute(sql)
        rows = cur.fetchall()

    return [
        {
            "topic": r["topic"],
            "count": r["count"],
            "handled_well_rate": round((r["handled"] or 0) / r["count"], 2) if r["count"] else 0.0,
            "lost_count": r["lost"] or 0,
            "won_count": r["won"] or 0,
        }
        for r in rows
    ]

def cluster_objections(num_clusters: int = 8) -> list[dict]:
    """Cluster objection embeddings into emergent themes and label them.

    Persists cluster_id back onto each objection, then asks the LLM to name each
    cluster from representative statements. Returns one row per theme.
    """
    with get_conn() as conn, conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            "SELECT id, raw_statement, was_handled_well, outcome, embedding FROM objections"
        )
        rows = cur.fetchall()
        if not rows:
            return []
        if len(rows) < num_clusters:
            num_clusters = max(1, len(rows))

        log.info("Clustering %d objections into %d themes", len(rows), num_clusters)
        matrix = np.array([r["embedding"] for r in rows], dtype=np.float32)
        labels = KMeans(n_clusters=num_clusters, n_init=10, random_state=42).fit_predict(matrix)

        groups: dict[int, list[dict]] = {}
        for row, label in zip(rows, labels):
            cur.execute(
                "UPDATE objections SET cluster_id = %s WHERE id = %s",
                (int(label), row["id"]),
            )
            groups.setdefault(int(label), []).append(row)
        # commit happens on get_conn() exit

    # Label each cluster with the LLM (outside the DB write).
    client = get_llm_client()
    results: list[dict] = []
    for cid, members in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        samples = [m["raw_statement"] for m in members[:8]]
        theme = _label_cluster(client, samples)
        handled = sum(1 for m in members if m["was_handled_well"])
        lost = sum(1 for m in members if m["outcome"] == "lost")
        results.append(
            {
                "cluster_id": cid,
                "theme": theme,
                "size": len(members),
                "handled_well_rate": round(handled / len(members), 2),
                "lost_count": lost,
                "examples": samples[:3],
            }
        )
    return results

def _label_cluster(client, statements: list[str]) -> str:
    """Ask the LLM for a short (2-4 word) theme label for a cluster."""
    joined = "\n".join(f"- {s}" for s in statements)
    response = client.models.generate_content(
        model=LLM_MODEL,
        contents=(
            "These customer statements were grouped together. Give a short 2-4 word "
            f"theme label (no quotes, no explanation):\n{joined}"
        ),
    )
    return (response.text or "Unlabeled").strip().splitlines()[0][:60]
