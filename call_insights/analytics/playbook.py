"""Situational playbook: learn from SIMILAR past calls across all reps.

Given the situation of an upcoming call, find the most similar past calls
(via pgvector), split them by outcome, and have the LLM distill:
  * what WORKED (from won deals)  -> do this
  * what to AVOID (from lost deals) -> don't do this
"""
from google.genai import types

from call_insights.core.config import LLM_MODEL, get_llm_client
from call_insights.core.embeddings import embed_text
from call_insights.core.logging import get_logger
from call_insights.core.redaction import redact_pii
from call_insights.db.models import Call
from call_insights.db.repository import find_similar_calls, get_calls_for_prospect
from call_insights.schemas.playbook import SituationPlaybook

log = get_logger(__name__)

PLAYBOOK_SYSTEM_PROMPT = (
    "You are a sales playbook builder. A rep is about to make a call in a NEW situation. "
    "You are given the most SIMILAR past calls from other reps — some won, some lost. "
    "From the WON calls, extract what to DO (moves that worked). From the LOST calls, extract "
    "what to AVOID (mistakes, fumbled objections, reasons the deal was lost). Ground every tip "
    "in what actually happened in those calls. Be specific, concise, and practical. "
    "If there is little data, say so and set confidence to 'low'."
)

def _render_similar(calls: list[Call]) -> str:
    """Render similar calls into LLM context, surfacing won/lost signal."""
    blocks: list[str] = []
    for c in calls:
        handled = [f"{o.objection_topic} ({o.handling_critique})" for o in c.objections if o.was_handled_well]
        fumbled = [f"{o.objection_topic}: \"{o.raw_statement}\"" for o in c.objections if not o.was_handled_well]
        blocks.append(
            f"--- Similar call · outcome={c.outcome} · alignment {c.alignment_score}/10 ---\n"
            f"Topics: {', '.join(c.frequent_topics)}\n"
            f"Goals: {', '.join(c.primary_goals)}\n"
            f"Objections handled WELL: {'; '.join(handled) or 'none'}\n"
            f"Objections FUMBLED: {'; '.join(fumbled) or 'none'}\n"
            f"Coaching that applied: {'; '.join(c.coaching_recommendations) or 'none'}\n"
            f"Missed opportunities: {'; '.join(c.missed_opportunities) or 'none'}\n"
            f"Why {c.outcome}: {c.outcome_note or 'not recorded'}"
        )
    return "\n\n".join(blocks)

def build_situation_playbook(
    situation_text: str | None = None,
    prospect_id: str | None = None,
    limit: int = 8,
) -> SituationPlaybook:
    """Build a playbook for the upcoming situation from similar past calls.

    Provide a free-text situation, and/or a prospect_id. If only a prospect is
    given, the situation is derived from their latest call. The prospect's own
    calls are excluded from the matches (peer learning, not self-history).
    """
    if not situation_text and prospect_id:
        prior = get_calls_for_prospect(prospect_id)
        if not prior:
            raise ValueError(
                f"Prospect {prospect_id!r} has no calls to derive a situation from — type a description instead."
            )
        situation_text = prior[-1].theme_text

    if not situation_text:
        raise ValueError("Provide a situation description or a prospect with prior calls.")

    # Free-text situations are user-typed and may contain PII; mask before it
    # hits the embedding + LLM APIs. (Prospect-derived text is already redacted.)
    situation_text = redact_pii(situation_text)
    query_vec = embed_text(situation_text)
    similar = find_similar_calls(query_vec, exclude_prospect=prospect_id, limit=limit)
    if not similar:
        raise ValueError("No comparable past calls yet — ingest or seed more calls first.")

    won = [c for c in similar if c.outcome == "won"]
    lost = [c for c in similar if c.outcome == "lost"]
    log.info("Playbook from %d similar calls (%d won, %d lost)", len(similar), len(won), len(lost))

    client = get_llm_client()
    response = client.models.generate_content(
        model=LLM_MODEL,
        contents=(
            f"NEW situation:\n{situation_text}\n\n"
            f"SIMILAR past calls ({len(won)} won, {len(lost)} lost):\n\n{_render_similar(similar)}\n\n"
            "Build the playbook."
        ),
        config=types.GenerateContentConfig(
            system_instruction=PLAYBOOK_SYSTEM_PROMPT,
            response_mime_type="application/json",
            response_schema=SituationPlaybook,
        ),
    )
    playbook = response.parsed
    if playbook is None:
        raise ValueError(f"Could not parse playbook from LLM response: {response.text!r}")

    # numeric context comes from the search, not the model
    playbook.similar_calls = len(similar)
    playbook.won_count = len(won)
    playbook.lost_count = len(lost)
    return playbook
