"""Plain data classes for rows. No ORM — the repository maps DB rows to these.

Structured insights + embeddings live together in Postgres (pgvector), so one
query can filter on columns AND rank by vector similarity.
"""
from dataclasses import dataclass, field
from datetime import datetime

@dataclass
class User:
    """A login account. Role is 'salesperson' or 'manager'; salesperson_id links
    a rep's login to the calls they made (null for managers)."""
    username: str
    password_hash: str
    name: str
    role: str                          # salesperson | manager
    salesperson_id: str | None = None
    id: int | None = None
    created_at: datetime | None = None

@dataclass
class Objection:
    """One objection raised during a call. Embedded for hot-topic clustering."""
    objection_topic: str
    raw_statement: str
    was_handled_well: bool
    handling_critique: str
    outcome: str                       # denormalized from the parent call
    embedding: list[float] | None = None
    id: int | None = None
    call_id: int | None = None
    cluster_id: int | None = None
    cluster_score: float | None = None

@dataclass
class Call:
    """One analyzed sales call: identity + the full LLM evaluation, flattened."""
    prospect_id: str
    salesperson_id: str
    outcome: str                       # won | lost | pending
    transcript: str
    speaker_role_mapping: str
    explanation_effectiveness: str
    sentiment_trend: str
    alignment_score: int
    frequent_topics: list[str]
    primary_goals: list[str]
    missed_opportunities: list[str]
    coaching_recommendations: list[str]
    next_followup_actions: list[str]
    theme_text: str
    outcome_note: str | None = None    # why the deal was won/lost (set when marking outcome)
    audio_path: str | None = None
    id: int | None = None
    created_at: datetime | None = None
    theme_embedding: list[float] | None = None
    objections: list[Objection] = field(default_factory=list)
