"""Schema for the situational playbook synthesized from SIMILAR past calls.

Answers: "Has anyone handled a situation like this? What worked (won deals),
and what should I avoid (lost deals)?"
"""
from typing import List
from pydantic import BaseModel, Field

class PlaybookTip(BaseModel):
    tip: str                         = Field(description="A concrete action to take (from a won call) or to avoid (from a lost call).")
    evidence: str                    = Field(description="What actually happened in a similar call that supports this tip.")

class SituationPlaybook(BaseModel):
    """Playbook a rep reads before a call, learned from similar past calls."""

    situation_summary: str           = Field(description="A one-line restatement of the situation being matched.")
    what_worked: List[PlaybookTip]   = Field(description="Do these — moves that helped close similar WON deals.")
    what_to_avoid: List[PlaybookTip] = Field(description="Avoid these — mistakes/pitfalls from similar LOST deals.")
    recommended_approach: str        = Field(description="A short synthesized game plan for this specific situation.")
    confidence: str                  = Field(description="How much to trust this (e.g. low/medium/high) given how many similar calls were found.")

    # Numeric context — set in code from the search, not by the LLM.
    similar_calls: int               = 0
    won_count: int                   = 0
    lost_count: int                  = 0
