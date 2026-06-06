"""Schema for the per-call coaching evaluation extracted by the LLM."""
from typing import List
from pydantic import BaseModel, Field

class ObjectionDetail(BaseModel):
    objection_topic: str                      = Field(description="The core topic of objection, e.g., course fees, online format, placement worries.")
    raw_statement: str                        = Field(description="The actual text statement or question from the prospect.")
    was_handled_well: bool                    = Field(description="True if the counselor answered confidently and addressed the root worry. False if ignored or deflected.")
    handling_critique: str                    = Field(description="Short critique of how the counselor handled this specific objection.")

class CounselorEvaluation(BaseModel):
    speaker_role_mapping: str                 = Field(description="Which speaker id is the Counselor/Agent and which is the Prospect/Customer, inferred from the conversation content.")
    frequent_topics: List[str]                = Field(description="List of top 3-4 topics discussed during the call.")
    primary_goals: List[str]                  = Field(description="What the prospect wants to achieve (e.g., job switch, upskilling, degree guidance).")
    objections_tracked: List[ObjectionDetail] = Field(description="Detailed list of all barriers/objections brought up by the customer.")
    missed_opportunities: List[str]           = Field(description="Specific instances where the counselor should have asked a follow-up question but didn't.")
    explanation_effectiveness: str            = Field(description="Evaluation of how clearly the counselor explained outcomes, placements, and pricing.")
    sentiment_trend: str                      = Field(description="Did the prospect's frustration/hesitation decrease or increase over the course of the call? Cite evidence.")
    alignment_score: int                      = Field(description="Scale 1-10. Was the conversation aligned with the student's actual requirements?", ge=1, le=10)
    coaching_recommendations: List[str]       = Field(description="Actionable coaching tips for this counselor to improve their next call.")
    next_followup_actions: List[str]          = Field(description="Concrete next steps to be taken on the next follow-up call.")
