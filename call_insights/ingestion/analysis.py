"""Extract strictly-typed coaching insights from a transcript using Gemini."""
from google.genai import types

from call_insights.core.config import LLM_MODEL, get_llm_client
from call_insights.core.logging import get_logger
from call_insights.schemas.insights import CounselorEvaluation

log = get_logger(__name__)

SYSTEM_PROMPT = (
    "You are an expert sales performance coach tracking EdTech counseling quality. "
    "Analyze the conversation transcript between a sales counselor (Agent) and a prospect (Customer). "
    'The transcript is speaker-tagged (e.g. "Speaker 0", "Speaker 1"); first infer which speaker is '
    "the counselor and which is the prospect from the content. "
    "Be constructive, highly precise, and extract actionable feedback to help increase conversion rates."
)

def extract_insights(transcript: str) -> CounselorEvaluation:
    """Run the transcript through Gemini and return a validated evaluation.

    Uses Gemini's native structured output: passing a Pydantic model as
    response_schema forces the model to emit JSON matching that schema, and
    response.parsed returns a populated instance.
    """
    log.info("Extracting insights with %s (structured output)", LLM_MODEL)
    client = get_llm_client()

    response = client.models.generate_content(
        model=LLM_MODEL,
        contents=f"Analyze this call transcript:\n\n{transcript}",
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            response_mime_type="application/json",  # forces valid JSON output
            response_schema=CounselorEvaluation,    # enforces the Pydantic schema
        ),
    )

    insights = response.parsed
    if insights is None:
        # Gemini returned malformed output or was blocked; surface the raw text.
        raise ValueError(f"Could not parse insights from LLM response: {response.text!r}")

    return insights
