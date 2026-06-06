"""End-to-end ingestion: audio file -> transcript -> insights -> Postgres."""
from call_insights.core.config import OUTPUT_DIR
from call_insights.core.logging import get_logger
from call_insights.core.redaction import redact_pii
from call_insights.db.repository import save_evaluation
from call_insights.ingestion.analysis import extract_insights
from call_insights.ingestion.transcription import transcribe_call
from call_insights.schemas.insights import CounselorEvaluation

log = get_logger(__name__)

def process_call(
    audio_path: str,
    prospect_id: str,
    salesperson_id: str,
    outcome: str = "pending",
    num_speakers: int = 2,
    output_dir: str = OUTPUT_DIR,
) -> tuple[int, CounselorEvaluation]:
    """Transcribe, analyze, and persist one call.

    Returns the stored call id and the extracted evaluation.
    """
    log.info("Processing call: %s", audio_path)

    # process STT
    transcript = transcribe_call(audio_path, output_dir=output_dir, num_speakers=num_speakers)

    # Redact PII before the transcript reaches the LLM, the embedding API, or the
    # database — everything downstream sees only the masked text.
    transcript = redact_pii(transcript)
    evaluation = extract_insights(transcript)

    # save to db with embeddings
    call_id = save_evaluation(
        evaluation=evaluation,
        transcript=transcript,
        prospect_id=prospect_id,
        salesperson_id=salesperson_id,
        outcome=outcome,
        audio_path=audio_path,
    )

    return call_id, evaluation
