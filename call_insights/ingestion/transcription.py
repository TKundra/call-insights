"""Speech-to-text with speaker diarization via Sarvam's batch job API."""
import json
import uuid

from pathlib import Path
from call_insights.core.config import OUTPUT_DIR, STT_MODEL, get_sarvam_client
from call_insights.core.logging import get_logger

log = get_logger(__name__)

def transcribe_call(
    audio_path: str,
    output_dir: str = OUTPUT_DIR,
    num_speakers: int = 2,
) -> str:
    """Transcribe an audio file and return a speaker-tagged transcript.

    Diarization is only available via the batch speech_to_text_job workflow.
      language_code="unknown" -> auto-detect (don't force hi-IN, or output comes
                                 back transliterated into Devanagari script)
      mode="translate"        -> normalize the English/Hinglish call to clean
                                 English, best for LLM insights + embeddings
    """
    log.info("Transcribing %s (Sarvam %s, diarization, %d speakers)", audio_path, STT_MODEL, num_speakers)
    client = get_sarvam_client()

    job = client.speech_to_text_job.create_job(
        language_code="unknown",
        model=STT_MODEL,
        mode="translate",
        with_diarization=True,    # enable speaker separation
        num_speakers=num_speakers,
    )

    # Upload the audio file, start the job, and wait for it to finish.
    job.upload_files(file_paths=[audio_path])
    job.start()
    job.wait_until_complete()

    # Download into a unique per-call subdirectory so concurrent jobs and earlier
    # runs can't have their *.json picked up by mistake. Sarvam names the output
    # after the audio file (e.g. "conversation.json"), so prefer the file whose
    # stem matches this audio; fall back to the only JSON in the isolated dir.
    audio_stem = Path(audio_path).stem
    job_dir = Path(output_dir) / f"{audio_stem}-{uuid.uuid4().hex[:8]}"
    job_dir.mkdir(parents=True, exist_ok=True)
    job.download_outputs(output_dir=str(job_dir))

    result_file = job_dir / f"{audio_stem}.json"
    if not result_file.exists():
        result_file = next(job_dir.glob("*.json"), None)
    if result_file is None:
        raise RuntimeError(
            f"Sarvam job completed but produced no JSON output in {job_dir!r} "
            f"for audio {audio_path!r}."
        )
    stt_response = json.loads(result_file.read_text(encoding="utf-8"))
    log.info("Transcription complete: %s", result_file)

    return build_transcript(stt_response)

def build_transcript(stt_response: dict) -> str:
    """Build a speaker-tagged transcript from a Sarvam STT response.

    Diarization returns neutral speaker_id ("0"/"1"); we keep those labels and
    let the LLM infer who is the Agent vs the Customer from the conversation
    content (don't hardcode the mapping -- diarization can mislabel turns).
    """
    entries = stt_response.get("diarized_transcript", {}).get("entries") or []
    if entries:
        return "\n".join(
            f"Speaker {e['speaker_id']}: {e['transcript']}" for e in entries
        )

    # Fallback if diarization is unavailable.
    return stt_response["transcript"]
