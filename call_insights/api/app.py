"""FastAPI service exposing call insights + a static HTML frontend.

Run with:
    uvicorn call_insights.api.app:app --reload

Endpoints (all JSON under /api):
    GET  /api/prospects                  -> prospects with call counts
    GET  /api/prospects/{pid}            -> full call history for a prospect
    PATCH /api/prospects/{pid}/outcome   -> mark deal won/lost/pending + note
    GET  /api/calls                      -> all calls (optional ?salesperson=)
    GET  /api/topics                     -> hot topics (objection-topic aggregation)
    GET  /api/topics/clusters?k=8        -> emergent themes via embedding clustering
    POST /api/ingest                     -> transcribe+analyze+store a call
"""
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from call_insights.analytics.playbook import build_situation_playbook
from call_insights.analytics.topics import cluster_objections, topic_frequency
from call_insights.core.auth import create_access_token, decode_access_token, verify_password
from call_insights.core.config import AUDIO_DIR
from call_insights.core.logging import get_logger
from call_insights.db.models import Call
from call_insights.db.repository import (
    get_calls_for_prospect,
    get_user_by_username,
    list_calls,
    update_outcome,
)
from call_insights.ingestion.pipeline import process_call

log = get_logger(__name__)

_OUTCOMES = {"won", "lost", "pending"}

# call_insights/api/app.py -> parents[2] is the project root (where static/ lives).
BASE_DIR = Path(__file__).resolve().parents[2]
STATIC_DIR = BASE_DIR / "static"
# Audio the API is allowed to ingest must live under here (path-traversal guard).
AUDIO_BASE = Path(AUDIO_DIR).resolve()

app = FastAPI(title="Call Insights API")

# --------------------------------------------------------------------------
# Authentication (JWT bearer tokens)
# --------------------------------------------------------------------------
_bearer = HTTPBearer(auto_error=False)

class CurrentUser(BaseModel):
    username: str
    name: str
    role: str
    salesperson_id: str | None = None

def get_current_user(
    creds: HTTPAuthorizationCredentials | None = Depends(_bearer),
) -> CurrentUser:
    """Resolve the logged-in user from the Authorization: Bearer <jwt> header.

    Any valid token grants access (roles are displayed, not gated). Raises 401
    on a missing, malformed, or expired token.
    """
    if creds is None:
        raise HTTPException(status_code=401, detail="Not authenticated")
    payload = decode_access_token(creds.credentials)
    if payload is None:
        raise HTTPException(status_code=401, detail="Invalid or expired token")
    return CurrentUser(
        username=payload["sub"],
        name=payload["name"],
        role=payload["role"],
        salesperson_id=payload.get("salesperson_id"),
    )

class LoginRequest(BaseModel):
    username: str
    password: str

@app.post("/api/auth/login")
def login(body: LoginRequest) -> dict:
    """Exchange username + password for a signed JWT and the user's profile."""
    user = get_user_by_username(body.username)
    if user is None or not verify_password(body.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Invalid username or password")
    token = create_access_token(
        {
            "sub": user.username,
            "name": user.name,
            "role": user.role,
            "salesperson_id": user.salesperson_id,
        },
        now_ts=int(time.time()),
    )
    log.info("Login: %s (role=%s)", user.username, user.role)
    return {
        "access_token": token,
        "token_type": "bearer",
        "user": {
            "username": user.username,
            "name": user.name,
            "role": user.role,
            "salesperson_id": user.salesperson_id,
        },
    }

@app.get("/api/auth/me")
def me(user: CurrentUser = Depends(get_current_user)) -> dict:
    """Profile of the currently authenticated user (also verifies the token)."""
    return user.model_dump()

@app.post("/api/auth/logout")
def logout(user: CurrentUser = Depends(get_current_user)) -> dict:
    """Stateless logout: JWTs aren't server-stored, so the client just discards
    its token. This endpoint exists for symmetry and to log the event."""
    log.info("Logout: %s", user.username)
    return {"ok": True}

# --------------------------------------------------------------------------
# Serialization helpers (ORM -> plain dicts)
# --------------------------------------------------------------------------
def _objection_dict(o) -> dict:
    return {
        "objection_topic": o.objection_topic,
        "raw_statement": o.raw_statement,
        "was_handled_well": o.was_handled_well,
        "handling_critique": o.handling_critique,
    }

def _call_dict(c: Call, include_objections: bool = True) -> dict:
    data = {
        "id": c.id,
        "prospect_id": c.prospect_id,
        "salesperson_id": c.salesperson_id,
        "outcome": c.outcome,
        "outcome_note": c.outcome_note,
        "created_at": c.created_at.isoformat(),
        "alignment_score": c.alignment_score,
        "sentiment_trend": c.sentiment_trend,
        "explanation_effectiveness": c.explanation_effectiveness,
        "speaker_role_mapping": c.speaker_role_mapping,
        "frequent_topics": c.frequent_topics,
        "primary_goals": c.primary_goals,
        "missed_opportunities": c.missed_opportunities,
        "coaching_recommendations": c.coaching_recommendations,
        "next_followup_actions": c.next_followup_actions,
    }
    if include_objections:
        data["objections"] = [_objection_dict(o) for o in c.objections]
    return data

# --------------------------------------------------------------------------
# Salesperson endpoints
# --------------------------------------------------------------------------
@app.get("/api/prospects")
def list_prospects(_user: CurrentUser = Depends(get_current_user)) -> list[dict]:
    """Distinct prospects with how many calls each has."""
    counts: dict[str, int] = {}
    for c in list_calls():
        counts[c.prospect_id] = counts.get(c.prospect_id, 0) + 1
    return [{"prospect_id": pid, "calls": n} for pid, n in sorted(counts.items())]

@app.get("/api/prospects/{prospect_id}")
def prospect_history(prospect_id: str, _user: CurrentUser = Depends(get_current_user)) -> dict:
    calls = get_calls_for_prospect(prospect_id)
    if not calls:
        raise HTTPException(status_code=404, detail=f"No calls for prospect {prospect_id!r}")
    return {"prospect_id": prospect_id, "calls": [_call_dict(c) for c in calls]}

class OutcomeUpdate(BaseModel):
    outcome: str
    note: str | None = None

@app.patch("/api/prospects/{prospect_id}/outcome")
def set_outcome(
    prospect_id: str,
    body: OutcomeUpdate,
    _user: CurrentUser = Depends(get_current_user),
) -> dict:
    """Mark a prospect's deal won/lost/pending with an optional note."""
    if body.outcome not in _OUTCOMES:
        raise HTTPException(status_code=422, detail=f"outcome must be one of {sorted(_OUTCOMES)}")
    updated = update_outcome(prospect_id, body.outcome, body.note)
    if updated == 0:
        raise HTTPException(status_code=404, detail=f"No calls for prospect {prospect_id!r}")
    return {"prospect_id": prospect_id, "outcome": body.outcome, "note": body.note, "calls_updated": updated}

# --------------------------------------------------------------------------
# Situational playbook (learn from similar past calls across all reps)
# --------------------------------------------------------------------------
class PlaybookRequest(BaseModel):
    situation_text: str | None = None
    prospect_id: str | None = None

@app.post("/api/playbook")
def playbook(req: PlaybookRequest, _user: CurrentUser = Depends(get_current_user)) -> dict:
    """Find similar past calls and distill what worked (won) / what to avoid (lost)."""
    try:
        pb = build_situation_playbook(req.situation_text, req.prospect_id)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    return pb.model_dump()

# --------------------------------------------------------------------------
# Manager / trends endpoints
# --------------------------------------------------------------------------
@app.get("/api/calls")
def all_calls(
    salesperson: str | None = None,
    _user: CurrentUser = Depends(get_current_user),
) -> list[dict]:
    return [_call_dict(c, include_objections=False) for c in list_calls(salesperson)]

@app.get("/api/topics")
def topics(_user: CurrentUser = Depends(get_current_user)) -> list[dict]:
    return topic_frequency()

@app.get("/api/topics/clusters")
def topic_clusters(
    k: int = Query(8, ge=2, le=15),
    _user: CurrentUser = Depends(get_current_user),
) -> list[dict]:
    """Cluster objection embeddings into emergent themes (calls the LLM)."""
    return cluster_objections(num_clusters=k)

# --------------------------------------------------------------------------
# Ingestion endpoint (async job: transcription + 2 LLM round-trips can take a
# minute, so we run it off the request thread and let the client poll status).
# --------------------------------------------------------------------------
class IngestRequest(BaseModel):
    audio_path: str
    prospect_id: str
    salesperson_id: str
    outcome: Literal["won", "lost", "pending"] = "pending"
    num_speakers: int = Field(2, ge=1, le=10)

def _resolve_audio_path(raw: str) -> str:
    """Resolve a client-supplied audio path safely under AUDIO_BASE.

    Rejects absolute paths and '..' traversal that would escape the audio
    directory, and requires the file to exist. Returns the absolute path.
    """
    candidate = (AUDIO_BASE / raw).resolve()
    try:
        candidate.relative_to(AUDIO_BASE)
    except ValueError:
        raise HTTPException(status_code=400, detail="audio_path must stay within the audio directory")
    if not candidate.is_file():
        raise HTTPException(status_code=404, detail=f"audio file not found: {raw!r}")
    return str(candidate)

# In-memory job registry. Fine for a single-process deployment; swap for a table
# or Redis if you scale to multiple workers.
# _jobs_lock tackles race condition, so only one thread can modify/read that critical section at a time.
_jobs: dict[str, dict] = {}
_jobs_lock = threading.Lock()
_ingest_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="ingest")

def _run_ingest(job_id: str, params: dict) -> None:
    with _jobs_lock:
        _jobs[job_id]["status"] = "running"
    try:
        call_id, evaluation = process_call(**params)
        with _jobs_lock:
            _jobs[job_id].update(
                status="completed",
                result={"call_id": call_id, "evaluation": evaluation.model_dump()},
            )
    except Exception as exc:  # noqa: BLE001 - record any failure for the poller
        log.exception("ingest job %s failed", job_id)
        with _jobs_lock:
            _jobs[job_id].update(status="failed", error=str(exc))

@app.post("/api/ingest", status_code=202)
def ingest(req: IngestRequest, _user: CurrentUser = Depends(get_current_user)) -> dict:
    """Queue a call for transcription + analysis. Returns a job id immediately;
    poll GET /api/ingest/{job_id} for status and the eventual result."""
    audio_path = _resolve_audio_path(req.audio_path)
    job_id = uuid.uuid4().hex

    with _jobs_lock:
        _jobs[job_id] = {"status": "queued", "result": None, "error": None}

    _ingest_pool.submit(
        _run_ingest,
        job_id,
        {
            "audio_path": audio_path,
            "prospect_id": req.prospect_id,
            "salesperson_id": req.salesperson_id,
            "outcome": req.outcome,
            "num_speakers": req.num_speakers,
        },
    )

    return {"job_id": job_id, "status": "queued"}

@app.get("/api/ingest/{job_id}")
def ingest_status(job_id: str, _user: CurrentUser = Depends(get_current_user)) -> dict:
    """Status of a queued ingest job: queued | running | completed | failed."""
    with _jobs_lock:
        job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"unknown job {job_id!r}")
    return {"job_id": job_id, **job}

# --------------------------------------------------------------------------
# Static frontend
# --------------------------------------------------------------------------
@app.get("/")
def index() -> FileResponse:
    # The dashboard HTML itself is public; its JS redirects to /login when there
    # is no valid token, and every /api/* data call is auth-gated server-side.
    return FileResponse(STATIC_DIR / "index.html")

@app.get("/login")
def login_page() -> FileResponse:
    return FileResponse(STATIC_DIR / "login.html")

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
