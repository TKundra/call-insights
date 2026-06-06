# Call Insights

Turn sales-call recordings into structured coaching insights. Call Insights
transcribes a recorded call, extracts a per-call counselor evaluation with an
LLM, redacts PII, and stores everything (with embeddings) in Postgres so reps
and managers can review what happened, spot recurring objections, and learn
from past calls that closed.

Built around education/EdTech counseling calls, but the analysis schema is
general enough for most consultative sales conversations.

## What it does

- **Transcribe** call audio with speaker diarization (Sarvam STT).
- **Analyze** the transcript into a structured `CounselorEvaluation` (Gemini):
  alignment score, sentiment trend, frequent topics, prospect goals, objections
  (and how well each was handled), missed opportunities, explanation
  effectiveness, coaching recommendations, and next follow-up actions.
- **Redact PII** before any transcript reaches the LLM, the embedding API, or
  the database.
- **Store** calls and objection embeddings in Postgres + pgvector.
- **Serve** a JWT-authenticated FastAPI backend with a static HTML dashboard.
- **Aggregate** trends: hot objection topics, emergent themes via embedding
  clustering, and a situational "playbook" that mines similar past calls to
  surface what worked (won) and what to avoid (lost).

## Architecture

```
audio file
   │
   ▼
transcription  (Sarvam STT, diarized)      call_insights/ingestion/transcription.py
   │
   ▼
PII redaction                              call_insights/core/redaction.py
   │
   ▼
insight extraction  (Gemini → schema)      call_insights/ingestion/analysis.py
   │
   ▼
Postgres + pgvector  (call + embeddings)   call_insights/db/
```

The same `process_call` pipeline ([call_insights/ingestion/pipeline.py](call_insights/ingestion/pipeline.py))
is driven both by the CLI ([main.py](main.py)) and the async `/api/ingest`
endpoint.

| Area        | Module |
|-------------|--------|
| Config / API clients | [call_insights/core/config.py](call_insights/core/config.py) |
| Auth (JWT, password hashing) | [call_insights/core/auth.py](call_insights/core/auth.py) |
| Embeddings | [call_insights/core/embeddings.py](call_insights/core/embeddings.py) |
| DB models / connection / queries | [call_insights/db/](call_insights/db/) |
| Evaluation schema | [call_insights/schemas/insights.py](call_insights/schemas/insights.py) |
| Topic frequency & clustering | [call_insights/analytics/topics.py](call_insights/analytics/topics.py) |
| Situational playbook | [call_insights/analytics/playbook.py](call_insights/analytics/playbook.py) |
| FastAPI app + static frontend | [call_insights/api/app.py](call_insights/api/app.py) |

## Requirements

- Python 3.10+
- PostgreSQL 14+ with the [pgvector](https://github.com/pgvector/pgvector) extension
- API keys for **Sarvam** (speech-to-text) and **Google Gemini** (analysis + embeddings)

## Setup

### 1. Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

> Note: in this project's venv, use `python -m pip` rather than `pip` directly.

### 2. Configure the database

Create the role, database, and `vector` extension on a local Postgres:

```bash
sudo bash setup_db.sh
```

(Adjust the credentials at the top of [setup_db.sh](setup_db.sh) for anything
beyond local development.)

### 3. Configure environment

Copy the example file and fill in your secrets:

```bash
cp .env.example .env
```

Key variables (see [.env.example](.env.example) for the full list):

| Variable | Purpose |
|----------|---------|
| `SARVAM_API_KEY` | Speech-to-text |
| `GEMINI_API_KEY` | Insight extraction + embeddings |
| `DATABASE_URL` | Postgres connection (accepts `postgres://`, `postgresql://`, or `postgresql+psycopg://`) |
| `JWT_SECRET` | Signs login tokens — **change this** for any real deployment |
| `JWT_EXPIRE_MINUTES` | Login validity (default 720 = 12h) |
| `STT_MODEL`, `LLM_MODEL`, `EMBED_MODEL`, `EMBED_DIM` | Model overrides (defaults shown in `.env.example`) |
| `OUTPUT_DIR`, `AUDIO_DIR` | Where transcripts are written / which dir the API may ingest from |

> `EMBED_DIM` must match the pgvector column dimension in the database.

### 4. Initialize tables and seed demo logins

```bash
python main.py --init-db      # create tables
python seed_users.py          # create demo manager + salesperson accounts
```

Demo accounts created by [seed_users.py](seed_users.py):

| Username  | Password     | Role        |
|-----------|--------------|-------------|
| `manager` | `manager123` | manager     |
| `sales`   | `sales123`   | salesperson |

Change these before any real deployment.

## Usage

### CLI — ingest a single call

```bash
python main.py \
  --audio conversation_success.aac \
  --prospect P001 \
  --salesperson S001 \
  --outcome won \
  --speakers 2
```

This transcribes, analyzes, and stores the call, then prints a summary table
and the full structured evaluation. Sample audio lives in [audio/](audio/).

### Web app

```bash
uvicorn call_insights.api.app:app --reload
```

Then open <http://127.0.0.1:8000/login> and sign in with one of the demo
accounts. The dashboard lets you browse prospects and their call history, mark
deal outcomes, view objection trends and clusters, and queue new ingests.

## API

All `/api/*` data endpoints require an `Authorization: Bearer <jwt>` header
(obtained from login).

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/api/auth/login` | Exchange username + password for a JWT |
| `GET`  | `/api/auth/me` | Current user profile (verifies token) |
| `POST` | `/api/auth/logout` | Stateless logout (logs the event) |
| `GET`  | `/api/prospects` | Distinct prospects with call counts |
| `GET`  | `/api/prospects/{id}` | Full call history for a prospect |
| `PATCH`| `/api/prospects/{id}/outcome` | Mark deal won/lost/pending + note |
| `POST` | `/api/playbook` | Distill what worked / failed from similar past calls |
| `GET`  | `/api/calls` | All calls (optional `?salesperson=`) |
| `GET`  | `/api/topics` | Hot objection topics (frequency) |
| `GET`  | `/api/topics/clusters?k=8` | Emergent themes via embedding clustering |
| `POST` | `/api/ingest` | Queue a call for transcription + analysis (async; returns a job id) |
| `GET`  | `/api/ingest/{job_id}` | Poll ingest job status: `queued`/`running`/`completed`/`failed` |

Ingestion runs off the request thread (transcription + two LLM round-trips can
take a minute), so `/api/ingest` returns `202` with a `job_id` you poll for the
result. The in-memory job registry is fine for a single-process deployment;
swap it for a table or Redis to scale across workers.

## Notes & limitations

- **Auth is display-only by role.** Any valid token grants access to all
  endpoints; the role is shown in the UI but not enforced server-side.
- **Single-process ingest registry** is in-memory (see above).
- The API only ingests audio from within `AUDIO_DIR`, with a path-traversal
  guard rejecting absolute paths and `..` escapes.
- `.env`, `output/`, `audio/`, and `docs/` are git-ignored.
