"""Call Insights — transcribe sales calls and extract structured coaching insights.

Layered sub-packages:
    core/       configuration, API clients, embeddings service
    schemas/    Pydantic output contracts (insights, playbook)
    db/         ORM models, engine/session, repository (Postgres + pgvector)
    ingestion/  audio -> transcript -> insights -> store
    analytics/  read-side intelligence: post-call debrief, playbook, hot topics
    api/        FastAPI app + static frontend
"""
