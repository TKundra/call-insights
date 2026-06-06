"""Configuration and API client factories.

Secrets are read from environment variables (loaded from a local .env file)
instead of being hardcoded in source.
"""
import os

from dotenv import load_dotenv
from google import genai
from sarvamai import SarvamAI

load_dotenv()  # read key=value pairs from a local .env file into os.environ

def _require_env(name: str) -> str:
    """Read a required env var, failing with a clear message if it's missing.

    Beats a bare os.environ[name] KeyError: the operator sees exactly which
    variable to set rather than an opaque traceback.
    """
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(
            f"Required environment variable {name!r} is not set. "
            "Add it to your .env file (see .env.example) or export it before starting."
        )
    return value

SARVAM_API_KEY = _require_env("SARVAM_API_KEY")
GEMINI_API_KEY = _require_env("GEMINI_API_KEY")

# Postgres + pgvector connection string for the LOCAL Postgres on this machine.
# Override via DATABASE_URL in .env (recommended, keeps the password out of source).
_raw_db_url = os.getenv("DATABASE_URL")

if _raw_db_url is None:
    _raw_db_url = (
        f"postgres://{os.environ['DB_USER']}:"
        f"{os.environ['DB_PASSWORD']}@"
        f"{os.environ['DB_HOST']}:"
        f"{os.environ['DB_PORT']}/"
        f"{os.environ['DB_NAME']}"
    )

def _normalize_db_url(url: str) -> str:
    """Return a libpq/psycopg-compatible postgresql:// connection string.

    Accepts postgres://, postgresql://, or SQLAlchemy's postgresql+psycopg://
    and strips any driver suffix, since we connect with psycopg directly.
    """
    if url.startswith("postgresql+psycopg://"):
        return "postgresql://" + url[len("postgresql+psycopg://"):]
    if url.startswith("postgres://"):
        return "postgresql://" + url[len("postgres://"):]
    return url  # already postgresql://

DATABASE_URL = _normalize_db_url(_raw_db_url)

# Model + path choices kept in one place. Each is overridable via env so we can
# tune models or relocate working dirs without a code change + redeploy.
STT_MODEL   = _require_env("STT_MODEL")      # Indian accents + Hinglish
LLM_MODEL   = _require_env("LLM_MODEL")      # use gemini-2.5-pro for depth
EMBED_MODEL = _require_env("EMBED_MODEL")    # similarity + clustering
EMBED_DIM   = int(_require_env("EMBED_DIM")) # must match the pgvector columns

# Where transcription outputs land, and the directory API ingest reads audio from.
OUTPUT_DIR  = _require_env("OUTPUT_DIR")
AUDIO_DIR   = _require_env("AUDIO_DIR")

# Auth: secret used to sign login JWTs, and how long a token stays valid.
# A default is provided so existing setups keep working; set JWT_SECRET in .env
# for any real deployment (the default is intentionally not secret).
JWT_SECRET         = _require_env("JWT_SECRET")
JWT_EXPIRE_MINUTES = int(_require_env("JWT_EXPIRE_MINUTES"))  # 12 hours

def get_sarvam_client() -> SarvamAI:
    """Sarvam client for speech-to-text."""
    return SarvamAI(api_subscription_key=SARVAM_API_KEY)

def get_llm_client() -> genai.Client:
    """Google AI Studio client (pip install google-genai)."""
    return genai.Client(api_key=GEMINI_API_KEY)
