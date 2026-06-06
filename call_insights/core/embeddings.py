"""Text embeddings via Gemini (gemini-embedding-001) for similarity + clustering.

A shared service: the write path (db.repository) embeds on save, and any future
read-side semantic search can reuse the same space.
"""
from google.genai import types

from call_insights.core.config import EMBED_DIM, EMBED_MODEL, get_llm_client
from call_insights.core.logging import get_logger

log = get_logger(__name__)

def embed_text(text: str, task_type: str = "SEMANTIC_SIMILARITY") -> list[float]:
    """Embed a single string into a fixed-dimension vector.

    task_type tunes the embedding space:
      SEMANTIC_SIMILARITY -> general similarity + clustering (our default)
      RETRIEVAL_DOCUMENT  -> text being stored for later retrieval
      RETRIEVAL_QUERY     -> a search query against stored documents
      CLUSTERING          -> grouping/topic discovery
    """
    client = get_llm_client()
    result = client.models.embed_content(
        model=EMBED_MODEL,
        contents=text,
        config=types.EmbedContentConfig(
            output_dimensionality=EMBED_DIM,
            task_type=task_type,
        ),
    )
    return list(result.embeddings[0].values)

def embed_many(texts: list[str], task_type: str = "SEMANTIC_SIMILARITY") -> list[list[float]]:
    """Embed a batch of strings; returns one vector per input, in order."""
    if not texts:
        return []
    log.debug("Embedding %d text(s) with %s (%d-dim)", len(texts), EMBED_MODEL, EMBED_DIM)
    client = get_llm_client()
    result = client.models.embed_content(
        model=EMBED_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(
            output_dimensionality=EMBED_DIM,
            task_type=task_type,
        ),
    )
    return [list(e.values) for e in result.embeddings]
