"""Central logging setup, backed by Rich for readable console output.

Call setup_logging() once at process start (CLI entry points). Library modules
just do `log = get_logger(__name__)` and never configure handlers themselves.
"""
import logging
from rich.logging import RichHandler

_CONFIGURED = False

# Third-party libraries that are noisy at INFO; keep them at WARNING.
_NOISY = ("httpx", "httpcore", "urllib3", "google_genai", "google.genai", "sarvamai")

def setup_logging(level: str = "INFO") -> None:
    """Configure root logging with a Rich handler. Idempotent."""
    global _CONFIGURED
    if _CONFIGURED:
        logging.getLogger().setLevel(level)
        return
    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(rich_tracebacks=True, show_path=False, markup=True)],
    )
    for name in _NOISY:
        logging.getLogger(name).setLevel(logging.WARNING)
    _CONFIGURED = True

def get_logger(name: str) -> logging.Logger:
    """Return a module logger (configured lazily by setup_logging())."""
    return logging.getLogger(name)
