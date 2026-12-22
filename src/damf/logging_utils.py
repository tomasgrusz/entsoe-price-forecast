"""Logging setup: one logger per module (``logging.getLogger(__name__)``), configured here."""

from __future__ import annotations

import logging
import re

_SECRET_PATTERNS = [
    re.compile(r"(securityToken=)[^&\s]+", re.IGNORECASE),
    re.compile(r"(ENTSOE_API_KEY\s*[=:]\s*)\S+", re.IGNORECASE),
]


class RedactSecretsFilter(logging.Filter):
    """Belt-and-braces: scrub API tokens from log messages (e.g. URLs logged by libraries)."""

    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        redacted = msg
        for pat in _SECRET_PATTERNS:
            redacted = pat.sub(r"\1***", redacted)
        if redacted != msg:
            record.msg, record.args = redacted, None
        return True


def setup_logging(level: str = "INFO") -> None:
    """Configure root logging once, with secret redaction on every handler."""
    root = logging.getLogger()
    if not any(isinstance(f, RedactSecretsFilter) for h in root.handlers for f in h.filters):
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s"))
        handler.addFilter(RedactSecretsFilter())
        root.handlers = [handler]
    root.setLevel(level.upper())
