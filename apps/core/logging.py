"""JSON log formatter for production (one object per line, GELF-friendly)."""

from __future__ import annotations

import json
import logging


class JSONFormatter(logging.Formatter):
    """Render each log record as a single JSON object line."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict = {
            "ts": self.formatTime(record, datefmt="%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        for key in ("status_code", "path", "method", "duration_ms", "variant", "model_id"):
            value = getattr(record, key, None)
            if value is not None:
                payload[key] = value
        return json.dumps(payload, ensure_ascii=False)
