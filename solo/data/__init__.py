from __future__ import annotations

import logging
from typing import Any

__all__ = ["get_logger"]


class _KeywordLoggerAdapter:
    def __init__(self, logger: logging.Logger) -> None:
        self._logger = logger

    @staticmethod
    def _render(event: str, kw: dict[str, Any]) -> str:
        if not kw:
            return event
        return event + " " + " ".join(f"{k}={v!r}" for k, v in kw.items())

    def debug(self, event: str, **kw: Any) -> None:
        self._logger.debug(self._render(event, kw))

    def info(self, event: str, **kw: Any) -> None:
        self._logger.info(self._render(event, kw))

    def warning(self, event: str, **kw: Any) -> None:
        self._logger.warning(self._render(event, kw))

    def error(self, event: str, **kw: Any) -> None:
        self._logger.error(self._render(event, kw))

    def exception(self, event: str, **kw: Any) -> None:
        self._logger.exception(self._render(event, kw))


def get_logger(name: str) -> Any:
    try:
        from solo.logging import get_logger as _solo_get_logger
    except ImportError:
        return _KeywordLoggerAdapter(logging.getLogger(name))
    return _solo_get_logger(name)
