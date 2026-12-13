# src/customs_copilot/api/sample_cache.py
from __future__ import annotations

import logging
from pathlib import Path

from pydantic import BaseModel, ValidationError

logger = logging.getLogger(__name__)


class JsonFileCache[T: BaseModel]:
    """In-memory + JSON-file cache for pre-computed Pydantic models."""

    def __init__(self, cache_path: Path, model_cls: type[T]) -> None:
        self._path = cache_path
        self._model_cls = model_cls
        self._memory: T | None = None

    @property
    def is_warm(self) -> bool:
        return self._memory is not None or self._path.is_file()

    def load(self) -> T | None:
        if self._memory is not None:
            return self._memory
        if not self._path.is_file():
            return None
        try:
            raw = self._path.read_text(encoding="utf-8")
            self._memory = self._model_cls.model_validate_json(raw)
            return self._memory
        except (OSError, ValidationError) as exc:
            logger.warning("Ignoring corrupt sample cache at %s: %s", self._path, exc)
            return None

    def save(self, value: T) -> None:
        self._memory = value
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(value.model_dump_json(indent=2), encoding="utf-8")

    def clear(self) -> None:
        self._memory = None
        if self._path.is_file():
            self._path.unlink()
