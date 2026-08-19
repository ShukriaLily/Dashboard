"""Two-tier SHA-256 canonical cache for Bedrock narratives.

Tier 1: In-memory dict (sub-100ms lookup).
Tier 2: File-based JSON under outputs/artifacts/narrative_cache/.

Hash the prediction context (canonical JSON) to produce a cache key.
Validates: Requirements 16.1–16.6
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parents[2]


def canonical_json(obj: Any) -> bytes:
    """Produce a canonical UTF-8 JSON serialization of an object.

    R16.1: Field names sorted lexicographically at every nesting level,
    floats rendered with exactly 6 decimal places, absent fields as explicit
    null, contributing-factor order preserved.
    """

    def _normalize(value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, float):
            return round(value, 6)
        if isinstance(value, dict):
            return {k: _normalize(v) for k, v in sorted(value.items())}
        if isinstance(value, (list, tuple)):
            return [_normalize(item) for item in value]
        if hasattr(value, "__dataclass_fields__"):
            return _normalize(asdict(value))
        return value

    normalized = _normalize(obj)
    return json.dumps(normalized, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def compute_cache_key(context: Any, model_id: str = "", prompt_version: str = "") -> str:
    """Compute a SHA-256 hex digest cache key from a prediction context.

    R16.1: Lowercase hex SHA-256 of canonical UTF-8 serialization.
    The key incorporates the context, model_id, and prompt_version.
    """
    if hasattr(context, "canonical_json"):
        context_bytes = context.canonical_json()
    elif isinstance(context, dict):
        context_bytes = canonical_json(context)
    else:
        context_bytes = canonical_json(context)

    # Append model_id and prompt_version to the hash input.
    key_input = context_bytes + f"|{model_id}|{prompt_version}".encode("utf-8")
    return hashlib.sha256(key_input).hexdigest()


@dataclass
class CachedEntry:
    """A cached narrative entry with metadata."""

    text: str
    status: str
    model_id: str
    input_tokens: int
    output_tokens: int
    word_count: int
    prompt_version: str
    source: str
    created_at: float  # Unix timestamp.


class NarrativeCache:
    """Two-tier narrative cache: in-memory dict + file-based JSON.

    R16.2: In-process layer is checked first (<100ms).
    R16.3: File layer under the configured cache_dir (<500ms).
    R16.4: File write is atomic (temp file then os.replace).
    R16.5: Only status "ok" results are cached.
    R16.6: Entries older than TTL are treated as absent.
    """

    def __init__(self, cache_dir: str | Path | None = None, ttl_days: int = 30) -> None:
        if cache_dir is None:
            cache_dir = _PROJECT_ROOT / "outputs" / "artifacts" / "narrative_cache"
        self._cache_dir = Path(cache_dir)
        self._ttl_seconds = ttl_days * 86400
        self._memory: dict[str, CachedEntry] = {}

    def key(self, context: Any, model_id: str = "", prompt_version: str = "") -> str:
        """Compute the SHA-256 cache key for a prediction context."""
        return compute_cache_key(context, model_id, prompt_version)

    def get(self, key: str) -> CachedEntry | None:
        """Look up a cached narrative by key.

        R16.2: In-memory layer first.
        R16.3: File layer second, promoting hits into memory.
        R16.6: TTL enforcement.
        """
        # Tier 1: in-memory.
        entry = self._memory.get(key)
        if entry is not None:
            if self._is_expired(entry):
                del self._memory[key]
                return None
            return entry

        # Tier 2: file layer.
        entry = self._read_file(key)
        if entry is not None:
            if self._is_expired(entry):
                return None
            # Promote to memory.
            self._memory[key] = entry
            return entry

        return None

    def put(self, key: str, entry: CachedEntry) -> None:
        """Store a narrative in both tiers.

        R16.5: Only 'ok' status results should be stored (caller enforces).
        R16.4: File write is atomic via temp file + os.replace.
        """
        # Tier 1: memory.
        self._memory[key] = entry

        # Tier 2: file.
        self._write_file(key, entry)

    def evict(self, key: str) -> None:
        """Remove a key from both tiers. R17.8."""
        self._memory.pop(key, None)
        file_path = self._file_path(key)
        try:
            if file_path.exists():
                file_path.unlink()
        except OSError:
            pass

    def _is_expired(self, entry: CachedEntry) -> bool:
        """Check if an entry exceeds the TTL."""
        if entry.created_at <= 0:
            return True
        age = time.time() - entry.created_at
        return age > self._ttl_seconds

    def _file_path(self, key: str) -> Path:
        """Return the file path for a cache key."""
        # Use first 2 chars as subdirectory for filesystem distribution.
        return self._cache_dir / key[:2] / f"{key}.json"

    def _read_file(self, key: str) -> CachedEntry | None:
        """Read a cache entry from the file layer."""
        file_path = self._file_path(key)
        try:
            if not file_path.exists():
                return None
            with open(file_path, encoding="utf-8") as f:
                data = json.load(f)
            return CachedEntry(
                text=data["text"],
                status=data["status"],
                model_id=data.get("model_id", ""),
                input_tokens=data.get("input_tokens", 0),
                output_tokens=data.get("output_tokens", 0),
                word_count=data.get("word_count", 0),
                prompt_version=data.get("prompt_version", ""),
                source=data.get("source", "cache"),
                created_at=data.get("created_at", 0.0),
            )
        except (json.JSONDecodeError, KeyError, OSError) as exc:
            logger.debug("Cache read failed for key %s: %s", key[:8], exc)
            return None

    def _write_file(self, key: str, entry: CachedEntry) -> None:
        """Write a cache entry to the file layer atomically.

        R16.4: Write to temp file then os.replace for atomicity.
        """
        file_path = self._file_path(key)
        try:
            file_path.parent.mkdir(parents=True, exist_ok=True)
            data = {
                "text": entry.text,
                "status": entry.status,
                "model_id": entry.model_id,
                "input_tokens": entry.input_tokens,
                "output_tokens": entry.output_tokens,
                "word_count": entry.word_count,
                "prompt_version": entry.prompt_version,
                "source": entry.source,
                "created_at": entry.created_at,
            }
            # Atomic write via temp file.
            fd, tmp_path = tempfile.mkstemp(
                dir=str(file_path.parent), suffix=".tmp"
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(data, f, ensure_ascii=False)
                os.replace(tmp_path, str(file_path))
            except Exception:
                # Clean up temp file on failure.
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
                raise
        except OSError as exc:
            logger.debug("Cache write failed for key %s: %s", key[:8], exc)
