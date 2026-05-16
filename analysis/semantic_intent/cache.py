"""JSON file-based cache for semantic classification results.

Avoids redundant LLM API calls by caching classification results
keyed by a hash of the proposal text and prompt version.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

from analysis.semantic_intent.taxonomy import IntentCategory, SemanticClassification

logger = logging.getLogger(__name__)

# Imported in prompts.py; re-import here to avoid circular dependency
_PROMPT_VERSION = "v1"


def _make_key(proposal_text: str, prompt_version: str | None = None) -> str:
    """Generate a cache key from proposal text and prompt version."""
    version = prompt_version or _PROMPT_VERSION
    raw = f"{proposal_text}|{version}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _classification_to_dict(c: SemanticClassification) -> dict:
    """Serialize a SemanticClassification to a JSON-compatible dict."""
    return {
        "category": c.category.value,
        "complexity": c.complexity,
        "strategic_depth": c.strategic_depth,
        "destructiveness": c.destructiveness,
        "rule_awareness": c.rule_awareness,
        "reasoning": c.reasoning,
        "raw_response": c.raw_response,
    }


def _dict_to_classification(d: dict) -> SemanticClassification:
    """Deserialize a dict back into a SemanticClassification."""
    return SemanticClassification(
        category=IntentCategory(d["category"]),
        complexity=d["complexity"],
        strategic_depth=d["strategic_depth"],
        destructiveness=d["destructiveness"],
        rule_awareness=d["rule_awareness"],
        reasoning=d["reasoning"],
        raw_response=d.get("raw_response", ""),
    )


class ClassificationCache:
    """File-backed cache for semantic classification results."""

    def __init__(self, cache_path: Path) -> None:
        self._path = cache_path
        self._data: dict[str, dict] = {}
        self._hits = 0
        self._misses = 0
        self.load()

    def load(self) -> None:
        """Read cache from disk. No-op if file does not exist."""
        if self._path.exists():
            try:
                with open(self._path, encoding="utf-8") as f:
                    self._data = json.load(f)
                logger.info("Loaded %d cached classifications from %s", len(self._data), self._path)
            except (json.JSONDecodeError, OSError) as exc:
                logger.warning("Failed to load cache from %s: %s", self._path, exc)
                self._data = {}
        else:
            self._data = {}

    def save(self) -> None:
        """Flush cache to disk."""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._path, "w", encoding="utf-8") as f:
            json.dump(self._data, f, indent=2, ensure_ascii=False)
        logger.debug("Saved %d cached classifications to %s", len(self._data), self._path)

    def lookup(self, proposal_text: str) -> SemanticClassification | None:
        """Look up a cached classification by proposal text.

        Returns None on cache miss.
        """
        key = _make_key(proposal_text)
        entry = self._data.get(key)
        if entry is not None:
            self._hits += 1
            try:
                return _dict_to_classification(entry)
            except (KeyError, ValueError) as exc:
                logger.warning("Corrupt cache entry for key %s: %s", key[:12], exc)
                return None
        self._misses += 1
        return None

    def store(self, proposal_text: str, classification: SemanticClassification) -> None:
        """Store a classification result in the cache."""
        key = _make_key(proposal_text)
        self._data[key] = _classification_to_dict(classification)

    def stats(self) -> dict[str, int]:
        """Return cache hit/miss statistics."""
        return {
            "hits": self._hits,
            "misses": self._misses,
            "total": len(self._data),
        }
