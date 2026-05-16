"""Main semantic classifier for Nomic rule change proposals.

Uses LLM-based classification with caching and retry logic.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

from analysis.data_loading.unified import ProposalRecord
from analysis.semantic_intent.cache import ClassificationCache
from analysis.semantic_intent.prompts import (
    CLASSIFICATION_PROMPT,
    CLASSIFICATION_SYSTEM_PROMPT,
)
from analysis.semantic_intent.providers import classify_text
from analysis.semantic_intent.taxonomy import IntentCategory, SemanticClassification

logger = logging.getLogger(__name__)

MAX_RETRIES = 3

# Fallback classification when parsing fails
_FALLBACK = SemanticClassification(
    category=IntentCategory.COSMETIC,
    complexity=1,
    strategic_depth=3,
    destructiveness=1,
    rule_awareness=1,
    reasoning="Classification failed; fallback to COSMETIC.",
    raw_response="",
)


def _clamp(value: int, lo: int = 1, hi: int = 5) -> int:
    """Clamp an integer to [lo, hi]."""
    return max(lo, min(hi, value))


def _extract_json(text: str) -> dict:
    """Extract a JSON object from LLM response text.

    Handles responses wrapped in markdown code fences or with
    surrounding prose.
    """
    # Try to find JSON in code fences first
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence_match:
        return json.loads(fence_match.group(1))

    # Try to find a bare JSON object
    brace_match = re.search(r"\{[^{}]*\}", text, re.DOTALL)
    if brace_match:
        return json.loads(brace_match.group(0))

    # Last resort: try parsing the whole text
    return json.loads(text)


class SemanticClassifier:
    """LLM-based semantic classifier for Nomic proposals.

    Features:
      - Cache-first strategy to avoid redundant API calls
      - Retry logic on parse failures (up to MAX_RETRIES)
      - Batch processing with progress logging
      - Graceful fallback on persistent errors
    """

    def __init__(
        self,
        provider: str = "anthropic",
        model: str | None = None,
        cache_path: Path | None = None,
        batch_size: int = 10,
    ) -> None:
        self._provider = provider
        self._model = model
        self._batch_size = batch_size
        self._cache = ClassificationCache(
            cache_path or Path(".cache/semantic_classifications.json")
        )

    def classify_proposal(self, proposal: ProposalRecord) -> SemanticClassification:
        """Classify a single proposal, using cache when available."""
        text = proposal.proposal_text or ""

        # Cache lookup
        cached = self._cache.lookup(text)
        if cached is not None:
            return cached

        # Build prompt and call LLM with retries
        prompt = self._build_prompt(proposal)
        classification = self._classify_with_retries(prompt, text)

        # Store in cache
        self._cache.store(text, classification)
        return classification

    def batch_classify(
        self,
        proposals: list[ProposalRecord],
    ) -> list[tuple[ProposalRecord, SemanticClassification]]:
        """Classify all proposals with cache-first strategy.

        Saves cache to disk after each batch of ``batch_size`` proposals.
        """
        results: list[tuple[ProposalRecord, SemanticClassification]] = []
        total = len(proposals)

        for i, proposal in enumerate(proposals):
            classification = self.classify_proposal(proposal)
            results.append((proposal, classification))

            # Progress logging and cache flush per batch
            if (i + 1) % self._batch_size == 0 or (i + 1) == total:
                self._cache.save()
                stats = self._cache.stats()
                logger.info(
                    "Progress: %d/%d classified (cache hits=%d, misses=%d)",
                    i + 1,
                    total,
                    stats["hits"],
                    stats["misses"],
                )

        return results

    def _build_prompt(self, proposal: ProposalRecord) -> str:
        """Build the classification prompt for a proposal."""
        scores = proposal.scores_after
        player_score = (
            scores[proposal.player] if proposal.player < len(scores) else 0
        )
        return CLASSIFICATION_PROMPT.format(
            proposal_text=proposal.proposal_text or "",
            turn=proposal.turn,
            player=proposal.player,
            player_score=player_score,
            all_scores=scores,
            change_type=proposal.change_type or "UNKNOWN",
        )

    def _classify_with_retries(
        self, prompt: str, proposal_text: str
    ) -> SemanticClassification:
        """Call LLM and parse response, retrying on failure."""
        last_error: Exception | None = None

        for attempt in range(1, MAX_RETRIES + 1):
            try:
                raw = classify_text(
                    prompt,
                    provider=self._provider,
                    model=self._model,
                    system_prompt=CLASSIFICATION_SYSTEM_PROMPT,
                )
                return self._parse_response(raw)
            except Exception as exc:
                last_error = exc
                logger.warning(
                    "Classification attempt %d/%d failed for '%.60s...': %s",
                    attempt,
                    MAX_RETRIES,
                    proposal_text,
                    exc,
                )

        logger.error(
            "All %d classification attempts failed for '%.60s...': %s. Using fallback.",
            MAX_RETRIES,
            proposal_text,
            last_error,
        )
        return _FALLBACK

    def _parse_response(self, response: str) -> SemanticClassification:
        """Parse LLM response JSON into SemanticClassification.

        Raises ValueError if the response cannot be parsed.
        """
        data = _extract_json(response)

        category_str = data.get("category", "").lower().strip()
        try:
            category = IntentCategory(category_str)
        except ValueError:
            raise ValueError(f"Unknown category: {category_str!r}") from None

        return SemanticClassification(
            category=category,
            complexity=_clamp(int(data.get("complexity", 1))),
            strategic_depth=_clamp(int(data.get("strategic_depth", 3))),
            destructiveness=_clamp(int(data.get("destructiveness", 1))),
            rule_awareness=_clamp(int(data.get("rule_awareness", 1))),
            reasoning=str(data.get("reasoning", "")),
            raw_response=response,
        )
