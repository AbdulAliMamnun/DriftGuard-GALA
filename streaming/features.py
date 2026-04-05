from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Iterable
import math

from .schema import InferenceLog


def _histogram(values: list[float], bins: int, lower: float, upper: float) -> list[float]:
    if not values:
        return [0.0] * bins
    width = (upper - lower) / bins
    counts = [0.0] * bins
    for value in values:
        clipped = min(max(value, lower), upper - 1e-9)
        index = int((clipped - lower) / width)
        counts[index] += 1.0
    total = sum(counts)
    return [count / total for count in counts]


@dataclass(slots=True)
class FeatureSnapshot:
    token_length_bins: list[float]
    language_distribution: dict[str, float]
    embedding_projection_bins: list[float]
    confidence_bins: list[float]
    sample_count: int


def summarize_window(events: Iterable[InferenceLog]) -> FeatureSnapshot:
    rows = list(events)
    sample_count = len(rows)
    languages = Counter(event.language for event in rows)
    token_counts = [float(event.token_count) for event in rows]
    projections = [event.embedding_projection for event in rows]
    confidences = [event.confidence for event in rows]

    language_distribution = {
        language: count / sample_count for language, count in languages.items()
    } if sample_count else {}

    return FeatureSnapshot(
        token_length_bins=_histogram(token_counts, bins=6, lower=0.0, upper=128.0),
        language_distribution=language_distribution,
        embedding_projection_bins=_histogram(projections, bins=6, lower=-2.0, upper=3.0),
        confidence_bins=_histogram(confidences, bins=6, lower=0.0, upper=1.0),
        sample_count=sample_count,
    )


def stable_language_distribution(snapshot: FeatureSnapshot, language_order: list[str]) -> list[float]:
    return [snapshot.language_distribution.get(language, 0.0) for language in language_order]


def kl_safe_ratio(actual: float, baseline: float, epsilon: float = 1e-6) -> float:
    actual = max(actual, epsilon)
    baseline = max(baseline, epsilon)
    return math.log(actual / baseline)
