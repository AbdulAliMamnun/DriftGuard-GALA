from __future__ import annotations

from dataclasses import dataclass

from .features import FeatureSnapshot, kl_safe_ratio, stable_language_distribution


@dataclass(slots=True)
class DriftResult:
    total_psi: float
    feature_psi: dict[str, float]
    severity: str


def _psi(actual: list[float], baseline: list[float]) -> float:
    return sum(
        (a - b) * kl_safe_ratio(a, b)
        for a, b in zip(actual, baseline, strict=False)
    )


def classify_severity(total_psi: float, warning_threshold: float, severe_threshold: float) -> str:
    if total_psi >= severe_threshold:
        return "severe"
    if total_psi >= warning_threshold:
        return "warning"
    return "normal"


def compute_drift(
    actual: FeatureSnapshot,
    baseline: FeatureSnapshot,
    warning_threshold: float = 0.10,
    severe_threshold: float = 0.25,
    language_order: list[str] | None = None,
) -> DriftResult:
    language_order = language_order or sorted(
        set(actual.language_distribution) | set(baseline.language_distribution)
    )

    feature_psi = {
        "token_length": _psi(actual.token_length_bins, baseline.token_length_bins),
        "language": _psi(
            stable_language_distribution(actual, language_order),
            stable_language_distribution(baseline, language_order),
        ),
        "embedding_projection": _psi(
            actual.embedding_projection_bins,
            baseline.embedding_projection_bins,
        ),
        "confidence": _psi(actual.confidence_bins, baseline.confidence_bins),
    }
    total_psi = sum(feature_psi.values()) / len(feature_psi)
    severity = classify_severity(total_psi, warning_threshold, severe_threshold)
    return DriftResult(total_psi=total_psi, feature_psi=feature_psi, severity=severity)
