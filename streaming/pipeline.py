from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Iterable

from .features import FeatureSnapshot, summarize_window
from .psi import DriftResult, compute_drift
from .schema import InferenceLog


@dataclass(slots=True)
class AdaptationTrigger:
    window_index: int
    drift: DriftResult
    reason: str


@dataclass(slots=True)
class PipelineConfig:
    baseline_window_count: int = 5
    active_window_size: int = 32
    severe_windows_required: int = 3
    cooldown_windows: int = 2


class DriftPipeline:
    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self._recent_severity: deque[str] = deque(maxlen=config.severe_windows_required)
        self._cooldown_remaining = 0

    def _baseline_from_windows(self, windows: list[list[InferenceLog]]) -> FeatureSnapshot:
        merged = [event for window in windows for event in window]
        return summarize_window(merged)

    def run(self, events: Iterable[InferenceLog]) -> tuple[FeatureSnapshot, list[AdaptationTrigger]]:
        event_list = list(events)
        window_size = self.config.active_window_size
        windows = [
            event_list[index:index + window_size]
            for index in range(0, len(event_list), window_size)
            if event_list[index:index + window_size]
        ]
        if len(windows) <= self.config.baseline_window_count:
            raise ValueError("Not enough windows to establish baseline and active replay.")

        baseline = self._baseline_from_windows(windows[: self.config.baseline_window_count])
        triggers: list[AdaptationTrigger] = []

        for offset, window in enumerate(
            windows[self.config.baseline_window_count :],
            start=self.config.baseline_window_count,
        ):
            snapshot = summarize_window(window)
            drift = compute_drift(snapshot, baseline)
            self._recent_severity.append(drift.severity)

            if self._cooldown_remaining > 0:
                self._cooldown_remaining -= 1
                continue

            severe_run = list(self._recent_severity).count("severe")
            if severe_run >= self.config.severe_windows_required:
                triggers.append(
                    AdaptationTrigger(
                        window_index=offset,
                        drift=drift,
                        reason=f"{severe_run} severe windows reached adaptation threshold",
                    )
                )
                self._recent_severity.clear()
                self._cooldown_remaining = self.config.cooldown_windows

        return baseline, triggers
