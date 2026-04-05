from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class PromptExample:
    prompt_id: str
    stage: str
    language: str
    prompt: str
    expected_output: str
    topic: str
    difficulty: str
    token_count_hint: int
    confidence_hint: float
    embedding_projection_hint: float
    metadata: dict[str, Any] = field(default_factory=dict)
