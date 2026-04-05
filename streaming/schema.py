from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any
import uuid


def utc_now_iso() -> str:
    return datetime.now(tz=timezone.utc).isoformat()


@dataclass(slots=True)
class InferenceLog:
    request_id: str
    timestamp: str
    prompt: str
    language: str
    token_count: int
    embedding_projection: float
    confidence: float
    metadata: dict[str, Any] = field(default_factory=dict)
    label: str | None = None

    @classmethod
    def create(
        cls,
        prompt: str,
        language: str,
        token_count: int,
        embedding_projection: float,
        confidence: float,
        metadata: dict[str, Any] | None = None,
        label: str | None = None,
    ) -> "InferenceLog":
        return cls(
            request_id=str(uuid.uuid4()),
            timestamp=utc_now_iso(),
            prompt=prompt,
            language=language,
            token_count=token_count,
            embedding_projection=embedding_projection,
            confidence=confidence,
            metadata=metadata or {},
            label=label,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
