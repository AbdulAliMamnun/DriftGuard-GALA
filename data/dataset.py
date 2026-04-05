from __future__ import annotations

from pathlib import Path
from typing import Iterable
import json

from data.schema import PromptExample
from streaming.schema import InferenceLog


def load_prompt_examples(path: str | Path) -> list[PromptExample]:
    dataset_path = Path(path)
    records: list[PromptExample] = []
    for line in dataset_path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        records.append(PromptExample(**payload))
    return records


def examples_to_inference_logs(examples: Iterable[PromptExample]) -> list[InferenceLog]:
    events: list[InferenceLog] = []
    for example in examples:
        events.append(
            InferenceLog.create(
                prompt=example.prompt,
                language=example.language,
                token_count=example.token_count_hint,
                embedding_projection=example.embedding_projection_hint,
                confidence=example.confidence_hint,
                metadata={
                    'stage': example.stage,
                    'topic': example.topic,
                    'difficulty': example.difficulty,
                    **example.metadata,
                },
                label=example.expected_output,
            )
        )
    return events
