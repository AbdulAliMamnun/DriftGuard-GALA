from __future__ import annotations

from dataclasses import dataclass
from random import Random
from typing import Iterable

from data.schema import PromptExample
from streaming.schema import InferenceLog


@dataclass(slots=True)
class ReplayStage:
    name: str
    language: str
    event_count: int
    token_count_range: tuple[int, int]
    projection_center: float
    confidence_range: tuple[float, float]


SOURCE_PROMPTS = (
    "Summarize the following customer support request.",
    "Explain the difference between inflation and stagflation.",
    "Draft a polite follow-up email to a recruiter.",
    "List the key themes in this article.",
)

SHIFTED_PROMPTS = {
    "yo": (
        "Ṣe akopọ ọrọ yii ni ede Yoruba.",
        "Ṣalaye igbesẹ nipa igbesẹ bi a ṣe le yanju iṣoro yii.",
    ),
    "hi": (
        "इस निर्देश का संक्षिप्त उत्तर दो।",
        "इस अनुच्छेद का सारांश हिंदी में बताइए।",
    ),
}


def _sample_prompt(language: str, rng: Random) -> str:
    if language == "en":
        return rng.choice(SOURCE_PROMPTS)
    return rng.choice(SHIFTED_PROMPTS[language])


def generate_stage(stage: ReplayStage, seed: int = 7) -> list[InferenceLog]:
    rng = Random(seed)
    events: list[InferenceLog] = []
    min_tokens, max_tokens = stage.token_count_range
    min_conf, max_conf = stage.confidence_range

    for _ in range(stage.event_count):
        token_count = rng.randint(min_tokens, max_tokens)
        confidence = round(rng.uniform(min_conf, max_conf), 4)
        projection = round(rng.gauss(stage.projection_center, 0.45), 4)
        events.append(
            InferenceLog.create(
                prompt=_sample_prompt(stage.language, rng),
                language=stage.language,
                token_count=token_count,
                embedding_projection=projection,
                confidence=confidence,
                metadata={"stage": stage.name},
            )
        )
    return events


def build_multilingual_shift_stream(seed: int = 7) -> Iterable[InferenceLog]:
    stages = (
        ReplayStage("baseline_en", "en", 160, (16, 64), 0.10, (0.78, 0.97)),
        ReplayStage("transition_en", "en", 48, (20, 72), 0.35, (0.65, 0.90)),
        ReplayStage("shift_yo", "yo", 96, (18, 80), 1.10, (0.35, 0.74)),
        ReplayStage("shift_hi", "hi", 96, (18, 88), 1.25, (0.32, 0.72)),
    )

    offset = 0
    for stage in stages:
        for event in generate_stage(stage, seed=seed + offset):
            yield event
        offset += 11


def build_stream_from_examples(examples: Iterable[PromptExample], repeat: int = 8) -> list[InferenceLog]:
    events: list[InferenceLog] = []
    ordered_examples = list(examples)
    for _ in range(repeat):
        for example in ordered_examples:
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
