from __future__ import annotations

from dataclasses import dataclass
from itertools import islice
from typing import Iterable

from data.huggingface import (
    DatasetSource,
    build_aya_eval_source,
    build_aya_quality_source,
    build_aya_stream_source,
    load_hf_dataset,
)
from data.schema import PromptExample


STREAM_CONFIG_MAP = {
    'en': 'english',
    'yo': 'yoruba',
    'hi': 'hindi',
}

QUALITY_LANGUAGE_MAP = {
    'en': 'eng',
    'yo': 'yor',
    'hi': 'hin',
}


@dataclass(slots=True)
class AyaReplayPlan:
    baseline_language: str = 'en'
    shift_languages: tuple[str, ...] = ('yo', 'hi')
    baseline_examples: int = 24
    transition_examples: int = 12
    shift_examples: int = 24


def _clean_text(value: str) -> str:
    return ' '.join(str(value).split())


def _normalize_stream_record(record: dict, language: str, stage: str, index: int) -> PromptExample:
    return PromptExample(
        prompt_id=f'{stage}-{language}-{index}',
        stage=stage,
        language=language,
        prompt=_clean_text(record['inputs']),
        expected_output=_clean_text(record['targets']),
        topic='aya_stream',
        difficulty='unknown',
        token_count_hint=max(1, len(str(record['inputs']).split())),
        confidence_hint=0.5,
        embedding_projection_hint=0.0,
        metadata={
            'source_path': 'CohereLabs/aya_collection_language_split',
            'dataset_language': record.get('dataset_name', language),
        },
    )


def load_stream_language_examples(language: str, limit: int) -> list[PromptExample]:
    config_name = STREAM_CONFIG_MAP[language]
    source = DatasetSource(
        path='CohereLabs/aya_collection_language_split',
        name=config_name,
        split='train',
        streaming=True,
        languages=[language],
        text_field='inputs',
        target_field='targets',
    )
    dataset = load_hf_dataset(source)
    stage = 'baseline_en' if language == 'en' else f'shift_{language}'
    examples: list[PromptExample] = []
    for index, record in enumerate(islice(dataset, limit), start=1):
        examples.append(_normalize_stream_record(record, language, stage, index))
    return examples


def load_quality_examples(languages: Iterable[str], limit_per_language: int) -> list[PromptExample]:
    source = build_aya_quality_source()
    dataset = load_hf_dataset(source)
    requested = {QUALITY_LANGUAGE_MAP[language]: language for language in languages}
    counts = {language: 0 for language in requested.values()}
    examples: list[PromptExample] = []

    for record in dataset:
        dataset_language = record.get('language_code')
        if dataset_language not in requested:
            continue
        normalized_language = requested[dataset_language]
        if counts[normalized_language] >= limit_per_language:
            continue
        counts[normalized_language] += 1
        stage = 'baseline_en' if normalized_language == 'en' else f'shift_{normalized_language}'
        examples.append(
            PromptExample(
                prompt_id=f'quality-{normalized_language}-{counts[normalized_language]}',
                stage=stage,
                language=normalized_language,
                prompt=_clean_text(record['inputs']),
                expected_output=_clean_text(record['targets']),
                topic='aya_quality',
                difficulty=record.get('annotation_type', 'human_annotated'),
                token_count_hint=max(1, len(str(record['inputs']).split())),
                confidence_hint=0.5,
                embedding_projection_hint=0.0,
                metadata={
                    'source_path': 'CohereLabs/aya_dataset',
                    'language_name': record.get('language'),
                    'annotation_type': record.get('annotation_type'),
                },
            )
        )
        if all(count >= limit_per_language for count in counts.values()):
            break

    return examples


def load_eval_examples(languages: Iterable[str], limit_per_language: int) -> list[PromptExample]:
    source = build_aya_eval_source()
    dataset = load_hf_dataset(source)
    requested = {QUALITY_LANGUAGE_MAP[language]: language for language in languages}
    counts = {language: 0 for language in requested.values()}
    examples: list[PromptExample] = []

    for record in dataset:
        dataset_language = record.get('language')
        if dataset_language not in requested:
            continue
        normalized_language = requested[dataset_language]
        if counts[normalized_language] >= limit_per_language:
            continue
        counts[normalized_language] += 1
        stage = 'baseline_en' if normalized_language == 'en' else f'shift_{normalized_language}'
        examples.append(
            PromptExample(
                prompt_id=f'eval-{normalized_language}-{counts[normalized_language]}',
                stage=stage,
                language=normalized_language,
                prompt=_clean_text(record['inputs']),
                expected_output=_clean_text(record['targets']),
                topic='aya_eval',
                difficulty='evaluation',
                token_count_hint=max(1, len(str(record['inputs']).split())),
                confidence_hint=0.5,
                embedding_projection_hint=0.0,
                metadata={
                    'source_path': 'CohereLabs/aya_evaluation_suite',
                    'script': record.get('script'),
                },
            )
        )
        if all(count >= limit_per_language for count in counts.values()):
            break

    return examples


def build_replay_examples(plan: AyaReplayPlan) -> list[PromptExample]:
    baseline = load_stream_language_examples(plan.baseline_language, plan.baseline_examples)
    transition_limit = min(plan.transition_examples, len(baseline))
    transition: list[PromptExample] = []
    for index, example in enumerate(baseline[-transition_limit:], start=1):
        transition.append(
            PromptExample(
                prompt_id=f'transition-en-{index}',
                stage='transition_en',
                language=example.language,
                prompt=example.prompt,
                expected_output=example.expected_output,
                topic=example.topic,
                difficulty=example.difficulty,
                token_count_hint=example.token_count_hint,
                confidence_hint=example.confidence_hint,
                embedding_projection_hint=example.embedding_projection_hint,
                metadata={**example.metadata, 'transition': True},
            )
        )

    shifted: list[PromptExample] = []
    for language in plan.shift_languages:
        shifted.extend(load_stream_language_examples(language, plan.shift_examples))

    return baseline + transition + shifted
