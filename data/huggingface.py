from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class DatasetSource:
    path: str
    name: str | None = None
    split: str = 'train'
    streaming: bool = True
    languages: list[str] = field(default_factory=list)
    text_field: str = 'inputs'
    target_field: str = 'targets'


def build_aya_stream_source(languages: list[str] | None = None) -> DatasetSource:
    return DatasetSource(
        path='CohereLabs/aya_collection_language_split',
        split='train',
        streaming=True,
        languages=languages or ['en', 'yo', 'hi'],
        text_field='inputs',
        target_field='targets',
    )


def build_aya_quality_source(languages: list[str] | None = None) -> DatasetSource:
    return DatasetSource(
        path='CohereLabs/aya_dataset',
        name='default',
        split='train',
        streaming=False,
        languages=languages or ['eng', 'yor', 'hin'],
        text_field='inputs',
        target_field='targets',
    )


def build_aya_eval_source(
    languages: list[str] | None = None,
    config_name: str = 'dolly_machine_translated',
) -> DatasetSource:
    return DatasetSource(
        path='CohereLabs/aya_evaluation_suite',
        name=config_name,
        split='test',
        streaming=False,
        languages=languages or ['eng', 'yor', 'hin'],
        text_field='inputs',
        target_field='targets',
    )


def source_to_dict(source: DatasetSource) -> dict[str, Any]:
    return asdict(source)


def load_hf_dataset(source: DatasetSource):
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError('datasets is not installed, cannot load Hugging Face datasets') from exc

    kwargs: dict[str, Any] = {'split': source.split, 'streaming': source.streaming}
    if source.name:
        return load_dataset(source.path, source.name, **kwargs)
    return load_dataset(source.path, **kwargs)
