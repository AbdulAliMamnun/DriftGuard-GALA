from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import re

from .config import ModelRuntimeConfig
from .gala import LayerScore, cosine_alignment, select_top_aligned_layers


_LAYER_RE = re.compile(r'layers\.(\d+)')


@dataclass(slots=True)
class AdaptationPlan:
    model_name: str
    quantization: str
    strategy: str
    target_modules: list[str]
    selected_layers: list[LayerScore]
    learning_rate: float
    steps: int


def canonical_layer_name(parameter_name: str) -> str | None:
    match = _LAYER_RE.search(parameter_name)
    if not match:
        return None
    return f'layers.{match.group(1)}'


def build_adaptation_plan(
    config: ModelRuntimeConfig,
    layer_vectors: dict[str, tuple[list[float], list[float]]],
) -> AdaptationPlan:
    if config.select_all_layers:
        scores = [
            LayerScore(
                layer_name=layer_name,
                alignment=cosine_alignment(displacement, gradient),
                selected=True,
            )
            for layer_name, (displacement, gradient) in sorted(layer_vectors.items())
        ]
        strategy = 'lora_full_adapter'
    else:
        scores = select_top_aligned_layers(layer_vectors, max_layers=config.max_layers_to_update)
        strategy = 'lora_gala'
    return AdaptationPlan(
        model_name=config.model_name,
        quantization=config.quantization,
        strategy=strategy,
        target_modules=config.target_modules,
        selected_layers=[score for score in scores if score.selected],
        learning_rate=config.learning_rate,
        steps=config.steps_per_event,
    )


def describe_plan(plan: AdaptationPlan) -> dict[str, Any]:
    return {
        'model_name': plan.model_name,
        'quantization': plan.quantization,
        'strategy': plan.strategy,
        'target_modules': plan.target_modules,
        'selected_layers': [
            {'layer_name': score.layer_name, 'alignment': round(score.alignment, 4)}
            for score in plan.selected_layers
        ],
        'learning_rate': plan.learning_rate,
        'steps': plan.steps,
    }
