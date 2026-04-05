from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable
import math


@dataclass(slots=True)
class LayerScore:
    layer_name: str
    alignment: float
    selected: bool


def cosine_alignment(parameter_displacement: Iterable[float], gradient: Iterable[float]) -> float:
    displacement = list(parameter_displacement)
    grad = list(gradient)
    numerator = sum(a * b for a, b in zip(displacement, grad, strict=False))
    displacement_norm = math.sqrt(sum(a * a for a in displacement))
    gradient_norm = math.sqrt(sum(b * b for b in grad))
    if displacement_norm == 0.0 or gradient_norm == 0.0:
        return 0.0
    return numerator / (displacement_norm * gradient_norm)


def select_top_aligned_layers(
    layer_vectors: dict[str, tuple[list[float], list[float]]],
    max_layers: int,
) -> list[LayerScore]:
    scores = [
        LayerScore(
            layer_name=layer_name,
            alignment=cosine_alignment(displacement, gradient),
            selected=False,
        )
        for layer_name, (displacement, gradient) in layer_vectors.items()
    ]
    top_names = {
        score.layer_name
        for score in sorted(scores, key=lambda item: item.alignment, reverse=True)[:max_layers]
    }
    return [
        LayerScore(
            layer_name=score.layer_name,
            alignment=score.alignment,
            selected=score.layer_name in top_names,
        )
        for score in scores
    ]
