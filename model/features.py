from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch

from model.loader import RuntimeBundle


@dataclass(slots=True)
class DerivedFeatures:
    token_count: int
    confidence: float
    embedding_projection: float


@torch.inference_mode()
def derive_features(bundle: RuntimeBundle, prompt: str) -> DerivedFeatures:
    if bundle.tokenizer is None or bundle.model is None:
        raise RuntimeError('RuntimeBundle does not have loaded weights for feature derivation')

    encoded = bundle.tokenizer(prompt, return_tensors='pt', truncation=True, max_length=512)
    model_device = next(bundle.model.parameters()).device
    encoded = {key: value.to(model_device) for key, value in encoded.items()}

    outputs = bundle.model(**encoded, output_hidden_states=True)
    logits = outputs.logits[:, :-1, :]
    labels = encoded['input_ids'][:, 1:]
    probabilities = torch.softmax(logits, dim=-1)
    token_confidence = probabilities.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    mean_confidence = float(token_confidence.mean().item()) if token_confidence.numel() else 0.0

    last_hidden = outputs.hidden_states[-1]
    pooled = last_hidden.mean(dim=1)
    projection = float(pooled[..., : min(16, pooled.shape[-1])].mean().item())

    return DerivedFeatures(
        token_count=int(encoded['input_ids'].shape[-1]),
        confidence=round(mean_confidence, 6),
        embedding_projection=round(projection, 6),
    )


def derive_features_batch(bundle: RuntimeBundle, prompts: Iterable[str]) -> list[DerivedFeatures]:
    return [derive_features(bundle, prompt) for prompt in prompts]
