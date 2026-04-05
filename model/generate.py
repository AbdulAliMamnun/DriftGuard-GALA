from __future__ import annotations

from typing import Any

import torch

from model.loader import RuntimeBundle


@torch.inference_mode()
def generate_text(
    bundle: RuntimeBundle,
    prompt: str,
    max_new_tokens: int = 96,
    temperature: float = 0.0,
) -> str:
    if bundle.tokenizer is None or bundle.model is None:
        raise RuntimeError('RuntimeBundle does not have loaded weights for generation')

    encoded = bundle.tokenizer(prompt, return_tensors='pt', truncation=True, max_length=512)
    model_device = next(bundle.model.parameters()).device
    encoded = {key: value.to(model_device) for key, value in encoded.items()}

    generation_kwargs: dict[str, Any] = {
        'max_new_tokens': max_new_tokens,
        'pad_token_id': bundle.tokenizer.pad_token_id,
        'eos_token_id': bundle.tokenizer.eos_token_id,
    }
    if temperature <= 0.0:
        generation_kwargs['do_sample'] = False
    else:
        generation_kwargs['do_sample'] = True
        generation_kwargs['temperature'] = temperature

    outputs = bundle.model.generate(**encoded, **generation_kwargs)
    generated = outputs[0][encoded['input_ids'].shape[-1]:]
    return bundle.tokenizer.decode(generated, skip_special_tokens=True).strip()
