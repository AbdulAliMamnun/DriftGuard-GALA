from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import cycle, islice
from typing import Iterable

import torch

from data.schema import PromptExample
from model.adapt import AdaptationPlan, build_adaptation_plan, canonical_layer_name
from model.config import ModelRuntimeConfig
from model.loader import RuntimeBundle


@dataclass(slots=True)
class AdaptationRunSummary:
    plan: AdaptationPlan
    training_loss: list[float]
    validation_loss: list[float]
    source_validation_loss: list[float]
    updated_parameter_count: int
    skipped_steps: int
    best_validation_loss: float | None
    best_source_validation_loss: float | None
    best_combined_validation_loss: float | None
    best_step: int | None


def _prompt_target_batch(
    bundle: RuntimeBundle,
    example: PromptExample,
    max_length: int,
    target_tokens: int,
):
    if bundle.tokenizer is None:
        raise RuntimeError('Tokenizer is not loaded')
    prompt = example.prompt.strip()
    target = example.expected_output.strip()
    prompt_text = f"Instruction:\n{prompt}\n\nResponse:\n"

    prompt_ids = bundle.tokenizer(prompt_text, add_special_tokens=False)['input_ids']
    target_ids = bundle.tokenizer(target, add_special_tokens=False)['input_ids']
    target_budget = max(8, min(target_tokens, max_length // 2))
    target_ids = target_ids[:target_budget]

    max_prompt_len = max_length - len(target_ids)
    if max_prompt_len <= 0:
        target_ids = target_ids[: max_length // 2]
        max_prompt_len = max_length - len(target_ids)
    prompt_ids = prompt_ids[:max_prompt_len]

    input_ids = prompt_ids + target_ids
    attention_mask = [1] * len(input_ids)
    labels = [-100] * len(prompt_ids) + target_ids

    return (
        torch.tensor([input_ids], dtype=torch.long),
        torch.tensor([attention_mask], dtype=torch.long),
        torch.tensor([labels], dtype=torch.long),
    )


def _named_lora_parameters(bundle: RuntimeBundle):
    for name, parameter in bundle.model.named_parameters():
        if 'lora_' in name:
            yield name, parameter


def _clone_trainable_state(bundle: RuntimeBundle) -> dict[str, torch.Tensor]:
    return {
        name: parameter.detach().clone()
        for name, parameter in bundle.model.named_parameters()
        if parameter.requires_grad
    }


def _restore_trainable_state(bundle: RuntimeBundle, state: dict[str, torch.Tensor]) -> None:
    named_params = dict(bundle.model.named_parameters())
    for name, value in state.items():
        if name in named_params:
            named_params[name].data.copy_(value)


def compute_layer_vectors(
    bundle: RuntimeBundle,
    examples: Iterable[PromptExample],
    config: ModelRuntimeConfig,
    max_examples: int = 8,
) -> dict[str, tuple[list[float], list[float]]]:
    if bundle.model is None:
        raise RuntimeError('Model is not loaded')

    model = bundle.model
    device = next(model.parameters()).device
    named_params = list(_named_lora_parameters(bundle))
    stats: dict[str, dict[str, float]] = defaultdict(lambda: {
        'param_norm': 0.0,
        'param_mean': 0.0,
        'grad_norm': 0.0,
        'grad_mean': 0.0,
    })

    for name, parameter in named_params:
        layer_name = canonical_layer_name(name)
        if layer_name is None:
            continue
        param_data = parameter.detach().float()
        stats[layer_name]['param_norm'] += float(param_data.norm().item())
        stats[layer_name]['param_mean'] += float(param_data.mean().item())

    if hasattr(model.config, 'use_cache'):
        model.config.use_cache = False
    model.train()

    for index, example in enumerate(examples):
        if index >= max_examples:
            break
        model.zero_grad(set_to_none=True)
        input_ids, attention_mask, labels = _prompt_target_batch(
            bundle,
            example,
            config.adaptation_max_length,
            config.adaptation_target_tokens,
        )
        outputs = model(
            input_ids=input_ids.to(device),
            attention_mask=attention_mask.to(device),
            labels=labels.to(device),
        )
        loss = outputs.loss
        if not torch.isfinite(loss):
            continue
        loss.backward()
        for name, parameter in named_params:
            if parameter.grad is None:
                continue
            layer_name = canonical_layer_name(name)
            if layer_name is None:
                continue
            grad = parameter.grad.detach().float()
            stats[layer_name]['grad_norm'] += float(grad.norm().item())
            stats[layer_name]['grad_mean'] += float(grad.mean().item())

    model.zero_grad(set_to_none=True)

    layer_vectors: dict[str, tuple[list[float], list[float]]] = {}
    for layer_name, values in stats.items():
        grad_norm = values['grad_norm']
        param_norm = values['param_norm']
        if grad_norm == 0.0:
            continue
        displacement_vector = [param_norm if param_norm > 0.0 else 1e-6, values['param_mean']]
        gradient_vector = [grad_norm, values['grad_mean']]
        layer_vectors[layer_name] = (displacement_vector, gradient_vector)
    return layer_vectors


def _set_trainable_layers(bundle: RuntimeBundle, selected_layers: set[str]) -> int:
    updated = 0
    for name, parameter in bundle.model.named_parameters():
        if 'lora_' not in name:
            parameter.requires_grad = False
            continue
        layer_name = canonical_layer_name(name)
        trainable = layer_name in selected_layers
        parameter.requires_grad = trainable
        if trainable:
            updated += parameter.numel()
    return updated


def _loss_for_example(
    model,
    device,
    bundle: RuntimeBundle,
    example: PromptExample,
    max_length: int,
    target_tokens: int,
) -> torch.Tensor:
    input_ids, attention_mask, labels = _prompt_target_batch(bundle, example, max_length, target_tokens)
    outputs = model(
        input_ids=input_ids.to(device),
        attention_mask=attention_mask.to(device),
        labels=labels.to(device),
    )
    return outputs.loss


@torch.inference_mode()
def evaluate_validation_loss(
    bundle: RuntimeBundle,
    examples: list[PromptExample],
    config: ModelRuntimeConfig,
) -> float | None:
    if not examples:
        return None
    model = bundle.model
    device = next(model.parameters()).device
    losses: list[float] = []
    was_training = model.training
    model.eval()
    for example in examples:
        loss = _loss_for_example(
            model,
            device,
            bundle,
            example,
            config.adaptation_max_length,
            config.adaptation_target_tokens,
        )
        if torch.isfinite(loss):
            losses.append(float(loss.detach().cpu().item()))
    if was_training:
        model.train()
    if not losses:
        return None
    return sum(losses) / len(losses)


def _build_schedule(
    primary_examples: list[PromptExample],
    total_steps: int,
    replay_examples: list[PromptExample] | None = None,
    replay_ratio: float = 0.0,
):
    if total_steps <= 0:
        return []
    if not primary_examples:
        raise ValueError('primary_examples must not be empty')

    replay_examples = list(replay_examples or [])
    if not replay_examples or replay_ratio <= 0.0:
        return [(example, False) for example in islice(cycle(primary_examples), total_steps)]

    replay_total = min(total_steps - 1, max(0, round(total_steps * replay_ratio)))
    primary_total = max(1, total_steps - replay_total)
    primary_iter = cycle(primary_examples)
    replay_iter = cycle(replay_examples)
    schedule = []
    replay_used = 0
    primary_used = 0

    for step in range(total_steps):
        target_replay_used = round((step + 1) * replay_total / total_steps)
        if replay_used < target_replay_used and replay_used < replay_total:
            schedule.append((next(replay_iter), True))
            replay_used += 1
        elif primary_used < primary_total:
            schedule.append((next(primary_iter), False))
            primary_used += 1
        else:
            schedule.append((next(replay_iter), True))
            replay_used += 1
    return schedule


def _run_schedule(
    bundle: RuntimeBundle,
    optimizer,
    schedule,
    config: ModelRuntimeConfig,
) -> tuple[list[float], int]:
    model = bundle.model
    device = next(model.parameters()).device
    losses: list[float] = []
    skipped_steps = 0

    model.train()
    for example, is_replay in schedule:
        optimizer.zero_grad(set_to_none=True)
        loss = _loss_for_example(
            model,
            device,
            bundle,
            example,
            config.adaptation_max_length,
            config.adaptation_target_tokens,
        )
        if is_replay:
            loss = loss * config.source_replay_loss_weight
        if not torch.isfinite(loss):
            skipped_steps += 1
            continue
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            [parameter for parameter in model.parameters() if parameter.requires_grad],
            config.adaptation_max_grad_norm,
        )
        if not torch.isfinite(grad_norm):
            optimizer.zero_grad(set_to_none=True)
            skipped_steps += 1
            continue
        optimizer.step()
        losses.append(float(loss.detach().cpu().item()))
    return losses, skipped_steps


def run_selective_adaptation(
    bundle: RuntimeBundle,
    examples: list[PromptExample],
    config: ModelRuntimeConfig,
    validation_examples: list[PromptExample] | None = None,
    source_validation_examples: list[PromptExample] | None = None,
    replay_examples: list[PromptExample] | None = None,
    warmup_examples: list[PromptExample] | None = None,
    max_examples_for_scoring: int | None = None,
) -> AdaptationRunSummary:
    if bundle.model is None:
        raise RuntimeError('Model is not loaded')
    if not examples:
        raise ValueError('No examples provided for adaptation')

    model = bundle.model
    if hasattr(model.config, 'use_cache'):
        model.config.use_cache = False

    layer_vectors = compute_layer_vectors(
        bundle,
        examples,
        config,
        max_examples=max_examples_for_scoring or config.scoring_max_examples,
    )
    if not layer_vectors:
        raise RuntimeError('No non-zero layer vectors were produced for adaptation scoring')

    plan = build_adaptation_plan(config, layer_vectors)
    selected_layers = {score.layer_name for score in plan.selected_layers}
    updated_parameter_count = _set_trainable_layers(bundle, selected_layers)
    if updated_parameter_count == 0:
        raise RuntimeError('No LoRA parameters were selected for adaptation')

    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=config.learning_rate,
        eps=1e-8,
    )

    all_losses: list[float] = []
    validation_history: list[float] = []
    source_validation_history: list[float] = []
    skipped_steps = 0
    best_validation_loss: float | None = None
    best_source_validation_loss: float | None = None
    best_combined_validation_loss: float | None = None
    best_step: int | None = None
    best_state: dict[str, torch.Tensor] | None = None

    if warmup_examples:
        warmup_schedule = _build_schedule(
            primary_examples=list(warmup_examples),
            total_steps=config.warmup_steps or len(warmup_examples),
            replay_examples=replay_examples,
            replay_ratio=min(config.source_replay_ratio, 0.5),
        )
        warmup_losses, warmup_skips = _run_schedule(bundle, optimizer, warmup_schedule, config)
        all_losses.extend(warmup_losses)
        skipped_steps += warmup_skips

    main_schedule = _build_schedule(
        primary_examples=list(examples),
        total_steps=config.steps_per_event,
        replay_examples=replay_examples,
        replay_ratio=config.source_replay_ratio,
    )

    model.train()
    for step, (example, is_replay) in enumerate(main_schedule):
        step_losses, step_skips = _run_schedule(bundle, optimizer, [(example, is_replay)], config)
        all_losses.extend(step_losses)
        skipped_steps += step_skips

        target_validation = evaluate_validation_loss(bundle, list(validation_examples or []), config)
        source_validation = evaluate_validation_loss(bundle, list(source_validation_examples or []), config)
        if target_validation is None and source_validation is None:
            continue

        validation_history.append(target_validation if target_validation is not None else float('nan'))
        source_validation_history.append(source_validation if source_validation is not None else float('nan'))
        combined_validation = (target_validation or 0.0) + config.source_validation_weight * (source_validation or 0.0)

        if best_combined_validation_loss is None or combined_validation < best_combined_validation_loss:
            best_combined_validation_loss = combined_validation
            best_validation_loss = target_validation
            best_source_validation_loss = source_validation
            best_step = step
            best_state = _clone_trainable_state(bundle)

    if best_state is not None:
        _restore_trainable_state(bundle, best_state)

    return AdaptationRunSummary(
        plan=plan,
        training_loss=all_losses,
        validation_loss=validation_history,
        source_validation_loss=source_validation_history,
        updated_parameter_count=updated_parameter_count,
        skipped_steps=skipped_steps,
        best_validation_loss=best_validation_loss,
        best_source_validation_loss=best_source_validation_loss,
        best_combined_validation_loss=best_combined_validation_loss,
        best_step=best_step,
    )
