from __future__ import annotations

import gc
import json
from pathlib import Path

import torch

from data.aya import AyaReplayPlan, build_replay_examples, load_eval_examples
from eval.runner import evaluate_examples
from model.config import ModelRuntimeConfig
from model.gala_runtime import run_selective_adaptation
from model.loader import describe_runtime, load_qwen_runtime


RESULTS_PATH = Path('/workspace/DriftGuard-GALA/docs/latest_results.json')


def to_summary(summary):
    return {
        'overall_exact_match': round(summary.overall_exact_match, 4),
        'overall_token_f1': round(summary.overall_token_f1, 4),
        'overall_latency_ms': round(summary.overall_latency_ms, 2),
        'by_language': [
            {
                'language': item.language,
                'example_count': item.example_count,
                'exact_match': round(item.exact_match, 4),
                'token_f1': round(item.token_f1, 4),
                'latency_ms': round(item.latency_ms, 2),
            }
            for item in summary.by_language
        ],
    }


def language_metric(summary_dict, language: str, metric: str) -> float:
    for item in summary_dict['by_language']:
        if item['language'] == language:
            return item[metric]
    raise KeyError(language)


def main() -> None:
    baseline_config = ModelRuntimeConfig()
    adaptive_config = ModelRuntimeConfig(
        steps_per_event=4,
        max_layers_to_update=2,
        learning_rate=1e-5,
        gradient_checkpointing=False,
        adaptation_max_length=192,
        adaptation_max_grad_norm=0.25,
        adaptation_target_tokens=48,
    )

    eval_examples = load_eval_examples(['en', 'yo', 'hi'], limit_per_language=2)
    replay_examples = build_replay_examples(AyaReplayPlan())
    shifted_examples = [example for example in replay_examples if example.stage.startswith('shift_')]

    baseline_runtime = load_qwen_runtime(baseline_config, load_weights=True)
    baseline_summary = evaluate_examples(baseline_runtime, eval_examples, max_new_tokens=64)
    baseline = to_summary(baseline_summary)
    del baseline_runtime
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    experiment_runs = []
    for language in ['hi', 'yo']:
        language_shift = [example for example in shifted_examples if example.language == language]
        train_examples = language_shift[:-2]
        validation_examples = language_shift[-2:]

        runtime = load_qwen_runtime(adaptive_config, load_weights=True)
        adaptation = run_selective_adaptation(
            runtime,
            train_examples,
            adaptive_config,
            validation_examples=validation_examples,
            max_examples_for_scoring=min(6, len(train_examples)),
        )
        adaptive_summary = evaluate_examples(runtime, eval_examples, max_new_tokens=64)
        adaptive = to_summary(adaptive_summary)

        experiment_runs.append({
            'target_language': language,
            'runtime': describe_runtime(runtime),
            'adaptation_plan': {
                'selected_layers': [
                    {'layer_name': layer.layer_name, 'alignment': round(layer.alignment, 4)}
                    for layer in adaptation.plan.selected_layers
                ],
                'updated_parameter_count': adaptation.updated_parameter_count,
                'training_loss': [round(loss, 4) for loss in adaptation.training_loss],
                'validation_loss': [round(loss, 4) for loss in adaptation.validation_loss],
                'best_validation_loss': round(adaptation.best_validation_loss, 4) if adaptation.best_validation_loss is not None else None,
                'best_step': adaptation.best_step,
                'skipped_steps': adaptation.skipped_steps,
            },
            'adaptive': adaptive,
            'delta': {
                'overall_exact_match': round(adaptive['overall_exact_match'] - baseline['overall_exact_match'], 4),
                'overall_token_f1': round(adaptive['overall_token_f1'] - baseline['overall_token_f1'], 4),
                f'{language}_token_f1': round(language_metric(adaptive, language, 'token_f1') - language_metric(baseline, language, 'token_f1'), 4),
            },
        })

        del runtime
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    report = {
        'baseline': baseline,
        'experiments': experiment_runs,
    }
    RESULTS_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
