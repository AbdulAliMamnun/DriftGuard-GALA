from __future__ import annotations

import argparse
import gc
import json

import torch

from data.aya import AyaReplayPlan, build_replay_examples, load_eval_examples, load_quality_examples
from eval.runner import evaluate_examples
from model.gala_runtime import run_selective_adaptation
from model.loader import load_qwen_runtime
from suite_configs import get_method_configs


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


def cleanup_runtime(runtime) -> None:
    del runtime
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--baseline', action='store_true')
    parser.add_argument('--language', choices=['hi', 'yo'])
    parser.add_argument('--method')
    args = parser.parse_args()

    eval_examples = load_eval_examples(['en', 'yo', 'hi'], limit_per_language=2)

    if args.baseline:
        from model.config import ModelRuntimeConfig
        runtime = load_qwen_runtime(ModelRuntimeConfig(experiment_name='baseline'), load_weights=True)
        summary = evaluate_examples(runtime, eval_examples, max_new_tokens=64)
        cleanup_runtime(runtime)
        print(json.dumps({'baseline': to_summary(summary)}, ensure_ascii=False))
        return

    if not args.language or not args.method:
        raise SystemExit('language and method are required unless --baseline is used')

    methods = get_method_configs()
    if args.method not in methods:
        raise SystemExit(f'Unknown method: {args.method}')
    description, config = methods[args.method]

    replay_examples = build_replay_examples(AyaReplayPlan())
    quality_examples = load_quality_examples(['en', 'yo', 'hi'], limit_per_language=12)
    shifted_examples = [example for example in replay_examples if example.stage.startswith('shift_')]
    source_replay_examples = [example for example in replay_examples if example.language == 'en']
    source_quality_examples = [example for example in quality_examples if example.language == 'en']
    language_shift_examples = [example for example in shifted_examples if example.language == args.language]
    language_quality_examples = [example for example in quality_examples if example.language == args.language]

    target_train = language_shift_examples[:-2]
    target_validation = language_shift_examples[-2:]
    source_validation = source_quality_examples[-2:]
    source_replay = source_quality_examples[:-2] or source_replay_examples[:8]
    warmup_target = language_quality_examples[:8]

    runtime = load_qwen_runtime(config, load_weights=True)
    adaptation = run_selective_adaptation(
        runtime,
        target_train,
        config,
        validation_examples=target_validation,
        source_validation_examples=source_validation,
        replay_examples=source_replay if config.source_replay_ratio > 0 else None,
        warmup_examples=warmup_target if config.warmup_steps > 0 else None,
        max_examples_for_scoring=min(config.scoring_max_examples, len(target_train)),
    )
    adaptive_summary = evaluate_examples(runtime, eval_examples, max_new_tokens=64)
    adaptive = to_summary(adaptive_summary)
    cleanup_runtime(runtime)

    print(json.dumps({
        'target_language': args.language,
        'method': args.method,
        'description': description,
        'config': {
            'target_modules': config.target_modules,
            'lora_rank': config.lora_rank,
            'lora_alpha': config.lora_alpha,
            'steps_per_event': config.steps_per_event,
            'warmup_steps': config.warmup_steps,
            'learning_rate': config.learning_rate,
            'max_layers_to_update': config.max_layers_to_update,
            'source_replay_ratio': config.source_replay_ratio,
            'source_validation_weight': config.source_validation_weight,
            'select_all_layers': config.select_all_layers,
        },
        'adaptation_plan': {
            'strategy': adaptation.plan.strategy,
            'selected_layers': [
                {'layer_name': layer.layer_name, 'alignment': round(layer.alignment, 4)}
                for layer in adaptation.plan.selected_layers
            ],
            'updated_parameter_count': adaptation.updated_parameter_count,
            'training_loss': [round(loss, 4) for loss in adaptation.training_loss],
            'validation_loss': [round(loss, 4) for loss in adaptation.validation_loss if loss == loss],
            'source_validation_loss': [round(loss, 4) for loss in adaptation.source_validation_loss if loss == loss],
            'best_validation_loss': round(adaptation.best_validation_loss, 4) if adaptation.best_validation_loss is not None else None,
            'best_source_validation_loss': round(adaptation.best_source_validation_loss, 4) if adaptation.best_source_validation_loss is not None else None,
            'best_combined_validation_loss': round(adaptation.best_combined_validation_loss, 4) if adaptation.best_combined_validation_loss is not None else None,
            'best_step': adaptation.best_step,
            'skipped_steps': adaptation.skipped_steps,
        },
        'adaptive': adaptive,
    }, ensure_ascii=False))


if __name__ == '__main__':
    main()
