from __future__ import annotations

import json

from data.aya import AyaReplayPlan, build_replay_examples, load_eval_examples
from eval.runner import evaluate_examples
from model.config import ModelRuntimeConfig
from model.gala_runtime import run_selective_adaptation
from model.loader import describe_runtime, load_qwen_runtime


def main() -> None:
    baseline_config = ModelRuntimeConfig()
    adaptive_config = ModelRuntimeConfig(
        steps_per_event=4,
        max_layers_to_update=2,
        learning_rate=1e-5,
        gradient_checkpointing=False,
        adaptation_max_length=192,
        adaptation_max_grad_norm=0.25,
    )

    eval_examples = load_eval_examples(['en', 'yo', 'hi'], limit_per_language=2)
    replay_examples = build_replay_examples(AyaReplayPlan())
    shifted_examples = [example for example in replay_examples if example.stage.startswith('shift_')]

    baseline_runtime = load_qwen_runtime(baseline_config, load_weights=True)
    baseline_summary = evaluate_examples(baseline_runtime, eval_examples, max_new_tokens=64)

    adaptive_runtime = load_qwen_runtime(adaptive_config, load_weights=True)
    adaptation = run_selective_adaptation(adaptive_runtime, shifted_examples[:8], adaptive_config)
    adaptive_summary = evaluate_examples(adaptive_runtime, eval_examples, max_new_tokens=64)

    report = {
        'runtime': describe_runtime(adaptive_runtime),
        'adaptation_plan': {
            'selected_layers': [
                {'layer_name': layer.layer_name, 'alignment': round(layer.alignment, 4)}
                for layer in adaptation.plan.selected_layers
            ],
            'updated_parameter_count': adaptation.updated_parameter_count,
            'training_loss': [round(loss, 4) for loss in adaptation.training_loss],
            'skipped_steps': adaptation.skipped_steps,
        },
        'baseline': {
            'overall_exact_match': round(baseline_summary.overall_exact_match, 4),
            'overall_token_f1': round(baseline_summary.overall_token_f1, 4),
            'overall_latency_ms': round(baseline_summary.overall_latency_ms, 2),
            'by_language': [
                {
                    'language': item.language,
                    'exact_match': round(item.exact_match, 4),
                    'token_f1': round(item.token_f1, 4),
                    'latency_ms': round(item.latency_ms, 2),
                }
                for item in baseline_summary.by_language
            ],
        },
        'adaptive': {
            'overall_exact_match': round(adaptive_summary.overall_exact_match, 4),
            'overall_token_f1': round(adaptive_summary.overall_token_f1, 4),
            'overall_latency_ms': round(adaptive_summary.overall_latency_ms, 2),
            'by_language': [
                {
                    'language': item.language,
                    'exact_match': round(item.exact_match, 4),
                    'token_f1': round(item.token_f1, 4),
                    'latency_ms': round(item.latency_ms, 2),
                }
                for item in adaptive_summary.by_language
            ],
        },
        'delta': {
            'overall_exact_match': round(adaptive_summary.overall_exact_match - baseline_summary.overall_exact_match, 4),
            'overall_token_f1': round(adaptive_summary.overall_token_f1 - baseline_summary.overall_token_f1, 4),
        },
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
