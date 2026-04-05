from __future__ import annotations

import json

from data.aya import load_eval_examples
from model.config import ModelRuntimeConfig
from model.loader import describe_runtime, load_qwen_runtime
from eval.runner import evaluate_examples


def main() -> None:
    examples = load_eval_examples(['en', 'yo', 'hi'], limit_per_language=2)
    runtime = load_qwen_runtime(ModelRuntimeConfig(), load_weights=True)
    summary = evaluate_examples(runtime, examples, max_new_tokens=64)
    report = {
        'runtime': describe_runtime(runtime),
        'example_count': len(examples),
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
        'examples': [
            {
                'prompt_id': item.prompt_id,
                'language': item.language,
                'exact_match': item.exact_match,
                'token_f1': round(item.token_f1, 4),
                'latency_ms': round(item.latency_ms, 2),
                'prediction_preview': item.prediction[:160],
                'reference_preview': item.reference[:160],
            }
            for item in summary.examples
        ],
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
