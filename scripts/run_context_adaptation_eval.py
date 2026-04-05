from __future__ import annotations

import json
import time
from statistics import mean

from data.aya import load_eval_examples, load_quality_examples
from eval.metrics import exact_match, normalize_text, token_f1
from model.generate import generate_text
from model.loader import load_qwen_runtime
from model.config import ModelRuntimeConfig


def overlap_score(a: str, b: str) -> int:
    a_tokens = set(normalize_text(a).split())
    b_tokens = set(normalize_text(b).split())
    return len(a_tokens & b_tokens)


def build_retrieval_prompt(prompt: str, supports: list[tuple[str, str]]) -> str:
    parts = [
        'You are answering with help from in-context examples in the same language.',
    ]
    for idx, (support_prompt, support_response) in enumerate(supports, start=1):
        parts.append(f'Example {idx} Instruction:\n{support_prompt}\n\nExample {idx} Response:\n{support_response}')
    parts.append(f'Instruction:\n{prompt}\n\nResponse:\n')
    return '\n\n'.join(parts)


def pick_supports(prompt: str, candidates, k: int = 2):
    ranked = sorted(candidates, key=lambda item: overlap_score(prompt, item.prompt), reverse=True)
    return [(item.prompt, item.expected_output) for item in ranked[:k]]


def summarize(results):
    by_language = []
    for language in sorted({item['language'] for item in results}):
        subset = [item for item in results if item['language'] == language]
        by_language.append({
            'language': language,
            'example_count': len(subset),
            'exact_match': round(mean(item['exact_match'] for item in subset), 4),
            'token_f1': round(mean(item['token_f1'] for item in subset), 4),
            'latency_ms': round(mean(item['latency_ms'] for item in subset), 2),
        })
    return {
        'overall_exact_match': round(mean(item['exact_match'] for item in results), 4),
        'overall_token_f1': round(mean(item['token_f1'] for item in results), 4),
        'overall_latency_ms': round(mean(item['latency_ms'] for item in results), 2),
        'by_language': by_language,
    }


def main() -> None:
    runtime = load_qwen_runtime(ModelRuntimeConfig(experiment_name='retrieval_context', gradient_checkpointing=False), load_weights=True)
    eval_examples = load_eval_examples(['en', 'hi', 'yo'], limit_per_language=2)
    quality_examples = load_quality_examples(['en', 'hi', 'yo'], limit_per_language=12)

    pools = {
        language: [item for item in quality_examples if item.language == language]
        for language in ['en', 'hi', 'yo']
    }

    baseline_results = []
    retrieval_results = []
    selective_results = []

    for example in eval_examples:
        start = time.perf_counter()
        baseline_prediction = generate_text(runtime, example.prompt, max_new_tokens=64)
        baseline_latency = (time.perf_counter() - start) * 1000.0
        baseline_results.append({
            'language': example.language,
            'exact_match': exact_match(example.expected_output, baseline_prediction),
            'token_f1': token_f1(example.expected_output, baseline_prediction),
            'latency_ms': baseline_latency,
        })

        supports = pick_supports(example.prompt, pools[example.language], k=2)
        retrieval_prompt = build_retrieval_prompt(example.prompt, supports)
        start = time.perf_counter()
        retrieval_prediction = generate_text(runtime, retrieval_prompt, max_new_tokens=64)
        retrieval_latency = (time.perf_counter() - start) * 1000.0
        retrieval_results.append({
            'language': example.language,
            'exact_match': exact_match(example.expected_output, retrieval_prediction),
            'token_f1': token_f1(example.expected_output, retrieval_prediction),
            'latency_ms': retrieval_latency,
        })

        selective_prediction = baseline_prediction if example.language == 'en' else retrieval_prediction
        selective_latency = baseline_latency if example.language == 'en' else retrieval_latency
        selective_results.append({
            'language': example.language,
            'exact_match': exact_match(example.expected_output, selective_prediction),
            'token_f1': token_f1(example.expected_output, selective_prediction),
            'latency_ms': selective_latency,
        })

    print(json.dumps({
        'baseline': summarize(baseline_results),
        'retrieval_adaptive': summarize(retrieval_results),
        'selective_retrieval_adaptive': summarize(selective_results),
    }, ensure_ascii=False))


if __name__ == '__main__':
    main()
