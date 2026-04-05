from __future__ import annotations

from dataclasses import dataclass
from statistics import mean
import time

from data.schema import PromptExample
from eval.metrics import exact_match, token_f1
from model.generate import generate_text
from model.loader import RuntimeBundle


@dataclass(slots=True)
class ExampleResult:
    prompt_id: str
    language: str
    prompt: str
    reference: str
    prediction: str
    exact_match: float
    token_f1: float
    latency_ms: float


@dataclass(slots=True)
class LanguageSummary:
    language: str
    example_count: int
    exact_match: float
    token_f1: float
    latency_ms: float


@dataclass(slots=True)
class BaselineEvaluationSummary:
    overall_exact_match: float
    overall_token_f1: float
    overall_latency_ms: float
    by_language: list[LanguageSummary]
    examples: list[ExampleResult]


def evaluate_examples(
    bundle: RuntimeBundle,
    examples: list[PromptExample],
    max_new_tokens: int = 96,
) -> BaselineEvaluationSummary:
    results: list[ExampleResult] = []

    for example in examples:
        start = time.perf_counter()
        prediction = generate_text(bundle, example.prompt, max_new_tokens=max_new_tokens)
        latency_ms = (time.perf_counter() - start) * 1000.0
        results.append(
            ExampleResult(
                prompt_id=example.prompt_id,
                language=example.language,
                prompt=example.prompt,
                reference=example.expected_output,
                prediction=prediction,
                exact_match=exact_match(example.expected_output, prediction),
                token_f1=token_f1(example.expected_output, prediction),
                latency_ms=latency_ms,
            )
        )

    language_summaries: list[LanguageSummary] = []
    for language in sorted({result.language for result in results}):
        subset = [result for result in results if result.language == language]
        language_summaries.append(
            LanguageSummary(
                language=language,
                example_count=len(subset),
                exact_match=mean(result.exact_match for result in subset),
                token_f1=mean(result.token_f1 for result in subset),
                latency_ms=mean(result.latency_ms for result in subset),
            )
        )

    return BaselineEvaluationSummary(
        overall_exact_match=mean(result.exact_match for result in results),
        overall_token_f1=mean(result.token_f1 for result in results),
        overall_latency_ms=mean(result.latency_ms for result in results),
        by_language=language_summaries,
        examples=results,
    )
