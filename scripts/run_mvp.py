from __future__ import annotations

import json
from pathlib import Path

from data.dataset import load_prompt_examples
from eval.runner import summarize_mvp_outcome
from model.adapt import build_adaptation_plan, describe_plan
from model.config import ModelRuntimeConfig
from model.loader import describe_runtime, load_qwen_runtime
from streaming.pipeline import DriftPipeline, PipelineConfig
from streaming.replay import build_stream_from_examples


DATASET_PATH = Path('/workspace/DriftGuard-GALA/data/aya_multilingual_shift.jsonl')
REPLAY_REPEATS = 12


def fake_layer_vectors() -> dict[str, tuple[list[float], list[float]]]:
    return {
        'layers.10': ([0.12, 0.08, -0.03], [0.10, 0.04, -0.01]),
        'layers.11': ([0.02, 0.01, -0.02], [0.01, 0.00, -0.01]),
        'layers.12': ([0.22, 0.14, -0.06], [0.19, 0.10, -0.05]),
        'layers.13': ([0.18, -0.03, 0.02], [0.16, -0.01, 0.00]),
        'layers.14': ([0.05, 0.01, 0.01], [0.02, 0.01, 0.00]),
        'layers.15': ([0.16, 0.10, -0.04], [0.12, 0.09, -0.04]),
        'layers.16': ([0.09, -0.05, 0.07], [0.08, -0.03, 0.06]),
    }


def main() -> None:
    examples = load_prompt_examples(DATASET_PATH)
    events = build_stream_from_examples(examples, repeat=REPLAY_REPEATS)
    pipeline = DriftPipeline(PipelineConfig(active_window_size=8))
    baseline, triggers = pipeline.run(events)

    runtime_bundle = load_qwen_runtime(ModelRuntimeConfig(), load_weights=False)
    adaptation_plan = build_adaptation_plan(ModelRuntimeConfig(), fake_layer_vectors())
    summary = summarize_mvp_outcome()
    report = {
        'dataset_path': str(DATASET_PATH),
        'dataset_examples': len(examples),
        'replayed_events': len(events),
        'baseline_sample_count': baseline.sample_count,
        'runtime_plan': describe_runtime(runtime_bundle),
        'adaptation_triggers': [
            {
                'window_index': trigger.window_index,
                'severity': trigger.drift.severity,
                'total_psi': round(trigger.drift.total_psi, 4),
                'feature_psi': {name: round(value, 4) for name, value in trigger.drift.feature_psi.items()},
                'reason': trigger.reason,
            }
            for trigger in triggers
        ],
        'adaptation_plan': describe_plan(adaptation_plan),
        'evaluation_preview': {
            'shifted_exact_match_gain': round(summary.shifted_exact_match.improvement, 4),
            'source_retention_delta': round(summary.source_retention.improvement, 4),
        },
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
