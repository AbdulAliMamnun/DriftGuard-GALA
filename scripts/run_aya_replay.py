from __future__ import annotations

import json

from data.aya import AyaReplayPlan, build_replay_examples
from model.features import derive_features_batch
from model.loader import describe_runtime, load_qwen_runtime
from model.config import ModelRuntimeConfig
from streaming.pipeline import DriftPipeline, PipelineConfig
from streaming.replay import build_stream_from_examples


def main() -> None:
    examples = build_replay_examples(AyaReplayPlan())
    runtime = load_qwen_runtime(ModelRuntimeConfig(), load_weights=True)
    derived = derive_features_batch(runtime, [example.prompt for example in examples])

    for example, features in zip(examples, derived, strict=False):
        example.token_count_hint = features.token_count
        example.confidence_hint = features.confidence
        example.embedding_projection_hint = features.embedding_projection

    events = build_stream_from_examples(examples, repeat=1)
    baseline, triggers = DriftPipeline(PipelineConfig(active_window_size=8)).run(events)
    report = {
        'runtime': describe_runtime(runtime),
        'example_count': len(examples),
        'baseline_sample_count': baseline.sample_count,
        'trigger_count': len(triggers),
        'triggers': [
            {
                'window_index': trigger.window_index,
                'severity': trigger.drift.severity,
                'total_psi': round(trigger.drift.total_psi, 4),
                'reason': trigger.reason,
            }
            for trigger in triggers
        ],
        'feature_preview': [
            {
                'prompt_id': example.prompt_id,
                'language': example.language,
                'token_count': example.token_count_hint,
                'confidence': example.confidence_hint,
                'embedding_projection': example.embedding_projection_hint,
            }
            for example in examples[:5]
        ],
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
