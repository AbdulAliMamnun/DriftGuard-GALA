from __future__ import annotations

import json

from data.aya import AyaReplayPlan, build_replay_examples


def main() -> None:
    examples = build_replay_examples(AyaReplayPlan())
    report = {
        'example_count': len(examples),
        'stage_counts': {},
        'languages': sorted({example.language for example in examples}),
        'first_example': {
            'prompt_id': examples[0].prompt_id,
            'stage': examples[0].stage,
            'language': examples[0].language,
            'prompt_preview': examples[0].prompt[:120],
        } if examples else None,
    }
    for example in examples:
        report['stage_counts'][example.stage] = report['stage_counts'].get(example.stage, 0) + 1
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
