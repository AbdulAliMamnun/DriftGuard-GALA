from __future__ import annotations

import json
from pathlib import Path

from data.dataset import load_prompt_examples


def main() -> None:
    dataset_path = Path('/workspace/DriftGuard-GALA/data/aya_multilingual_shift.jsonl')
    examples = load_prompt_examples(dataset_path)
    report = {
        'dataset_path': str(dataset_path),
        'example_count': len(examples),
        'languages': sorted({example.language for example in examples}),
        'stages': sorted({example.stage for example in examples}),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
