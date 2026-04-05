from __future__ import annotations

import json

from model.config import ModelRuntimeConfig
from model.loader import describe_runtime, load_qwen_runtime


def main() -> None:
    bundle = load_qwen_runtime(ModelRuntimeConfig(), load_weights=True)
    report = describe_runtime(bundle)
    report['model_class'] = bundle.model.__class__.__name__
    report['tokenizer_class'] = bundle.tokenizer.__class__.__name__
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
