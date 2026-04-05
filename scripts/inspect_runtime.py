from __future__ import annotations

import json

from model.config import ModelRuntimeConfig
from model.loader import describe_runtime, load_qwen_runtime


def main() -> None:
    bundle = load_qwen_runtime(ModelRuntimeConfig(), load_weights=False)
    print(json.dumps(describe_runtime(bundle), indent=2))


if __name__ == '__main__':
    main()
