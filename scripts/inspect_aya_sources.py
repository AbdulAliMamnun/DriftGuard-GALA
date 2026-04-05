from __future__ import annotations

import json

from data.huggingface import (
    build_aya_eval_source,
    build_aya_quality_source,
    build_aya_stream_source,
    source_to_dict,
)


def main() -> None:
    report = {
        'stream_source': source_to_dict(build_aya_stream_source()),
        'quality_source': source_to_dict(build_aya_quality_source()),
        'eval_source': source_to_dict(build_aya_eval_source()),
    }
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
