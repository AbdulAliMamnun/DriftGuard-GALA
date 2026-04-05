from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from suite_configs import get_method_configs


ROOT = Path('/workspace/DriftGuard-GALA')
RESULTS_PATH = ROOT / 'docs' / 'latest_results.json'


def run_json(args: list[str]) -> dict:
    env = os.environ.copy()
    env['PYTHONPATH'] = str(ROOT)
    completed = subprocess.run(
        [sys.executable, *args],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    stdout = completed.stdout.strip().splitlines()[-1]
    return json.loads(stdout)


def language_metric(summary_dict, language: str, metric: str) -> float:
    for item in summary_dict['by_language']:
        if item['language'] == language:
            return item[metric]
    raise KeyError(language)


def main() -> None:
    baseline = run_json([str(ROOT / 'scripts' / 'run_single_experiment.py'), '--baseline'])['baseline']
    experiments = []

    for language in ['hi', 'yo']:
        for method in get_method_configs().keys():
            result = run_json([
                str(ROOT / 'scripts' / 'run_single_experiment.py'),
                '--language', language,
                '--method', method,
            ])
            target_delta = round(
                language_metric(result['adaptive'], language, 'token_f1') - language_metric(baseline, language, 'token_f1'),
                4,
            )
            overall_delta = round(result['adaptive']['overall_token_f1'] - baseline['overall_token_f1'], 4)
            result['delta'] = {
                'overall_exact_match': round(result['adaptive']['overall_exact_match'] - baseline['overall_exact_match'], 4),
                'overall_token_f1': overall_delta,
                f'{language}_token_f1': target_delta,
            }
            result['score'] = {
                'target_delta': target_delta,
                'overall_delta': overall_delta,
            }
            experiments.append(result)

    best_by_language = {}
    for language in ['hi', 'yo']:
        candidates = [item for item in experiments if item['target_language'] == language]
        best = sorted(candidates, key=lambda item: (item['score']['target_delta'], item['score']['overall_delta']), reverse=True)[0]
        best_by_language[language] = {
            'method': best['method'],
            'target_delta': best['score']['target_delta'],
            'overall_delta': best['score']['overall_delta'],
        }
        for candidate in candidates:
            candidate['selected_for_demo'] = candidate['method'] == best['method']

    report = {
        'baseline': baseline,
        'suite': {
            'eval_examples_per_language': 2,
            'languages': ['en', 'hi', 'yo'],
            'methods': list(get_method_configs().keys()),
            'best_by_language': best_by_language,
        },
        'experiments': experiments,
    }
    RESULTS_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
