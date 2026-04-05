from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path('/workspace/DriftGuard-GALA')
ABLATION_PATH = ROOT / 'docs' / 'ablation_results.json'
RETRIEVAL_PATH = ROOT / 'docs' / 'retrieval_results.json'
LATEST_PATH = ROOT / 'docs' / 'latest_results.json'


def run_json(script_name: str) -> dict:
    env = os.environ.copy()
    env['PYTHONPATH'] = str(ROOT)
    completed = subprocess.run(
        [sys.executable, str(ROOT / 'scripts' / script_name)],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    stdout = completed.stdout.strip().splitlines()[-1]
    return json.loads(stdout)


def language_metric(summary_dict, language: str) -> float:
    for item in summary_dict['by_language']:
        if item['language'] == language:
            return item['token_f1']
    raise KeyError(language)


def main() -> None:
    ablation = run_json('run_experiment_suite.py')
    retrieval = run_json('run_context_adaptation_eval.py')

    ABLATION_PATH.write_text(json.dumps(ablation, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    RETRIEVAL_PATH.write_text(json.dumps(retrieval, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')

    baseline = retrieval['baseline']
    selective = retrieval['selective_retrieval_adaptive']
    retrieval_full = retrieval['retrieval_adaptive']

    latest = {
        'baseline': baseline,
        'best_method': {
            'name': 'selective_retrieval_adaptive',
            'family': 'adaptive_prompting',
            'description': 'Use target-language in-context exemplars only on shifted languages while keeping English on the frozen baseline path.',
            'adaptive': selective,
            'delta': {
                'overall_token_f1': round(selective['overall_token_f1'] - baseline['overall_token_f1'], 4),
                'hi_token_f1': round(language_metric(selective, 'hi') - language_metric(baseline, 'hi'), 4),
                'yo_token_f1': round(language_metric(selective, 'yo') - language_metric(baseline, 'yo'), 4),
                'en_token_f1': round(language_metric(selective, 'en') - language_metric(baseline, 'en'), 4),
            },
        },
        'retrieval_family': {
            'retrieval_adaptive': retrieval_full,
            'selective_retrieval_adaptive': selective,
        },
        'weight_update_suite': ablation,
    }
    LATEST_PATH.write_text(json.dumps(latest, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps(latest, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
