from __future__ import annotations

import json
from pathlib import Path

LATEST_PATH = Path('/workspace/DriftGuard-GALA/docs/latest_results.json')
REPORT_PATH = Path('/workspace/DriftGuard-GALA/docs/RESULTS.md')


def format_table(rows: list[list[str]]) -> str:
    header = '| ' + ' | '.join(rows[0]) + ' |'
    divider = '| ' + ' | '.join(['---'] * len(rows[0])) + ' |'
    body = ['| ' + ' | '.join(row) + ' |' for row in rows[1:]]
    return '\n'.join([header, divider, *body])


def main() -> None:
    data = json.loads(LATEST_PATH.read_text(encoding='utf-8'))
    baseline = data['baseline']
    best = data['best_method']
    selective = best['adaptive']
    retrieval_full = data['retrieval_family']['retrieval_adaptive']
    weight_suite = data['weight_update_suite']

    best_rows = [['Language', 'Baseline F1', 'Selective Retrieval F1', 'Delta']]
    for baseline_item in baseline['by_language']:
        language = baseline_item['language']
        adaptive_item = next(item for item in selective['by_language'] if item['language'] == language)
        best_rows.append([
            language,
            f"{baseline_item['token_f1']:.4f}",
            f"{adaptive_item['token_f1']:.4f}",
            f"{adaptive_item['token_f1'] - baseline_item['token_f1']:+.4f}",
        ])

    ablation_rows = [['Target', 'Method', 'Target Delta F1', 'Overall Delta F1']]
    for experiment in weight_suite['experiments']:
        target = experiment['target_language']
        ablation_rows.append([
            target,
            experiment['method'],
            f"{experiment['delta'][target + '_token_f1']:+.4f}",
            f"{experiment['delta']['overall_token_f1']:+.4f}",
        ])

    markdown = f"""# DriftGuard-GALA Results Snapshot

This report is generated from the current portfolio demo pipeline in this repository.

## Best Performing Adaptive Method

- Method: `{best['name']}`
- Family: `{best['family']}`
- Overall token F1: `{selective['overall_token_f1']:.4f}`
- Baseline token F1: `{baseline['overall_token_f1']:.4f}`
- Overall delta: `{best['delta']['overall_token_f1']:+.4f}`
- Hindi delta: `{best['delta']['hi_token_f1']:+.4f}`
- Yoruba delta: `{best['delta']['yo_token_f1']:+.4f}`
- English delta: `{best['delta']['en_token_f1']:+.4f}`

## Best Method Language Breakdown

{format_table(best_rows)}

## Retrieval Ablation

- Full retrieval adaptation on every language reached `{retrieval_full['overall_token_f1']:.4f}` overall token F1.
- Selective retrieval adaptation improved on that by preserving the English baseline while only adapting Hindi and Yoruba prompts.

## Weight-Update Ablation Suite

{format_table(ablation_rows)}

## Interpretation

- The strongest result in the current project is **adaptive prompt retrieval**, not online weight updates.
- Selective retrieval improves both shifted languages while preserving the English baseline path, which yields a positive overall gain.
- The GALA-style weight-update experiments remain valuable as research ablations, but in the current setup they consistently underperform the frozen model.
- This gives the project a concrete engineering conclusion: **on small, fast multilingual shifts, adaptive prompting is currently more reliable than online LoRA updates**.

## Key Artifacts

- `docs/latest_results.json`
- `docs/ablation_results.json`
- `docs/retrieval_results.json`
- `docs/assets/experiment_snapshot.svg`
- `docs/assets/per_language_token_f1.svg`
- `docs/assets/adaptation_tradeoffs.svg`
"""
    REPORT_PATH.write_text(markdown, encoding='utf-8')
    print(REPORT_PATH)


if __name__ == '__main__':
    main()
