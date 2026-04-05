import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = ROOT / 'docs' / 'latest_results.json'
ASSETS_DIR = ROOT / 'docs' / 'assets'

BG = '#fffdf7'
TEXT = '#1f2937'
MUTED = '#6b7280'
GRID = '#e5e7eb'
BASELINE = '#1d4ed8'
ADAPT_FULL = '#d97706'
ADAPT_SELECTIVE = '#059669'
NEG = '#dc2626'
POS = '#16a34a'
PANEL = '#ffffff'
STROKE = '#d1d5db'


def load_results():
    return json.loads(RESULTS_PATH.read_text())


def fmt(value: float) -> str:
    return f'{value:.4f}'


def ensure_assets_dir():
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)


def svg_header(width: int, height: int) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img">'
    )


def save_svg(name: str, body: str, width: int, height: int):
    path = ASSETS_DIR / name
    svg = [svg_header(width, height), body, '</svg>']
    path.write_text('\n'.join(svg))
    return path


def make_summary_card(results):
    baseline = results['baseline']['overall_token_f1']
    selective = results['best_method']['adaptive']['overall_token_f1']
    delta = results['best_method']['delta']['overall_token_f1']
    width, height = 980, 280
    card_w = 280
    gap = 30
    start_x = 40
    y = 110

    metrics = [
        ('Baseline token F1', fmt(baseline), BASELINE),
        ('Best adaptive token F1', fmt(selective), ADAPT_SELECTIVE),
        ('Overall delta', f'{delta:+.4f}', POS if delta >= 0 else NEG),
    ]

    parts = [
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="{BG}"/>',
        f'<rect x="24" y="24" width="{width-48}" height="{height-48}" rx="18" fill="{PANEL}" stroke="{STROKE}"/>',
        f'<text x="40" y="60" font-family="Arial, sans-serif" font-size="28" font-weight="700" fill="{TEXT}">Experiment snapshot</text>',
        f'<text x="40" y="88" font-family="Arial, sans-serif" font-size="15" fill="{MUTED}">Selective retrieval adaptation currently gives the strongest result in the project</text>',
    ]

    for idx, (label, value, color) in enumerate(metrics):
        x = start_x + idx * (card_w + gap)
        parts.append(f'<rect x="{x}" y="{y}" width="{card_w}" height="110" rx="18" fill="#fafaf9" stroke="{STROKE}"/>')
        parts.append(f'<text x="{x+20}" y="{y+34}" font-family="Arial, sans-serif" font-size="15" fill="{MUTED}">{label}</text>')
        parts.append(f'<text x="{x+20}" y="{y+78}" font-family="Arial, sans-serif" font-size="34" font-weight="700" fill="{color}">{value}</text>')

    save_svg('experiment_snapshot.svg', '\n'.join(parts), width, height)


def make_per_language_chart(results):
    baseline = {item['language']: item['token_f1'] for item in results['baseline']['by_language']}
    full_retrieval = {item['language']: item['token_f1'] for item in results['retrieval_family']['retrieval_adaptive']['by_language']}
    selective = {item['language']: item['token_f1'] for item in results['best_method']['adaptive']['by_language']}
    languages = ['en', 'hi', 'yo']

    width, height = 980, 560
    margin_left, margin_right, margin_top, margin_bottom = 90, 40, 90, 90
    chart_w = width - margin_left - margin_right
    chart_h = height - margin_top - margin_bottom
    max_y = 0.40
    series = [
        ('Baseline', BASELINE, baseline),
        ('Retrieval (all)', ADAPT_FULL, full_retrieval),
        ('Selective retrieval', ADAPT_SELECTIVE, selective),
    ]
    group_w = chart_w / len(languages)
    bar_w = 48
    offsets = [-60, 0, 60]

    parts = [
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="{BG}"/>',
        f'<rect x="24" y="24" width="{width-48}" height="{height-48}" rx="18" fill="{PANEL}" stroke="{STROKE}"/>',
        f'<text x="{margin_left}" y="52" font-family="Arial, sans-serif" font-size="28" font-weight="700" fill="{TEXT}">Per-language token F1</text>',
        f'<text x="{margin_left}" y="78" font-family="Arial, sans-serif" font-size="15" fill="{MUTED}">Selective retrieval helps shifted languages without sacrificing English</text>',
    ]

    for tick in range(5):
        val = tick * 0.10
        y = margin_top + chart_h - (val / max_y) * chart_h
        parts.append(f'<line x1="{margin_left}" y1="{y}" x2="{width-margin_right}" y2="{y}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{margin_left-14}" y="{y+5}" text-anchor="end" font-family="Arial, sans-serif" font-size="13" fill="{MUTED}">{val:.2f}</text>')

    parts.append(f'<line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{margin_top+chart_h}" stroke="{TEXT}" stroke-width="1.5"/>')
    parts.append(f'<line x1="{margin_left}" y1="{margin_top+chart_h}" x2="{width-margin_right}" y2="{margin_top+chart_h}" stroke="{TEXT}" stroke-width="1.5"/>')

    for i, lang in enumerate(languages):
        cx = margin_left + group_w * (i + 0.5)
        parts.append(f'<text x="{cx}" y="{height-42}" text-anchor="middle" font-family="Arial, sans-serif" font-size="16" font-weight="700" fill="{TEXT}">{lang.upper()}</text>')
        for offset, (label, color, values) in zip(offsets, series):
            value = values[lang]
            bar_h = (value / max_y) * chart_h
            x = cx + offset - bar_w / 2
            y = margin_top + chart_h - bar_h
            parts.append(f'<rect x="{x}" y="{y}" width="{bar_w}" height="{bar_h}" rx="8" fill="{color}"/>')
            parts.append(f'<text x="{x + bar_w/2}" y="{y-10}" text-anchor="middle" font-family="Arial, sans-serif" font-size="12" fill="{TEXT}">{fmt(value)}</text>')

    legend_x = width - 290
    legend_y = 52
    for idx, (label, color, _) in enumerate(series):
        y = legend_y + idx * 24
        parts.append(f'<rect x="{legend_x}" y="{y-10}" width="14" height="14" rx="3" fill="{color}"/>')
        parts.append(f'<text x="{legend_x+22}" y="{y+2}" font-family="Arial, sans-serif" font-size="14" fill="{TEXT}">{label}</text>')

    save_svg('per_language_token_f1.svg', '\n'.join(parts), width, height)


def make_tradeoff_chart(results):
    weight_suite = results['weight_update_suite']
    rows = []
    for experiment in weight_suite['experiments']:
        target = experiment['target_language']
        rows.append({
            'label': f"{target}:{experiment['method']}",
            'value': experiment['delta'][f'{target}_token_f1'],
        })
    rows.append({'label': 'hi:selective_retrieval', 'value': results['best_method']['delta']['hi_token_f1']})
    rows.append({'label': 'yo:selective_retrieval', 'value': results['best_method']['delta']['yo_token_f1']})

    width, height = 980, 520
    margin_left, margin_right, margin_top, margin_bottom = 290, 50, 90, 50
    chart_w = width - margin_left - margin_right
    chart_h = height - margin_top - margin_bottom
    max_abs = 0.35
    row_h = chart_h / len(rows)
    zero_x = margin_left + chart_w / 2

    parts = [
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="{BG}"/>',
        f'<rect x="24" y="24" width="{width-48}" height="{height-48}" rx="18" fill="{PANEL}" stroke="{STROKE}"/>',
        f'<text x="{margin_left}" y="52" font-family="Arial, sans-serif" font-size="28" font-weight="700" fill="{TEXT}">Adaptive method comparison</text>',
        f'<text x="{margin_left}" y="78" font-family="Arial, sans-serif" font-size="15" fill="{MUTED}">Weight updates are negative here; selective retrieval is the only consistently positive target-language method</text>',
        f'<line x1="{zero_x}" y1="{margin_top}" x2="{zero_x}" y2="{margin_top+chart_h}" stroke="{TEXT}" stroke-width="1.5"/>',
    ]

    for tick in [-0.30, -0.15, 0.00, 0.15, 0.30]:
        x = zero_x + (tick / max_abs) * (chart_w / 2)
        parts.append(f'<line x1="{x}" y1="{margin_top}" x2="{x}" y2="{margin_top+chart_h}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{x}" y="{height-18}" text-anchor="middle" font-family="Arial, sans-serif" font-size="12" fill="{MUTED}">{tick:+.2f}</text>')

    for idx, row in enumerate(rows):
        y = margin_top + idx * row_h + 14
        value = row['value']
        w = abs(value) / max_abs * (chart_w / 2)
        x = zero_x if value >= 0 else zero_x - w
        color = ADAPT_SELECTIVE if 'selective_retrieval' in row['label'] else (POS if value >= 0 else NEG)
        parts.append(f'<text x="{margin_left-16}" y="{y+10}" text-anchor="end" font-family="Arial, sans-serif" font-size="14" fill="{TEXT}">{row["label"]}</text>')
        parts.append(f'<rect x="{x}" y="{y-4}" width="{w}" height="22" rx="8" fill="{color}"/>')
        tx = x + w + 8 if value >= 0 else x - 8
        anchor = 'start' if value >= 0 else 'end'
        parts.append(f'<text x="{tx}" y="{y+11}" text-anchor="{anchor}" font-family="Arial, sans-serif" font-size="12" font-weight="700" fill="{TEXT}">{value:+.4f}</text>')

    save_svg('adaptation_tradeoffs.svg', '\n'.join(parts), width, height)


def main():
    ensure_assets_dir()
    results = load_results()
    make_summary_card(results)
    make_per_language_chart(results)
    make_tradeoff_chart(results)
    for name in ['experiment_snapshot.svg', 'per_language_token_f1.svg', 'adaptation_tradeoffs.svg']:
        print(ASSETS_DIR / name)


if __name__ == '__main__':
    main()
