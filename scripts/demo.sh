#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${ROOT_DIR}:${PYTHONPATH:-}"

printf '
[1/3] Running portfolio experiment pipeline...
'
python "${ROOT_DIR}/scripts/run_portfolio_pipeline.py"

printf '
[2/3] Generating markdown report...
'
python "${ROOT_DIR}/scripts/generate_job_report.py"

printf '
[3/3] Generating SVG charts...
'
python "${ROOT_DIR}/scripts/generate_result_charts.py"

printf '
Demo complete. Outputs written to:
'
printf -- '- %s
' "${ROOT_DIR}/docs/latest_results.json"
printf -- '- %s
' "${ROOT_DIR}/docs/ablation_results.json"
printf -- '- %s
' "${ROOT_DIR}/docs/retrieval_results.json"
printf -- '- %s
' "${ROOT_DIR}/docs/RESULTS.md"
printf -- '- %s
' "${ROOT_DIR}/docs/assets/experiment_snapshot.svg"
printf -- '- %s
' "${ROOT_DIR}/docs/assets/per_language_token_f1.svg"
printf -- '- %s
' "${ROOT_DIR}/docs/assets/adaptation_tradeoffs.svg"
