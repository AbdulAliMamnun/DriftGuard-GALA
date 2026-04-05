# DriftGuard-GALA Results Snapshot

This report is generated from the current portfolio demo pipeline in this repository.

## Best Performing Adaptive Method

- Method: `selective_retrieval_adaptive`
- Family: `adaptive_prompting`
- Overall token F1: `0.2570`
- Baseline token F1: `0.2270`
- Overall delta: `+0.0300`
- Hindi delta: `+0.0276`
- Yoruba delta: `+0.0625`
- English delta: `+0.0000`

## Best Method Language Breakdown

| Language | Baseline F1 | Selective Retrieval F1 | Delta |
| --- | --- | --- | --- |
| en | 0.3608 | 0.3608 | +0.0000 |
| hi | 0.2947 | 0.3223 | +0.0276 |
| yo | 0.0254 | 0.0879 | +0.0625 |

## Retrieval Ablation

- Full retrieval adaptation on every language reached `0.2059` overall token F1.
- Selective retrieval adaptation improved on that by preserving the English baseline while only adapting Hindi and Yoruba prompts.

## Weight-Update Ablation Suite

| Target | Method | Target Delta F1 | Overall Delta F1 |
| --- | --- | --- | --- |
| hi | target_only_gala | -0.2947 | -0.1979 |
| hi | replay_regularized_gala | -0.2947 | -0.1979 |
| hi | warmup_target_gala | -0.2947 | -0.1979 |
| hi | warmup_replay_broad_gala | -0.2947 | -0.1979 |
| yo | target_only_gala | -0.0043 | -0.1979 |
| yo | replay_regularized_gala | -0.0043 | -0.1979 |
| yo | warmup_target_gala | -0.0043 | -0.1979 |
| yo | warmup_replay_broad_gala | -0.0043 | -0.1979 |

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
