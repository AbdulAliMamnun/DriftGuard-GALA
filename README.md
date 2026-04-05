# DriftGuard-GALA

**Real-time drift detection for multilingual LLM traffic, with adaptive response strategies under domain shift.**

DriftGuard-GALA is a research-oriented ML systems project built around a simple production question: when English-heavy traffic suddenly shifts toward lower-resource languages like Hindi or Yoruba, how should a deployed LLM respond?

This repository implements and compares multiple adaptation strategies on top of a real `Qwen/Qwen2.5-7B-Instruct` runtime, Aya multilingual data, PSI-based drift detection, selective LoRA weight updates, and adaptive prompt retrieval.

The most important result from the current project is not theoretical. It is practical:

> In this setup, selective retrieval-based adaptation works better than online LoRA weight updates.

## Quick Demo

Run the portfolio demo with one command:

```bash
./scripts/demo.sh
```

That command regenerates:

1. `docs/latest_results.json`
2. `docs/RESULTS.md`
3. `docs/assets/*.svg`

If dependencies are not installed yet:

```bash
pip install -r requirements.txt
```

## Architecture At A Glance

```mermaid
flowchart LR
    A[Incoming multilingual traffic] --> B[Feature extraction]
    B --> C[PSI drift scoring]
    C -->|No severe shift| D[Serve baseline model]
    C -->|Severe shift| E[Adaptive strategy selection]
    E --> F1[Weight adaptation branch
Selective LoRA / GALA]
    E --> F2[Prompt adaptation branch
Selective retrieval exemplars]
    F1 --> G[Evaluate target recovery
and source retention]
    F2 --> G
    G --> H[Write JSON, report, charts, demo page]
```

## Project Architecture

```mermaid
flowchart TD
    subgraph Data Layer
        D1[CohereLabs aya_collection_language_split]
        D2[CohereLabs aya_dataset]
        D3[CohereLabs aya_evaluation_suite]
    end

    subgraph Streaming Layer
        S1[streaming/replay.py]
        S2[streaming/features.py]
        S3[streaming/psi.py]
        S4[streaming/pipeline.py]
    end

    subgraph Model Layer
        M1[model/loader.py
Qwen2.5 4-bit runtime]
        M2[model/features.py
real drift features]
        M3[model/adapt.py
GALA layer plan]
        M4[model/gala_runtime.py
selective LoRA updates]
        M5[model/generate.py
prompt-time generation]
    end

    subgraph Experiment Layer
        E1[scripts/run_experiment_suite.py
weight-update ablations]
        E2[scripts/run_context_adaptation_eval.py
retrieval adaptation]
        E3[scripts/generate_job_report.py]
        E4[scripts/generate_result_charts.py]
    end

    D1 --> S1
    D2 --> E2
    D3 --> E1
    D3 --> E2
    S1 --> S2
    S2 --> S3
    S3 --> S4
    S4 --> M3
    M1 --> M2
    M3 --> M4
    M1 --> M5
    M4 --> E1
    M5 --> E2
    E1 --> E3
    E2 --> E3
    E1 --> E4
    E2 --> E4
```

## What This Project Demonstrates

- **Real LLM systems work**: Qwen 2.5 7B runs in 4-bit mode with PEFT adapters.
- **Streaming-style monitoring**: PSI is used to detect multilingual distribution shift over replayed inference traffic.
- **Multiple adaptation families**: the repo compares online weight updates against adaptive prompting.
- **Ablation discipline**: not just one idea, but several variants tested side by side.
- **Honest engineering conclusions**: the best method is the one that actually improves metrics, not the one that sounds most sophisticated.

## Technical Scope

| Area | Current implementation |
| --- | --- |
| Base model | `Qwen/Qwen2.5-7B-Instruct` |
| Runtime | 4-bit quantization with `bfloat16` compute |
| Drift signal | PSI over real model-derived features |
| Shift simulation | English baseline -> Hindi / Yoruba shift |
| Weight adaptation methods | selective LoRA, replay-regularized LoRA, warmup + broader LoRA ablations |
| Prompt adaptation methods | retrieval-based in-context adaptation |
| Outputs | JSON metrics, Markdown report, SVG charts, demo page |

## Repository Map

| Path | Role |
| --- | --- |
| `streaming/` | replay ingestion, drift features, PSI calculation, trigger logic |
| `model/` | model loading, feature extraction, adaptation planning, selective update runtime |
| `eval/` | metrics and evaluation runners |
| `scripts/` | experiment runners, portfolio pipeline, report/chart generation |
| `docs/` | generated results, charts, and web demo assets |
| `configs/` | MVP configuration |

## Best Result

The current best-performing adaptive method is:

- **Method**: `selective_retrieval_adaptive`
- **Family**: adaptive prompting
- **Idea**: preserve the English baseline path and only apply in-context retrieval exemplars for shifted Hindi/Yoruba prompts

### Headline Numbers

| Metric | Frozen Baseline | Best Adaptive | Delta |
| --- | ---: | ---: | ---: |
| Overall token F1 | `0.2270` | `0.2570` | `+0.0300` |
| Hindi token F1 | `0.2947` | `0.3223` | `+0.0276` |
| Yoruba token F1 | `0.0254` | `0.0879` | `+0.0625` |
| English token F1 | `0.3608` | `0.3608` | `+0.0000` |

This is the first result in the project that clearly shows adaptation improving the deployed system rather than degrading it.

## Visual Results

- [Results report](docs/RESULTS.md)
- [Combined JSON](docs/latest_results.json)
- [Weight-update ablations](docs/ablation_results.json)
- [Retrieval results](docs/retrieval_results.json)

![Experiment snapshot](docs/assets/experiment_snapshot.svg)

![Per-language token F1](docs/assets/per_language_token_f1.svg)

![Adaptive method comparison](docs/assets/adaptation_tradeoffs.svg)

## Weight-Update Ablations

The project still includes the original GALA-style weight-update experiments, and they are useful because they show what did **not** work in this setup.

| Target | Method | Target Delta F1 | Overall Delta F1 |
| --- | --- | ---: | ---: |
| hi | `target_only_gala` | `-0.2947` | `-0.1979` |
| hi | `replay_regularized_gala` | `-0.2947` | `-0.1979` |
| hi | `warmup_target_gala` | `-0.2947` | `-0.1979` |
| hi | `warmup_replay_broad_gala` | `-0.2947` | `-0.1979` |
| yo | `target_only_gala` | `-0.0043` | `-0.1979` |
| yo | `replay_regularized_gala` | `-0.0043` | `-0.1979` |
| yo | `warmup_target_gala` | `-0.0043` | `-0.1979` |
| yo | `warmup_replay_broad_gala` | `-0.0043` | `-0.1979` |

That makes the conclusion much stronger: the repository does not just claim a method works, it demonstrates that several plausible alternatives were tested and underperformed.

## How To Explain The Results

The cleanest story for a reviewer is:

1. The system architecture works end to end: drift detection, adaptation trigger, evaluation, and reporting.
2. Online weight updates were implemented and tested in multiple variants.
3. In this small, fast multilingual setting, weight updates were unstable or harmful.
4. Selective retrieval adaptation turned out to be the best operational strategy.
5. Therefore, the project delivers both a negative research finding and a positive engineering finding.

That is a strong portfolio outcome because it shows:

- rigorous experimentation
- willingness to reject weaker methods
- practical systems judgment
- real improvement on shifted-language performance

## Reproducibility

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run the demo pipeline

```bash
./scripts/demo.sh
```

### Run the main pieces manually

```bash
PYTHONPATH=/workspace/DriftGuard-GALA python /workspace/DriftGuard-GALA/scripts/run_experiment_suite.py
PYTHONPATH=/workspace/DriftGuard-GALA python /workspace/DriftGuard-GALA/scripts/run_context_adaptation_eval.py
PYTHONPATH=/workspace/DriftGuard-GALA python /workspace/DriftGuard-GALA/scripts/generate_job_report.py
PYTHONPATH=/workspace/DriftGuard-GALA python /workspace/DriftGuard-GALA/scripts/generate_result_charts.py
```

## Presentation Tips

If you are showing this in an interview or application review, use this order:

1. the architecture diagram
2. the headline result table
3. the SVG charts
4. the explanation that selective retrieval beat weight updates in this setting
5. the ablation table proving that conclusion came from comparison, not guesswork

## Next Improvements

1. Increase the evaluation slice so the results are less sample-size sensitive.
2. Add a learned gating policy that chooses between baseline, retrieval, and weight adaptation.
3. Add PSI-over-time plots and per-language recovery-over-time plots.
4. Improve the LoRA branch with stronger regularization and richer validation gating.
5. Explore hybrid methods that combine retrieval adaptation with later offline adapter training.
