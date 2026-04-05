from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class ModelRuntimeConfig:
    model_name: str = 'Qwen/Qwen2.5-7B-Instruct'
    quantization: str = '4bit'
    torch_dtype: str = 'bfloat16'
    device_map: str = 'auto'
    trust_remote_code: bool = True
    use_lora: bool = True
    gradient_checkpointing: bool = True
    target_modules: list[str] = field(
        default_factory=lambda: ['q_proj', 'k_proj', 'v_proj', 'o_proj']
    )
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    max_layers_to_update: int = 6
    learning_rate: float = 1e-4
    steps_per_event: int = 10
    adaptation_max_length: int = 256
    adaptation_max_grad_norm: float = 0.5
    adaptation_target_tokens: int = 64
    experiment_name: str = 'gala'
    warmup_steps: int = 0
    source_replay_ratio: float = 0.0
    source_replay_loss_weight: float = 1.0
    source_validation_weight: float = 0.0
    scoring_max_examples: int = 8
    select_all_layers: bool = False
