from __future__ import annotations

from model.config import ModelRuntimeConfig


def get_method_configs() -> dict[str, tuple[str, ModelRuntimeConfig]]:
    attention_modules = ['q_proj', 'k_proj', 'v_proj', 'o_proj']
    broad_modules = attention_modules + ['gate_proj', 'up_proj', 'down_proj']
    return {
        'target_only_gala': (
            'Selective LoRA adaptation using only shifted-language replay examples.',
            ModelRuntimeConfig(
                experiment_name='target_only_gala',
                steps_per_event=4,
                max_layers_to_update=2,
                learning_rate=1e-5,
                gradient_checkpointing=False,
                adaptation_max_length=192,
                adaptation_max_grad_norm=0.25,
                adaptation_target_tokens=48,
                target_modules=attention_modules,
                source_replay_ratio=0.0,
                source_validation_weight=0.0,
            ),
        ),
        'replay_regularized_gala': (
            'Selective LoRA adaptation with English replay mixed into online updates.',
            ModelRuntimeConfig(
                experiment_name='replay_regularized_gala',
                steps_per_event=6,
                max_layers_to_update=3,
                learning_rate=8e-6,
                gradient_checkpointing=False,
                adaptation_max_length=192,
                adaptation_max_grad_norm=0.25,
                adaptation_target_tokens=48,
                target_modules=attention_modules,
                source_replay_ratio=0.4,
                source_replay_loss_weight=0.85,
                source_validation_weight=0.35,
            ),
        ),
        'warmup_target_gala': (
            'Aya quality-data warmup on the target language before selective online adaptation.',
            ModelRuntimeConfig(
                experiment_name='warmup_target_gala',
                steps_per_event=6,
                warmup_steps=8,
                max_layers_to_update=3,
                learning_rate=1.2e-5,
                gradient_checkpointing=False,
                adaptation_max_length=192,
                adaptation_max_grad_norm=0.25,
                adaptation_target_tokens=48,
                target_modules=attention_modules,
                source_replay_ratio=0.25,
                source_replay_loss_weight=0.85,
                source_validation_weight=0.30,
            ),
        ),
        'warmup_replay_broad_gala': (
            'Target-language warmup, English replay retention, and broader attention+MLP LoRA coverage.',
            ModelRuntimeConfig(
                experiment_name='warmup_replay_broad_gala',
                steps_per_event=8,
                warmup_steps=10,
                max_layers_to_update=4,
                learning_rate=7e-6,
                gradient_checkpointing=False,
                adaptation_max_length=192,
                adaptation_max_grad_norm=0.2,
                adaptation_target_tokens=48,
                target_modules=broad_modules,
                lora_rank=32,
                lora_alpha=64,
                source_replay_ratio=0.5,
                source_replay_loss_weight=0.8,
                source_validation_weight=0.4,
            ),
        ),
    }
