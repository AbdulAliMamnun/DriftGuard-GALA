from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from model.config import ModelRuntimeConfig


@dataclass(slots=True)
class LoaderStatus:
    torch_available: bool
    transformers_available: bool
    peft_available: bool
    bitsandbytes_available: bool


@dataclass(slots=True)
class RuntimePlan:
    model_name: str
    quantization: str
    target_modules: list[str]
    torch_dtype: str
    device_map: str
    trust_remote_code: bool
    use_lora: bool
    gradient_checkpointing: bool
    lora_rank: int
    lora_alpha: int
    lora_dropout: float
    status: LoaderStatus


@dataclass(slots=True)
class RuntimeBundle:
    tokenizer: Any
    model: Any
    peft_config: Any
    quantization_config: Any
    plan: RuntimePlan


def detect_runtime_status() -> LoaderStatus:
    try:
        import torch  # noqa: F401
        torch_available = True
    except ImportError:
        torch_available = False

    try:
        import transformers  # noqa: F401
        transformers_available = True
    except ImportError:
        transformers_available = False

    try:
        import peft  # noqa: F401
        peft_available = True
    except ImportError:
        peft_available = False

    try:
        import bitsandbytes  # noqa: F401
        bitsandbytes_available = True
    except ImportError:
        bitsandbytes_available = False

    return LoaderStatus(
        torch_available=torch_available,
        transformers_available=transformers_available,
        peft_available=peft_available,
        bitsandbytes_available=bitsandbytes_available,
    )


def resolve_torch_dtype(dtype_name: str):
    try:
        import torch
    except ImportError:
        return dtype_name

    mapping = {
        'float16': torch.float16,
        'fp16': torch.float16,
        'bfloat16': torch.bfloat16,
        'bf16': torch.bfloat16,
        'float32': torch.float32,
        'fp32': torch.float32,
    }
    if dtype_name not in mapping:
        raise ValueError(f'Unsupported torch dtype: {dtype_name}')
    return mapping[dtype_name]


def build_runtime_plan(config: ModelRuntimeConfig) -> RuntimePlan:
    return RuntimePlan(
        model_name=config.model_name,
        quantization=config.quantization,
        target_modules=config.target_modules,
        torch_dtype=config.torch_dtype,
        device_map=config.device_map,
        trust_remote_code=config.trust_remote_code,
        use_lora=config.use_lora,
        gradient_checkpointing=config.gradient_checkpointing,
        lora_rank=config.lora_rank,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        status=detect_runtime_status(),
    )


def create_quantization_config(config: ModelRuntimeConfig) -> Any | None:
    if config.quantization != '4bit':
        return None

    try:
        from transformers import BitsAndBytesConfig
    except ImportError:
        return None

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type='nf4',
        bnb_4bit_compute_dtype=resolve_torch_dtype(config.torch_dtype),
        bnb_4bit_use_double_quant=True,
    )


def create_lora_config(config: ModelRuntimeConfig) -> Any | None:
    if not config.use_lora:
        return None

    try:
        from peft import LoraConfig
    except ImportError:
        return None

    return LoraConfig(
        r=config.lora_rank,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=config.target_modules,
        bias='none',
        task_type='CAUSAL_LM',
    )


def load_qwen_runtime(config: ModelRuntimeConfig, load_weights: bool = False) -> RuntimeBundle:
    plan = build_runtime_plan(config)
    quantization_config = create_quantization_config(config)
    peft_config = create_lora_config(config)

    if not load_weights:
        return RuntimeBundle(
            tokenizer=None,
            model=None,
            peft_config=peft_config,
            quantization_config=quantization_config,
            plan=plan,
        )

    if not plan.status.transformers_available:
        raise RuntimeError('transformers is not installed, cannot load model weights')

    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_kwargs: dict[str, Any] = {
        'device_map': config.device_map,
        'trust_remote_code': config.trust_remote_code,
        'torch_dtype': resolve_torch_dtype(config.torch_dtype),
    }
    if quantization_config is not None:
        model_kwargs['quantization_config'] = quantization_config

    tokenizer = AutoTokenizer.from_pretrained(
        config.model_name,
        trust_remote_code=config.trust_remote_code,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(config.model_name, **model_kwargs)

    if config.gradient_checkpointing and hasattr(model, 'gradient_checkpointing_enable'):
        model.gradient_checkpointing_enable()

    if peft_config is not None:
        if not plan.status.peft_available:
            raise RuntimeError('peft is not installed, cannot attach LoRA adapters')
        from peft import get_peft_model, prepare_model_for_kbit_training

        if quantization_config is not None:
            model = prepare_model_for_kbit_training(model)
        model = get_peft_model(model, peft_config)

    return RuntimeBundle(
        tokenizer=tokenizer,
        model=model,
        peft_config=peft_config,
        quantization_config=quantization_config,
        plan=plan,
    )


def describe_runtime(bundle: RuntimeBundle) -> dict[str, Any]:
    plan_dict = asdict(bundle.plan)
    plan_dict['resolved_torch_dtype'] = str(resolve_torch_dtype(bundle.plan.torch_dtype))
    plan_dict['peft_config_ready'] = bundle.peft_config is not None
    plan_dict['quantization_config_ready'] = bundle.quantization_config is not None
    plan_dict['weights_loaded'] = bundle.model is not None and bundle.tokenizer is not None
    return plan_dict
