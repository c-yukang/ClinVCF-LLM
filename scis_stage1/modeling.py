from __future__ import annotations
import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import torch
import torch.nn as nn
from peft import LoraConfig, PeftModel, TrainableTokensConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from .config import Stage1Config

def resolve_model_dtype(config: Stage1Config, device: torch.device) -> torch.dtype:
    if device.type != 'cuda' or config.precision == 'fp32':
        return torch.float32
    if config.precision == 'bf16':
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError('bf16 was requested but the current CUDA device does not support it')
        return torch.bfloat16
    return torch.float16

def load_tokenizer(config: Stage1Config, checkpoint_dir: Optional[str]=None) -> Any:
    source = checkpoint_dir or config.model_name_or_path
    tokenizer = AutoTokenizer.from_pretrained(source, trust_remote_code=True)
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is None:
            raise ValueError('Tokenizer has neither a pad token nor an EOS token')
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'right'
    if config.readout_mode == 'cls':
        tokenizer.add_special_tokens({'additional_special_tokens': [config.cls_token]})
        cls_id = tokenizer.convert_tokens_to_ids(config.cls_token)
        if cls_id is None or cls_id == tokenizer.unk_token_id:
            raise RuntimeError(f'Failed to register readout token: {config.cls_token}')
    elif config.readout_mode == 'eos' and (tokenizer.eos_token is None or tokenizer.eos_token_id is None):
        raise ValueError('readout_mode=eos requires a tokenizer EOS token')
    return tokenizer

def _load_base_model(config: Stage1Config, dtype: torch.dtype) -> nn.Module:
    kwargs: Dict[str, Any] = {'torch_dtype': dtype, 'trust_remote_code': True, 'low_cpu_mem_usage': True}
    if config.attention_implementation:
        kwargs['attn_implementation'] = config.attention_implementation
    try:
        return AutoModelForCausalLM.from_pretrained(config.model_name_or_path, **kwargs)
    except (ImportError, ValueError) as exc:
        if config.attention_implementation != 'flash_attention_2':
            raise
        kwargs['attn_implementation'] = 'sdpa'
        print(f'[Warn] flash_attention_2 unavailable ({exc}); falling back to sdpa')
        return AutoModelForCausalLM.from_pretrained(config.model_name_or_path, **kwargs)

def _transformer_backbone(peft_or_base_model: nn.Module) -> nn.Module:
    causal_model = peft_or_base_model
    if hasattr(causal_model, 'get_base_model'):
        causal_model = causal_model.get_base_model()
    for attribute in ('model', 'transformer'):
        backbone = getattr(causal_model, attribute, None)
        if backbone is not None:
            return backbone
    raise RuntimeError(f'Cannot locate transformer backbone inside {type(causal_model).__name__}; update _transformer_backbone for this model implementation.')

class DualHeadCandidateClassifier(nn.Module):

    def __init__(self, encoder: nn.Module, hidden_size: int, head_hidden_dim: int, head_dropout: float, use_y2_head: bool=True):
        super().__init__()
        self.encoder = encoder
        self.shared = nn.Sequential(nn.Linear(hidden_size, head_hidden_dim), nn.GELU(), nn.Dropout(head_dropout)).float()
        self.head_y1 = nn.Linear(head_hidden_dim, 1).float()
        self.use_y2_head = bool(use_y2_head)
        if self.use_y2_head:
            self.head_y2 = nn.Linear(head_hidden_dim, 1).float()

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, cls_index: torch.Tensor, return_representation: bool=False) -> Dict[str, torch.Tensor]:
        backbone = _transformer_backbone(self.encoder)
        outputs = backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False, return_dict=True)
        hidden = outputs.last_hidden_state
        row = torch.arange(hidden.size(0), device=hidden.device)
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            cls_hidden = hidden[row, cls_index].float()
            representation = self.shared(cls_hidden)
            result = {'logits_y1': self.head_y1(representation).squeeze(-1)}
            if self.use_y2_head:
                result['logits_y2'] = self.head_y2(representation).squeeze(-1)
        if return_representation:
            result['representation'] = representation
        return result

def build_stage1_model(config: Stage1Config, tokenizer: Any, device: torch.device, checkpoint_dir: Optional[str]=None) -> DualHeadCandidateClassifier:
    dtype = resolve_model_dtype(config, device)
    base_model = _load_base_model(config, dtype)
    base_model.resize_token_embeddings(len(tokenizer), mean_resizing=True)
    base_model.config.use_cache = False
    if config.gradient_checkpointing:
        try:
            base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        except TypeError:
            base_model.gradient_checkpointing_enable()
        if hasattr(base_model, 'enable_input_require_grads'):
            base_model.enable_input_require_grads()
    if checkpoint_dir:
        encoder = PeftModel.from_pretrained(base_model, checkpoint_dir, is_trainable=True)
    else:
        if config.use_lora:
            lora_options: Dict[str, Any] = dict(r=config.lora_r, lora_alpha=config.lora_alpha, lora_dropout=config.lora_dropout, target_modules=config.lora_target_modules, bias='none', task_type='CAUSAL_LM', use_rslora=config.use_rslora)
            if config.readout_mode == 'cls':
                cls_id = tokenizer.convert_tokens_to_ids(config.cls_token)
                lora_options['trainable_token_indices'] = [cls_id]
            adapter_config = LoraConfig(**lora_options)
        else:
            cls_id = tokenizer.convert_tokens_to_ids(config.cls_token)
            adapter_config = TrainableTokensConfig(token_indices=[cls_id], task_type='CAUSAL_LM')
        encoder = get_peft_model(base_model, adapter_config)
    hidden_size = int(getattr(encoder.config, 'hidden_size'))
    model = DualHeadCandidateClassifier(encoder=encoder, hidden_size=hidden_size, head_hidden_dim=config.head_hidden_dim, head_dropout=config.head_dropout, use_y2_head=config.use_y2_head)
    if checkpoint_dir:
        state_path = Path(checkpoint_dir) / 'classifier.pt'
        if not state_path.is_file():
            raise FileNotFoundError(f'Missing classifier checkpoint: {state_path}')
        state = torch.load(state_path, map_location='cpu', weights_only=False)
        saved_use_y2_head = bool(state.get('use_y2_head', 'head_y2' in state))
        if saved_use_y2_head != config.use_y2_head:
            raise ValueError(f'Classifier architecture mismatch: checkpoint use_y2_head={saved_use_y2_head}, config use_y2_head={config.use_y2_head}')
        model.shared.load_state_dict(state['shared'])
        model.head_y1.load_state_dict(state['head_y1'])
        if config.use_y2_head:
            if 'head_y2' not in state:
                raise ValueError('Dual-head checkpoint is missing head_y2 weights')
            model.head_y2.load_state_dict(state['head_y2'])
        elif 'head_y2' in state:
            raise ValueError('Single-head configuration refuses a checkpoint that contains head_y2 weights')
    return model

def trainable_parameter_summary(model: nn.Module) -> Dict[str, Any]:
    total = sum((parameter.numel() for parameter in model.parameters()))
    trainable = sum((parameter.numel() for parameter in model.parameters() if parameter.requires_grad))
    groups: Dict[str, int] = {'lora_or_token': 0, 'shared': 0, 'head_y1': 0}
    if getattr(model, 'use_y2_head', False):
        groups['head_y2'] = 0
    for (name, parameter) in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.startswith('shared.'):
            groups['shared'] += parameter.numel()
        elif name.startswith('head_y1.'):
            groups['head_y1'] += parameter.numel()
        elif name.startswith('head_y2.'):
            groups['head_y2'] += parameter.numel()
        else:
            groups['lora_or_token'] += parameter.numel()
    return {'total': total, 'trainable': trainable, 'trainable_percent': 100.0 * trainable / max(1, total), 'groups': groups}

def save_model_components(model: DualHeadCandidateClassifier, tokenizer: Any, output_dir: str | Path, config: Stage1Config, metrics: Dict[str, float], prompt_version: str) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if model.use_y2_head != config.use_y2_head:
        raise ValueError(f'Model/config architecture mismatch while saving classifier: model.use_y2_head={model.use_y2_head}, config.use_y2_head={config.use_y2_head}')
    model.encoder.save_pretrained(output)
    tokenizer.save_pretrained(output)
    state = {'shared': model.shared.state_dict(), 'head_y1': model.head_y1.state_dict(), 'use_y2_head': config.use_y2_head, 'head_hidden_dim': config.head_hidden_dim, 'head_dropout': config.head_dropout, 'metrics': metrics, 'prompt_version': prompt_version}
    if config.use_y2_head:
        state['head_y2'] = model.head_y2.state_dict()
    torch.save(state, output / 'classifier.pt')
    metadata = {'prompt_version': prompt_version, 'y1_positive_rule': 'labels.is_pathogenic == positive', 'selection_metric': config.selection_metric, 'adapter_type': 'lora' if config.use_lora else 'trainable_cls_only', 'use_lora': config.use_lora, 'readout_mode': config.readout_mode, 'use_y2_head': config.use_y2_head, 'classifier_architecture': 'dual_y1_y2_head' if config.use_y2_head else 'single_y1_head', 'metrics': metrics}
    if config.use_y2_head:
        metadata['y2_positive_rule'] = f'float(labels.compound_candidate) >= {config.y2_positive_min_value}'
    (output / 'stage1_metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
