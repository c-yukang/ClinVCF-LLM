from __future__ import annotations
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional
ROOT = Path('.')

def _default_train_files() -> List[str]:
    base = ROOT / 'data/raw/train'
    return [str(base / 'lv12.jsonl'), str(base / 'clean_positive.jsonl'), str(base / 'LN_negative.jsonl'), str(base / 'VUS_negative.jsonl')]

def _default_val_files() -> List[str]:
    base = ROOT / 'data/raw/val'
    return [str(base / 'lv12.jsonl'), str(base / 'clean_positive.jsonl'), str(base / 'LN_negative.jsonl'), str(base / 'VUS_negative.jsonl')]

@dataclass
class Stage1Config:
    train_files: List[str] = field(default_factory=_default_train_files)
    val_files: List[str] = field(default_factory=_default_val_files)
    output_dir: str = str(ROOT / 'outputs/stage1')
    model_name_or_path: str = str(ROOT / 'models/Qwen3-8B')
    resume_from: Optional[str] = None
    overwrite_output_dir: bool = False
    cls_token: str = '<CLS>'
    readout_mode: str = 'cls'
    max_length: int = 3072
    include_fewshots: bool = True
    case_head_fraction: float = 0.55
    y2_positive_min_value: float = 2.0
    require_patient_has_variant: bool = True
    deduplicate_records: bool = True
    require_disjoint_families: bool = True
    head_hidden_dim: int = 256
    head_dropout: float = 0.4
    use_y2_head: bool = True
    use_lora: bool = True
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.2
    lora_target_modules: List[str] = field(default_factory=lambda : ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'up_proj', 'down_proj', 'gate_proj'])
    use_rslora: bool = False
    gradient_checkpointing: bool = True
    attention_implementation: str = 'sdpa'
    precision: str = 'bf16'
    epochs: int = 4
    train_batch_size: int = 8
    eval_batch_size: int = 16
    target_global_batch_size: int = 128
    gradient_accumulation_steps: Optional[int] = None
    lora_learning_rate: float = 5e-05
    cls_learning_rate: float = 0.0001
    classifier_learning_rate: float = 0.0001
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    seed: int = 42
    allow_tf32: bool = True
    deterministic: bool = False
    oversample_positive_ratio: float = 0.01
    oversample_max_repeats: int = 10
    use_focal_y1: bool = True
    focal_gamma_y1: float = 1.0
    use_focal_y2: bool = True
    focal_gamma_y2: float = 1.0
    label_smoothing: float = 0.0
    pos_weight_cap_y1: float = 8.0
    pos_weight_cap_y2: float = 4.0
    loss_weight_y1: float = 1.0
    loss_weight_y2: float = 1.0
    y2_loss_scope: str = 'all'
    family_rank_loss_weight: float = 0.0
    family_rank_loss_type: str = 'smooth_topk_dual_anchor'
    family_rank_weight_warmup_ratio: float = 0.0
    family_max_candidates_per_family: int = 6
    family_fixed_complete_k: int = 5
    family_sampler_drop_remainder: bool = True
    family_rank_temperature: float = 0.1
    family_positive_anchor_temperature: float = 0.2
    family_keep_margin: float = 0.1
    family_tail_at3_margin: float = 0.2
    family_tail_at5_margin: float = 0.2
    family_keep_weight: float = 0.35
    family_tail_at3_weight: float = 0.45
    family_tail_at5_weight: float = 0.2
    selection_metric: str = 'family_complete_mrr_y1'
    selection_mode: str = 'max'
    early_stopping_patience: int = 0
    save_every_epoch: bool = True
    num_workers: int = 0
    pin_memory: bool = True
    log_every_steps: int = 20
    ddp_backend: str = 'nccl'

    def validate(self) -> None:
        missing = [p for p in self.train_files + self.val_files if not Path(p).exists()]
        if missing:
            raise FileNotFoundError('Missing JSONL inputs:\n' + '\n'.join(missing))
        invalid = []
        for path_text in self.train_files + self.val_files:
            path = Path(path_text)
            if path.is_file():
                if path.suffix.lower() != '.jsonl':
                    invalid.append(f'Not a JSONL file: {path}')
            elif path.is_dir():
                if not any(path.glob('*.jsonl')):
                    invalid.append(f'Directory has no top-level JSONL files: {path}')
            else:
                invalid.append(f'Unsupported JSONL input: {path}')
        if invalid:
            raise ValueError('Invalid JSONL inputs:\n' + '\n'.join(invalid))
        if not Path(self.model_name_or_path).exists():
            raise FileNotFoundError(f'Model path does not exist: {self.model_name_or_path}')
        if self.max_length < 128:
            raise ValueError('max_length must be at least 128')
        if self.readout_mode not in {'cls', 'eos', 'last_token'}:
            raise ValueError('readout_mode must be one of: cls, eos, last_token')
        if not isinstance(self.use_y2_head, bool):
            raise ValueError('use_y2_head must be a boolean')
        if not self.use_lora and self.readout_mode != 'cls':
            raise ValueError('The no-LoRA experiment currently requires readout_mode=cls so that the isolated trainable <CLS> token can be checkpointed reproducibly')
        if self.epochs < 1:
            raise ValueError('epochs must be >= 1')
        if self.train_batch_size < 1 or self.eval_batch_size < 1:
            raise ValueError('batch sizes must be >= 1')
        if self.target_global_batch_size < 1:
            raise ValueError('target_global_batch_size must be >= 1')
        if self.gradient_accumulation_steps is not None and self.gradient_accumulation_steps < 1:
            raise ValueError('gradient_accumulation_steps must be >= 1')
        for (name, value) in (('lora_learning_rate', self.lora_learning_rate), ('cls_learning_rate', self.cls_learning_rate), ('classifier_learning_rate', self.classifier_learning_rate)):
            if value <= 0:
                raise ValueError(f'{name} must be > 0')
        if not 0.0 < self.case_head_fraction < 1.0:
            raise ValueError('case_head_fraction must be between 0 and 1')
        if self.y2_positive_min_value < 2:
            raise ValueError('This Stage 1 definition requires y2_positive_min_value >= 2')
        if self.precision not in {'bf16', 'fp16', 'fp32'}:
            raise ValueError('precision must be one of: bf16, fp16, fp32')
        if self.y2_loss_scope not in {'all', 'y1_positive'}:
            raise ValueError("y2_loss_scope must be 'all' or 'y1_positive'")
        if self.loss_weight_y1 < 0 or self.loss_weight_y2 < 0:
            raise ValueError('loss weights must be >= 0')
        if not self.use_y2_head and self.loss_weight_y2 != 0.0:
            raise ValueError('use_y2_head=false requires loss_weight_y2=0 because the model has no y2 logits')
        if self.selection_mode not in {'max', 'min'}:
            raise ValueError("selection_mode must be 'max' or 'min'")
        if not 0.0 <= self.oversample_positive_ratio < 1.0:
            raise ValueError('oversample_positive_ratio must be in [0, 1)')
        if self.oversample_max_repeats < 1:
            raise ValueError('oversample_max_repeats must be >= 1')
        if self.family_rank_loss_weight < 0:
            raise ValueError('family_rank_loss_weight must be >= 0')
        if self.family_rank_loss_type != 'smooth_topk_dual_anchor':
            raise ValueError("family_rank_loss_type must be 'smooth_topk_dual_anchor'")
        if not 0.0 <= self.family_rank_weight_warmup_ratio <= 1.0:
            raise ValueError('family_rank_weight_warmup_ratio must be in [0, 1]')
        if self.family_max_candidates_per_family < 1:
            raise ValueError('family_max_candidates_per_family must be >= 1')
        if self.family_fixed_complete_k < 1:
            raise ValueError('family_fixed_complete_k must be >= 1')
        if self.family_rank_loss_weight > 0 and self.family_max_candidates_per_family < self.family_fixed_complete_k + 1:
            raise ValueError('family_max_candidates_per_family must be at least family_fixed_complete_k + 1 when family loss is enabled')
        if not isinstance(self.family_sampler_drop_remainder, bool):
            raise ValueError('family_sampler_drop_remainder must be a boolean')
        for name in ('family_rank_temperature', 'family_positive_anchor_temperature'):
            if getattr(self, name) <= 0:
                raise ValueError(f'{name} must be > 0')
        for name in ('family_keep_margin', 'family_tail_at3_margin', 'family_tail_at5_margin', 'family_keep_weight', 'family_tail_at3_weight', 'family_tail_at5_weight'):
            if getattr(self, name) < 0:
                raise ValueError(f'{name} must be >= 0')

    def resolved_gradient_accumulation(self, world_size: int) -> int:
        if self.gradient_accumulation_steps is not None:
            return self.gradient_accumulation_steps
        micro_global = self.train_batch_size * max(1, world_size)
        return max(1, round(self.target_global_batch_size / micro_global))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: Dict[str, Any]) -> 'Stage1Config':
        unknown = sorted(set(values) - set(cls.__dataclass_fields__))
        if unknown:
            raise ValueError(f'Unknown config keys: {unknown}')
        return cls(**values)

    def save_json(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding='utf-8')

def load_config(path: Optional[str]) -> Stage1Config:
    if path is None:
        return Stage1Config()
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(config_path)
    text = config_path.read_text(encoding='utf-8')
    if config_path.suffix.lower() == '.json':
        values = json.loads(text)
    else:
        try:
            import yaml
        except ImportError as exc:
            raise RuntimeError('PyYAML is required for YAML configuration files') from exc
        values = yaml.safe_load(text) or {}
    if not isinstance(values, dict):
        raise ValueError('The configuration root must be a mapping')
    return Stage1Config.from_dict(values)
