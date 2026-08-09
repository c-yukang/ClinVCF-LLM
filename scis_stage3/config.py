from __future__ import annotations
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence
ROOT = Path('.')
DEFAULT_STAGE1_RUN = ROOT / 'outputs/stage1'
DEFAULT_STAGE2_RUN = ROOT / 'outputs/stage2'

@dataclass
class Stage3Config:
    variant: str = 'A'
    initialization_mode: str = 'stage1_checkpoint'
    stage1_run_dir: str = str(DEFAULT_STAGE1_RUN)
    checkpoint_dir: Optional[str] = None
    base_stage1_config_file: Optional[str] = None
    train_files: Optional[Sequence[str]] = None
    selection_file: str = str(DEFAULT_STAGE2_RUN / 'selection/selected_records.jsonl')
    output_dir: str = str(ROOT / 'outputs/stage3')
    overwrite_output_dir: bool = False
    require_patient_has_variant: bool = True
    deduplicate_train_records: bool = True
    deduplicate_validation_records: bool = True
    require_disjoint_families: bool = True
    allow_prompt_version_mismatch: bool = False
    allow_stage2_checkpoint_mismatch: bool = False
    validation_files: Optional[Sequence[str]] = None
    skip_validation: bool = False
    train_batch_size: int = 8
    eval_batch_size: int = 16
    target_global_batch_size: int = 128
    gradient_accumulation_steps: Optional[int] = None
    max_candidates_per_family: int = 8
    negative_only_max_candidates: int = 3
    negative_only_family_ratio: float = 0.25
    family_sampler_drop_remainder: bool = True
    epochs: int = 2
    lora_learning_rate: float = 2e-05
    cls_learning_rate: float = 5e-05
    classifier_learning_rate: float = 5e-05
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    max_grad_norm: float = 1.0
    use_y2_head: Optional[bool] = None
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
    family_rank_loss_type: str = 'complete_recovery'
    family_rank_margin: float = 0.1
    family_rank_temperature: float = 1.0
    positive_anchor_temperature: float = 0.5
    family_rank_weight_warmup_ratio: float = 0.0
    family_keep_margin: float = 0.1
    family_tail_margin: float = 0.2
    family_tail_at3_margin: float = 0.2
    family_tail_at5_margin: float = 0.2
    family_keep_weight: float = 0.5
    family_tail_at3_weight: float = 0.6
    family_tail_at5_weight: float = 0.4
    family_fixed_complete_k: int = 5
    family_rotation_max_negative_rank: int = 20
    family_negative_sampling: str = 'stage2_topk'
    family_stream_schedule: str = 'legacy'
    evidence_dropout_probability: float = 0.0
    evidence_dropout_groups: Sequence[str] = ('disease', 'variant_annotation', 'segregation', 'phenotype')
    selection_metric: str = 'family_complete_mrr_y1'
    selection_mode: str = 'max'
    selection_top1_guard_max_family_drop: Optional[int] = None
    evaluate_before_training: bool = True
    early_stopping_patience: int = 0
    save_every_epoch: bool = True
    save_best_checkpoint: bool = True
    seed: int = 42
    precision: Optional[str] = None
    allow_tf32: bool = True
    deterministic: bool = False
    num_workers: int = 0
    pin_memory: bool = True
    log_every_steps: int = 10
    log_window_batches: int = 20
    ddp_backend: str = 'nccl'

    def resolved_checkpoint_dir(self) -> Path:
        return Path(self.checkpoint_dir) if self.checkpoint_dir else Path(self.stage1_run_dir) / 'best'

    def resolved_accumulation(self, world_size: int) -> int:
        if self.gradient_accumulation_steps is not None:
            return self.gradient_accumulation_steps
        per_rank = self.train_batch_size if self.variant in {'A', 'B2', 'B3'} else self.max_candidates_per_family
        return max(1, round(self.target_global_batch_size / (per_rank * max(1, world_size))))

    def validate(self, require_inputs: bool=True) -> None:
        self.variant = self.variant.upper()
        if self.variant not in {'A', 'B', 'B2', 'B3'}:
            raise ValueError('variant must be A, B, B2, or B3')
        if self.initialization_mode not in {'stage1_checkpoint', 'base_model'}:
            raise ValueError('initialization_mode must be stage1_checkpoint or base_model')
        if isinstance(self.train_files, (str, bytes)):
            raise ValueError('train_files must be a sequence, not one string')
        if isinstance(self.validation_files, (str, bytes)):
            raise ValueError('validation_files must be a sequence, not one string')
        if not isinstance(self.skip_validation, bool):
            raise ValueError('skip_validation must be a boolean')
        if require_inputs:
            if self.initialization_mode == 'stage1_checkpoint':
                checkpoint = self.resolved_checkpoint_dir()
                required_checkpoint = (checkpoint / 'stage1_config.json', checkpoint / 'classifier.pt', checkpoint / 'adapter_config.json')
                missing = [str(path) for path in required_checkpoint if not path.is_file()]
                if missing:
                    raise FileNotFoundError('Stage-1 best checkpoint is incomplete or not ready:\n' + '\n'.join(missing))
            else:
                if not self.base_stage1_config_file:
                    raise ValueError('base_model initialization requires base_stage1_config_file')
                if not Path(self.base_stage1_config_file).is_file():
                    raise FileNotFoundError('Base Stage-1 config is not ready: ' + self.base_stage1_config_file)
            training_inputs = list(self.train_files or ())
            if training_inputs:
                for path_text in training_inputs:
                    path = Path(path_text)
                    if not path.exists():
                        raise FileNotFoundError('Stage-3 training input is not ready: ' + str(path))
                    if path.is_dir() and (not any(path.glob('*.jsonl'))):
                        raise ValueError('Stage-3 training directory has no top-level JSONL files: ' + str(path))
            elif not Path(self.selection_file).is_file():
                raise FileNotFoundError('Stage-2 selected_records.jsonl is not ready: ' + self.selection_file)
            for path_text in self.validation_files or ():
                path = Path(path_text)
                if not path.exists():
                    raise FileNotFoundError('Stage-3 validation input is not ready: ' + str(path))
                if path.is_dir() and (not any(path.glob('*.jsonl'))):
                    raise ValueError('Stage-3 validation directory has no top-level JSONL files: ' + str(path))
        if self.train_batch_size < 1 or self.eval_batch_size < 1:
            raise ValueError('train/eval batch sizes must be >= 1')
        if self.target_global_batch_size < 1:
            raise ValueError('target_global_batch_size must be >= 1')
        if self.gradient_accumulation_steps is not None and self.gradient_accumulation_steps < 1:
            raise ValueError('gradient_accumulation_steps must be >= 1')
        if self.max_candidates_per_family < 2:
            raise ValueError('max_candidates_per_family must be >= 2')
        if self.negative_only_max_candidates < 1:
            raise ValueError('negative_only_max_candidates must be >= 1')
        if not 0.0 <= self.negative_only_family_ratio <= 1.0:
            raise ValueError('negative_only_family_ratio must be in [0, 1]')
        if self.epochs < 1:
            raise ValueError('epochs must be >= 1')
        for name in ('lora_learning_rate', 'cls_learning_rate', 'classifier_learning_rate'):
            if getattr(self, name) <= 0:
                raise ValueError(f'{name} must be > 0')
        if not 0.0 <= self.warmup_ratio < 1.0:
            raise ValueError('warmup_ratio must be in [0, 1)')
        if self.y2_loss_scope not in {'all', 'y1_positive'}:
            raise ValueError('y2_loss_scope must be all or y1_positive')
        if self.use_y2_head is not None and (not isinstance(self.use_y2_head, bool)):
            raise ValueError('use_y2_head must be null, true, or false')
        if self.loss_weight_y1 < 0 or self.loss_weight_y2 < 0:
            raise ValueError('loss weights must be >= 0')
        if self.use_y2_head is False and self.loss_weight_y2 != 0.0:
            raise ValueError('use_y2_head=false requires loss_weight_y2=0 because the Stage-1 architecture has no y2 logits')
        if self.family_rank_loss_weight < 0:
            raise ValueError('family_rank_loss_weight must be >= 0')
        if self.family_rank_loss_type not in {'complete_recovery', 'soft_best', 'topk_dual_anchor', 'smooth_topk_dual_anchor'}:
            raise ValueError('family_rank_loss_type must be complete_recovery, soft_best, topk_dual_anchor, or smooth_topk_dual_anchor')
        if self.family_rank_temperature <= 0 or self.positive_anchor_temperature <= 0:
            raise ValueError('rank temperatures must be > 0')
        if not 0.0 <= self.family_rank_weight_warmup_ratio < 1.0:
            raise ValueError('family_rank_weight_warmup_ratio must be in [0, 1)')
        for name in ('family_keep_margin', 'family_tail_margin', 'family_tail_at3_margin', 'family_tail_at5_margin', 'family_keep_weight', 'family_tail_at3_weight', 'family_tail_at5_weight'):
            if getattr(self, name) < 0:
                raise ValueError(f'{name} must be >= 0')
        if self.family_tail_at3_weight + self.family_tail_at5_weight <= 0:
            raise ValueError('At least one dual-stream tail weight must be > 0')
        if self.family_fixed_complete_k < 1:
            raise ValueError('family_fixed_complete_k must be >= 1')
        if self.family_rotation_max_negative_rank < self.family_fixed_complete_k:
            raise ValueError('family_rotation_max_negative_rank must be >= family_fixed_complete_k')
        if self.family_negative_sampling not in {'stage2_topk', 'random'}:
            raise ValueError('family_negative_sampling must be stage2_topk or random')
        if self.family_stream_schedule not in {'legacy', 'even'}:
            raise ValueError('family_stream_schedule must be legacy or even')
        if self.max_candidates_per_family < self.family_fixed_complete_k + 1:
            raise ValueError('max_candidates_per_family must be at least family_fixed_complete_k + 1 so the boundary negative is present')
        if not 0.0 <= self.evidence_dropout_probability <= 1.0:
            raise ValueError('evidence_dropout_probability must be in [0, 1]')
        allowed_evidence_groups = {'disease', 'variant_annotation', 'segregation', 'phenotype'}
        unknown_evidence_groups = sorted(set(self.evidence_dropout_groups) - allowed_evidence_groups)
        if unknown_evidence_groups:
            raise ValueError(f'Unknown evidence_dropout_groups: {unknown_evidence_groups}')
        if self.evidence_dropout_probability > 0 and (not self.evidence_dropout_groups):
            raise ValueError('evidence_dropout_groups cannot be empty when dropout is enabled')
        if self.variant == 'A' and self.family_rank_loss_weight != 0:
            raise ValueError('Stage3-A requires family_rank_loss_weight=0')
        if self.variant in {'B2', 'B3'}:
            expected_loss_type = 'topk_dual_anchor' if self.variant == 'B2' else 'smooth_topk_dual_anchor'
            if self.family_rank_loss_type != expected_loss_type:
                raise ValueError(f'Stage3-{self.variant} requires family_rank_loss_type={expected_loss_type}')
            if self.family_rank_loss_weight <= 0:
                raise ValueError(f'Stage3-{self.variant} requires family_rank_loss_weight > 0')
            if self.negative_only_family_ratio != 0:
                raise ValueError(f'Stage3-{self.variant} family stream contains positive families only; set negative_only_family_ratio=0. Negative-only families remain in the unchanged candidate stream.')
            if self.family_fixed_complete_k != 5:
                raise ValueError(f'The current {self.variant} dual-anchor objective targets Complete@3 and Complete@5, so family_fixed_complete_k must be 5')
        if self.variant == 'B3' and self.max_candidates_per_family != self.family_fixed_complete_k + 1:
            raise ValueError('Stage3-B3 removes loss-inactive rotating negatives; set max_candidates_per_family=family_fixed_complete_k+1 (6).')
        if self.selection_mode not in {'max', 'min'}:
            raise ValueError('selection_mode must be max or min')
        if self.selection_top1_guard_max_family_drop is not None and self.selection_top1_guard_max_family_drop < 0:
            raise ValueError('selection_top1_guard_max_family_drop must be >= 0')
        if self.selection_top1_guard_max_family_drop is not None and (not self.evaluate_before_training):
            raise ValueError('The Top-1 checkpoint guard requires evaluate_before_training=true')
        if self.skip_validation:
            if self.validation_files:
                raise ValueError('skip_validation=true requires validation_files to be empty')
            if self.evaluate_before_training:
                raise ValueError('skip_validation=true requires evaluate_before_training=false')
            if not self.save_every_epoch:
                raise ValueError('skip_validation=true requires save_every_epoch=true')
            if self.save_best_checkpoint:
                raise ValueError('skip_validation=true requires save_best_checkpoint=false')
            if self.early_stopping_patience != 0:
                raise ValueError('skip_validation=true requires early_stopping_patience=0')
            if self.selection_top1_guard_max_family_drop is not None:
                raise ValueError('skip_validation=true requires selection_top1_guard_max_family_drop=null')
        if self.precision is not None and self.precision not in {'bf16', 'fp16', 'fp32'}:
            raise ValueError('precision must be null, bf16, fp16, or fp32')
        if self.num_workers < 0:
            raise ValueError('num_workers must be >= 0')
        if self.log_window_batches < 1:
            raise ValueError('log_window_batches must be >= 1')

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: Dict[str, Any]) -> 'Stage3Config':
        unknown = sorted(set(values) - set(cls.__dataclass_fields__))
        if unknown:
            raise ValueError(f'Unknown Stage-3 config keys: {unknown}')
        return cls(**values)

    def save_json(self, path: str | Path) -> None:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding='utf-8')

def load_stage3_config(path: Optional[str]) -> Stage3Config:
    if path is None:
        return Stage3Config()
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
            raise RuntimeError('PyYAML is required for Stage-3 YAML files') from exc
        values = yaml.safe_load(text) or {}
    if not isinstance(values, dict):
        raise ValueError('The Stage-3 configuration root must be a mapping')
    return Stage3Config.from_dict(values)
