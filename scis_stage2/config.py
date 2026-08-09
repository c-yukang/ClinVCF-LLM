from __future__ import annotations
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional
ROOT = Path('.')

@dataclass
class Stage2Config:
    stage1_run_dir: str = str(ROOT / 'outputs/stage1')
    checkpoint_dir: Optional[str] = None
    family_dir: str = str(ROOT / 'data/raw/train/family')
    index_dir: str = str(ROOT / 'outputs/stage2/index')
    selection_dir: str = str(ROOT / 'outputs/stage2/selection')
    require_patient_has_variant: bool = True
    deduplicate_records: bool = False
    strict_family_file_match: bool = True
    inference_batch_size: int = 16
    num_workers: int = 0
    pin_memory: bool = True
    ddp_backend: str = 'nccl'
    allow_prompt_version_mismatch: bool = False
    overwrite_index: bool = False
    top_k_negatives: int = 10
    positive_margin: float = 0.05
    margin_space: str = 'probability'
    margin_reference: str = 'best'
    outrank_reference: str = 'best'
    easy_negative_count: int = 5
    easy_pool_bottom_fraction: float = 0.5
    families_without_positive: str = 'topk_and_easy'
    negative_only_top_k: int = 2
    negative_only_easy_count: int = 1
    negative_only_top_fraction: Optional[float] = None
    negative_only_easy_fraction: Optional[float] = None
    random_seed: int = 42
    overwrite_selection: bool = False

    def resolved_checkpoint_dir(self) -> Path:
        if self.checkpoint_dir:
            return Path(self.checkpoint_dir)
        return Path(self.stage1_run_dir) / 'best'

    def validate_common(self, require_family_dir: bool=True) -> None:
        family_dir = Path(self.family_dir)
        if require_family_dir and (not family_dir.is_dir()):
            raise FileNotFoundError(f'Family directory does not exist: {family_dir}')
        if require_family_dir and (not any(family_dir.glob('*.jsonl'))):
            raise FileNotFoundError(f'No JSONL family files found in: {family_dir}')
        if self.inference_batch_size < 1:
            raise ValueError('inference_batch_size must be >= 1')
        if self.num_workers < 0:
            raise ValueError('num_workers must be >= 0')
        if self.top_k_negatives < 0:
            raise ValueError('top_k_negatives must be >= 0')
        if self.positive_margin < 0:
            raise ValueError('positive_margin must be >= 0')
        if self.margin_space not in {'probability', 'logit'}:
            raise ValueError("margin_space must be 'probability' or 'logit'")
        if self.margin_reference not in {'best', 'nearest'}:
            raise ValueError("margin_reference must be 'best' or 'nearest'")
        if self.outrank_reference not in {'best', 'any'}:
            raise ValueError("outrank_reference must be 'best' or 'any'")
        if self.easy_negative_count < 0:
            raise ValueError('easy_negative_count must be >= 0')
        if self.negative_only_top_k < 0:
            raise ValueError('negative_only_top_k must be >= 0')
        if self.negative_only_easy_count < 0:
            raise ValueError('negative_only_easy_count must be >= 0')
        for name in ('negative_only_top_fraction', 'negative_only_easy_fraction'):
            value = getattr(self, name)
            if value is not None and (not 0.0 <= value <= 1.0):
                raise ValueError(f'{name} must be null or in [0, 1]')
        if not 0.0 < self.easy_pool_bottom_fraction <= 1.0:
            raise ValueError('easy_pool_bottom_fraction must be in (0, 1]')
        if self.families_without_positive not in {'exclude', 'topk_and_easy'}:
            raise ValueError("families_without_positive must be 'exclude' or 'topk_and_easy'")

    def validate_for_inference(self) -> None:
        self.validate_common()
        checkpoint = self.resolved_checkpoint_dir()
        required = (checkpoint / 'stage1_config.json', checkpoint / 'classifier.pt', checkpoint / 'adapter_config.json')
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            raise FileNotFoundError('Stage-1 best checkpoint is incomplete or not ready:\n' + '\n'.join(missing))

    def validate_for_selection(self) -> None:
        self.validate_common(False)
        index_dir = Path(self.index_dir)
        required = (index_dir / 'metadata.json', index_dir / 'families')
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise FileNotFoundError('Stage-2 index is incomplete; run inference first:\n' + '\n'.join(missing))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: Dict[str, Any]) -> 'Stage2Config':
        unknown = sorted(set(values) - set(cls.__dataclass_fields__))
        if unknown:
            raise ValueError(f'Unknown Stage-2 config keys: {unknown}')
        return cls(**values)

    def save_json(self, path: str | Path) -> None:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding='utf-8')

def load_stage2_config(path: Optional[str]) -> Stage2Config:
    if path is None:
        return Stage2Config()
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
        raise ValueError('The Stage-2 configuration root must be a mapping')
    return Stage2Config.from_dict(values)
