from __future__ import annotations
import json
import math
import os
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from tqdm import tqdm
from scis_stage1.config import Stage1Config, load_config as load_stage1_config
from scis_stage1.data import EVIDENCE_GROUPS, CandidateCollator, CandidateDataset, StructuredPromptEncoder, candidate_identity, deduplicate_records, filter_patient_carriers, load_jsonl_files, map_binary_labels, safe
from scis_stage1.distributed import DistributedEvalSampler, barrier, cleanup_distributed, gather_objects, initialize_distributed, seed_everything
from scis_stage1.metrics import compute_validation_metrics
from scis_stage1.modeling import build_stage1_model, load_tokenizer

@dataclass(frozen=True)
class InferenceConfig:
    checkpoint_dir: str
    input_paths: Sequence[str]
    output_file: str
    batch_size: int = 16
    num_workers: int = 0
    pin_memory: bool = True
    require_patient_has_variant: bool = True
    deduplicate_records: bool = True
    recursive_directories: bool = False
    allow_prompt_version_mismatch: bool = False
    overwrite: bool = False
    seed: int = 42
    ddp_backend: str = 'nccl'
    masked_evidence_groups: Sequence[str] = ()

    def validate(self) -> None:
        checkpoint = Path(self.checkpoint_dir)
        required = (checkpoint / 'stage1_config.json', checkpoint / 'classifier.pt', checkpoint / 'adapter_config.json')
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            raise FileNotFoundError('Incomplete SCIS checkpoint:\n' + '\n'.join(missing))
        if self.batch_size < 1:
            raise ValueError('batch_size must be >= 1')
        if self.num_workers < 0:
            raise ValueError('num_workers must be >= 0')
        if not self.input_paths:
            raise ValueError('At least one input JSONL file or directory is required')
        unknown_groups = sorted(set(self.masked_evidence_groups) - set(EVIDENCE_GROUPS))
        if unknown_groups:
            raise ValueError(f'Unknown masked evidence groups: {unknown_groups}')

def expand_jsonl_inputs(inputs: Sequence[str], recursive_directories: bool=False) -> List[str]:
    output: List[str] = []
    seen: set[str] = set()
    for text in inputs:
        path = Path(text).expanduser().resolve()
        if path.is_file():
            if path.suffix.lower() != '.jsonl':
                raise ValueError(f'Input file is not JSONL: {path}')
            found = [path]
        elif path.is_dir():
            iterator = path.rglob('*.jsonl') if recursive_directories else path.glob('*.jsonl')
            found = sorted(iterator, key=lambda item: str(item))
            if not found:
                raise FileNotFoundError(f'No JSONL files found in directory: {path}')
        else:
            raise FileNotFoundError(f'Input path does not exist: {path}')
        for item in found:
            normalized = str(item.resolve())
            if normalized not in seen:
                seen.add(normalized)
                output.append(normalized)
    if not output:
        raise ValueError('No JSONL inputs were resolved')
    return output

def _read_metadata(checkpoint: Path) -> Dict[str, Any]:
    for name in ('stage3_metadata.json', 'stage1_metadata.json'):
        path = checkpoint / name
        if path.is_file():
            value = json.loads(path.read_text(encoding='utf-8'))
            if isinstance(value, dict):
                return value
    return {}

def _autocast(config: Stage1Config, device: torch.device):
    if device.type != 'cuda' or config.precision == 'fp32':
        return nullcontext()
    dtype = torch.bfloat16 if config.precision == 'bf16' else torch.float16
    return torch.autocast(device_type='cuda', dtype=dtype)

@torch.inference_mode()
def _predict(model: torch.nn.Module, loader: DataLoader, runtime_config: Stage1Config, context: Any) -> List[Dict[str, Any]]:
    model.eval()
    local: Dict[str, List[Any]] = {'dataset_index': [], 'logit_y1': [], 'score_y1': []}
    if runtime_config.use_y2_head:
        local['logit_y2'] = []
        local['score_y2'] = []
    progress = tqdm(loader, desc='SCIS inference', disable=not context.is_main, dynamic_ncols=True)
    for batch in progress:
        local['dataset_index'].extend(batch['dataset_index'].tolist())
        input_ids = batch['input_ids'].to(context.device, non_blocking=True)
        attention_mask = batch['attention_mask'].to(context.device, non_blocking=True)
        cls_index = batch['cls_index'].to(context.device, non_blocking=True)
        with _autocast(runtime_config, context.device):
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, cls_index=cls_index)
        logits_y1 = outputs['logits_y1'].float().cpu()
        local['logit_y1'].extend(logits_y1.tolist())
        local['score_y1'].extend(torch.sigmoid(logits_y1).tolist())
        if runtime_config.use_y2_head:
            logits_y2 = outputs.get('logits_y2')
            if logits_y2 is None:
                raise RuntimeError('Dual-head checkpoint did not return logits_y2')
            logits_y2 = logits_y2.float().cpu()
            local['logit_y2'].extend(logits_y2.tolist())
            local['score_y2'].extend(torch.sigmoid(logits_y2).tolist())
        elif 'logits_y2' in outputs:
            raise RuntimeError('Single-head checkpoint unexpectedly returned logits_y2')
    rows: List[Dict[str, Any]] = []
    for payload in gather_objects(local, context):
        for offset in range(len(payload['dataset_index'])):
            rows.append({key: payload[key][offset] for key in payload})
    rows.sort(key=lambda row: int(row['dataset_index']))
    indices = [int(row['dataset_index']) for row in rows]
    if indices != list(range(len(indices))):
        raise RuntimeError('Distributed inference did not produce each dataset index exactly once')
    return rows

def _conservative_ranks(records: Sequence[Mapping[str, Any]], scores: Sequence[float]) -> Dict[int, int]:
    grouped: Dict[str, List[int]] = defaultdict(list)
    for (index, record) in enumerate(records):
        grouped[safe(record.get('family_id'))].append(index)
    ranks: Dict[int, int] = {}
    for indices in grouped.values():
        score_groups: Dict[float, List[int]] = defaultdict(list)
        for index in indices:
            score_groups[float(scores[index])].append(index)
        occupied = 0
        for score in sorted(score_groups, reverse=True):
            tied = score_groups[score]
            occupied += len(tied)
            for index in tied:
                ranks[index] = occupied
    return ranks

def _prediction_rows(records: Sequence[Mapping[str, Any]], predictions: Sequence[Mapping[str, Any]], y2_positive_min_value: float, use_y2_head: bool) -> List[Dict[str, Any]]:
    if len(records) != len(predictions):
        raise RuntimeError('Record/prediction length mismatch')
    p1 = [float(row['score_y1']) for row in predictions]
    ranks_y1 = _conservative_ranks(records, p1)
    p2 = [float(row['score_y2']) for row in predictions] if use_y2_head else []
    ranks_y2 = _conservative_ranks(records, p2) if use_y2_head else {}
    output: List[Dict[str, Any]] = []
    for (index, (record, prediction)) in enumerate(zip(records, predictions)):
        if int(prediction['dataset_index']) != index:
            raise RuntimeError('Prediction order does not match source records')
        variant = record.get('variant', {}) or {}
        labels = record.get('labels', {}) or {}
        (y1, y2) = map_binary_labels(record, y2_positive_min_value)
        row = {'index': index, 'family_id': safe(record.get('family_id')), 'patient_id': record.get('patient_id'), 'candidate_id': candidate_identity(record), 'y1': int(y1), 'y2': int(y2), 'logit_y1': float(prediction['logit_y1']), 'score_y1': p1[index], 'p1': p1[index], 'rank_y1': ranks_y1[index], 'rank_in_family': ranks_y1[index], 'gene': variant.get('gene'), 'transcript': variant.get('transcript'), 'hgvs_c': variant.get('hgvs_c'), 'hgvs_p': variant.get('hgvs_p'), 'variant_name': variant.get('variant_name'), 'compound_candidate': labels.get('compound_candidate'), 'result_index': labels.get('result_index'), 'remark': labels.get('remark'), 'source_file': record.get('_source_file'), 'source_line': record.get('_source_line')}
        if use_y2_head:
            row.update({'logit_y2': float(prediction['logit_y2']), 'score_y2': p2[index], 'p2': p2[index], 'rank_y2': ranks_y2[index]})
        output.append(row)
    return output

def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)

def _atomic_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')
    temporary.replace(path)

def run_inference(config: InferenceConfig) -> Dict[str, Any] | None:
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    config.validate()
    context = initialize_distributed(config.ddp_backend)
    try:
        output = Path(config.output_file).expanduser().resolve()
        output_error = None
        if context.is_main and output.exists() and (not config.overwrite):
            output_error = f'Output already exists: {output}. Use --overwrite or a new path.'
        if context.enabled:
            payload = [output_error]
            dist.broadcast_object_list(payload, src=0)
            output_error = payload[0]
        if output_error:
            raise FileExistsError(output_error)
        checkpoint = Path(config.checkpoint_dir).expanduser().resolve()
        stage1_config = load_stage1_config(str(checkpoint / 'stage1_config.json'))
        runtime_config = replace(stage1_config, gradient_checkpointing=False)
        if not Path(runtime_config.model_name_or_path).exists():
            raise FileNotFoundError(f'Base model does not exist: {runtime_config.model_name_or_path}')
        seed_everything(config.seed, context.rank, deterministic=False)
        tokenizer = load_tokenizer(runtime_config, str(checkpoint))
        prompt_encoder = StructuredPromptEncoder(tokenizer=tokenizer, max_length=runtime_config.max_length, cls_token=runtime_config.cls_token, include_fewshots=runtime_config.include_fewshots, case_head_fraction=runtime_config.case_head_fraction, readout_mode=runtime_config.readout_mode)
        checkpoint_metadata = _read_metadata(checkpoint)
        saved_prompt_version = checkpoint_metadata.get('prompt_version')
        if saved_prompt_version and saved_prompt_version != prompt_encoder.prompt_version and (not config.allow_prompt_version_mismatch):
            raise ValueError(f'Prompt version mismatch: checkpoint uses {saved_prompt_version!r}, current code builds {prompt_encoder.prompt_version!r}')
        input_files = expand_jsonl_inputs(config.input_paths, config.recursive_directories)
        raw_records = load_jsonl_files(input_files)
        records = raw_records
        removed_noncarriers = 0
        removed_duplicates = 0
        if config.require_patient_has_variant:
            (records, removed_noncarriers) = filter_patient_carriers(records)
        if config.deduplicate_records:
            (records, removed_duplicates) = deduplicate_records(records, runtime_config.y2_positive_min_value)
        if not records:
            raise ValueError('No records remain after filtering')
        dataset = CandidateDataset(records, prompt_encoder, runtime_config.y2_positive_min_value, fixed_masked_evidence_groups=config.masked_evidence_groups)
        sampler = DistributedEvalSampler(dataset, context.rank, context.world_size) if context.enabled else None
        loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=False, sampler=sampler, num_workers=config.num_workers, pin_memory=config.pin_memory and context.device.type == 'cuda', persistent_workers=config.num_workers > 0, collate_fn=CandidateCollator(tokenizer.pad_token_id))
        model = build_stage1_model(runtime_config, tokenizer, context.device, str(checkpoint))
        model.requires_grad_(False)
        model.to(context.device)
        predictions = _predict(model, loader, runtime_config, context)
        barrier(context)
        if not context.is_main:
            return None
        rows = _prediction_rows(records, predictions, runtime_config.y2_positive_min_value, runtime_config.use_y2_head)
        metrics = compute_validation_metrics(family_ids=[row['family_id'] for row in rows], candidate_ids=[row['candidate_id'] for row in rows], labels_y1=[row['y1'] for row in rows], scores_y1=[row['score_y1'] for row in rows], labels_y2=[row['y2'] for row in rows] if runtime_config.use_y2_head else None, scores_y2=[row['score_y2'] for row in rows] if runtime_config.use_y2_head else None)
        safe_metrics = {key: value if math.isfinite(float(value)) else None for (key, value) in metrics.items()}
        summary = {'created_at_utc': datetime.now(timezone.utc).isoformat(), 'checkpoint': str(checkpoint), 'checkpoint_epoch': checkpoint_metadata.get('epoch'), 'prompt_version': prompt_encoder.prompt_version, 'classifier_architecture': 'dual_y1_y2_head' if runtime_config.use_y2_head else 'single_y1_head', 'input_files': input_files, 'input': {'raw_records': len(raw_records), 'kept_records': len(records), 'removed_patient_noncarriers': removed_noncarriers, 'removed_duplicates': removed_duplicates, 'families': len({row['family_id'] for row in rows})}, 'score_semantics': {'primary': 'score_y1 = sigmoid(logit_y1)', 'rank_ties': 'final occupied rank within tied score block', 'threshold_used_for_ranking': False}, 'metrics': safe_metrics, 'predictions_file': str(output)}
        if runtime_config.use_y2_head:
            summary['score_semantics']['auxiliary'] = 'score_y2 = sigmoid(logit_y2)'
        _atomic_jsonl(output, rows)
        _atomic_json(output.with_suffix(output.suffix + '.summary.json'), summary)
        print(f"[SCIS inference] checkpoint={checkpoint} records={len(rows)} families={summary['input']['families']} output={output}")
        return summary
    finally:
        cleanup_distributed(context)
