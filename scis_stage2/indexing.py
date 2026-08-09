from __future__ import annotations
import copy
import json
import logging
import os
import shutil
from collections import defaultdict
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from tqdm import tqdm
from scis_stage1.config import load_config as load_stage1_config
from scis_stage1.data import CandidateCollator, CandidateDataset, StructuredPromptEncoder, candidate_identity, deduplicate_records, filter_patient_carriers, load_jsonl_files, map_binary_labels, safe
from scis_stage1.distributed import DistributedEvalSampler, barrier, cleanup_distributed, gather_objects, initialize_distributed, seed_everything
from scis_stage1.modeling import build_stage1_model, load_tokenizer
from .config import Stage2Config
LOGGER = logging.getLogger('scis_stage2.indexing')

def _configure_logging(rank: int) -> None:
    if logging.getLogger().handlers:
        return
    logging.basicConfig(level=logging.INFO if rank == 0 else logging.WARNING, format='%(asctime)s | %(levelname)s | %(message)s')

def _atomic_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')
    temporary.replace(path)

def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)

def _record_id(record: Mapping[str, Any]) -> str:
    family_id = safe(record.get('family_id'))
    source_line = int(record.get('_source_line', 0))
    return f'{family_id}:{source_line:06d}'

def _family_paths(family_dir: str | Path) -> List[Path]:
    return sorted(Path(family_dir).glob('*.jsonl'), key=lambda path: path.name)

def _load_family_records(config: Stage2Config, y2_positive_min_value: float) -> tuple[List[Dict[str, Any]], Dict[str, int]]:
    paths = _family_paths(config.family_dir)
    records = load_jsonl_files([str(path) for path in paths])
    raw_count = len(records)
    if config.strict_family_file_match:
        mismatches = []
        for record in records:
            expected = Path(record['_source_file']).stem
            actual = safe(record.get('family_id'))
            if expected != actual:
                mismatches.append(f"{record['_source_file']}:{record['_source_line']} expected={expected} actual={actual}")
        if mismatches:
            raise ValueError('Family file/name mismatch detected:\n' + '\n'.join(mismatches[:20]))
    removed_noncarriers = 0
    if config.require_patient_has_variant:
        (records, removed_noncarriers) = filter_patient_carriers(records)
    removed_duplicates = 0
    if config.deduplicate_records:
        (records, removed_duplicates) = deduplicate_records(records, y2_positive_min_value)
    for record in records:
        record['_stage2_record_id'] = _record_id(record)
    if len({record['_stage2_record_id'] for record in records}) != len(records):
        raise RuntimeError('Stage-2 record IDs are not unique')
    counts = {'family_files': len(paths), 'raw_records': raw_count, 'kept_records': len(records), 'removed_patient_noncarriers': removed_noncarriers, 'removed_duplicates': removed_duplicates}
    return (records, counts)

def _autocast(stage1_config: Any, device: torch.device):
    if device.type != 'cuda' or stage1_config.precision == 'fp32':
        return nullcontext()
    dtype = torch.bfloat16 if stage1_config.precision == 'bf16' else torch.float16
    return torch.autocast(device_type='cuda', dtype=dtype)

@torch.inference_mode()
def _infer_predictions(model: torch.nn.Module, loader: DataLoader, stage1_config: Any, context: Any) -> List[Dict[str, float | int]]:
    model.eval()
    local: Dict[str, List[Any]] = {'dataset_index': [], 'logit_y1': [], 'score_y1': []}
    if stage1_config.use_y2_head:
        local['logit_y2'] = []
        local['score_y2'] = []
    progress = tqdm(loader, desc='Stage 2 full-family inference', disable=not context.is_main, dynamic_ncols=True)
    for batch in progress:
        dataset_indices = batch['dataset_index'].tolist()
        input_ids = batch['input_ids'].to(context.device, non_blocking=True)
        attention_mask = batch['attention_mask'].to(context.device, non_blocking=True)
        cls_index = batch['cls_index'].to(context.device, non_blocking=True)
        with _autocast(stage1_config, context.device):
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, cls_index=cls_index)
        logits_y1 = outputs['logits_y1'].float().cpu()
        local['dataset_index'].extend(dataset_indices)
        local['logit_y1'].extend(logits_y1.tolist())
        local['score_y1'].extend(torch.sigmoid(logits_y1).tolist())
        if stage1_config.use_y2_head:
            logits_y2 = outputs.get('logits_y2')
            if logits_y2 is None:
                raise RuntimeError('Dual-head checkpoint did not return logits_y2')
            logits_y2 = logits_y2.float().cpu()
            local['logit_y2'].extend(logits_y2.tolist())
            local['score_y2'].extend(torch.sigmoid(logits_y2).tolist())
        elif 'logits_y2' in outputs:
            raise RuntimeError('Single-head checkpoint unexpectedly returned logits_y2')
    gathered = gather_objects(local, context)
    rows: List[Dict[str, float | int]] = []
    for payload in gathered:
        for offset in range(len(payload['dataset_index'])):
            rows.append({key: payload[key][offset] for key in payload})
    rows.sort(key=lambda row: int(row['dataset_index']))
    indices = [int(row['dataset_index']) for row in rows]
    if len(indices) != len(set(indices)):
        raise RuntimeError('Distributed inference produced duplicate dataset indices')
    if indices != list(range(len(indices))):
        raise RuntimeError('Distributed inference did not cover every dataset index')
    return rows

def _nearest_distance(value: float, references: Sequence[float]) -> float | None:
    if not references:
        return None
    return min((abs(value - reference) for reference in references))

def _rank_records(records: Sequence[Dict[str, Any]], predictions: Sequence[Mapping[str, Any]], y2_positive_min_value: float) -> tuple[Dict[str, List[Dict[str, Any]]], List[Dict[str, Any]]]:
    if len(records) != len(predictions):
        raise ValueError('Record/prediction length mismatch')
    has_y2_head = all(('logit_y2' in prediction and 'score_y2' in prediction for prediction in predictions))
    if has_y2_head != any(('logit_y2' in prediction or 'score_y2' in prediction for prediction in predictions)):
        raise ValueError('Predictions must consistently include or omit y2 outputs')
    entries: List[Dict[str, Any]] = []
    for (dataset_index, (record, prediction)) in enumerate(zip(records, predictions)):
        if int(prediction['dataset_index']) != dataset_index:
            raise RuntimeError('Prediction order does not match source records')
        (y1, y2) = map_binary_labels(record, y2_positive_min_value)
        entry = {'dataset_index': dataset_index, 'record': record, 'record_id': record['_stage2_record_id'], 'candidate_id': candidate_identity(record), 'family_id': safe(record.get('family_id')), 'y1': int(y1), 'y2': int(y2), 'logit_y1': float(prediction['logit_y1']), 'score_y1': float(prediction['score_y1'])}
        if has_y2_head:
            entry['logit_y2'] = float(prediction['logit_y2'])
            entry['score_y2'] = float(prediction['score_y2'])
        entries.append(entry)
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for entry in entries:
        grouped[entry['family_id']].append(entry)
    indexed_by_family: Dict[str, List[Dict[str, Any]]] = {}
    summaries: List[Dict[str, Any]] = []
    for family_id in sorted(grouped):
        family_entries = grouped[family_id]
        ranked_y1 = sorted(family_entries, key=lambda row: (-row['score_y1'], row['candidate_id'], row['record_id']))
        rank_y1 = {row['record_id']: rank for (rank, row) in enumerate(ranked_y1, 1)}
        rank_y2 = {}
        if has_y2_head:
            ranked_y2 = sorted(family_entries, key=lambda row: (-row['score_y2'], row['candidate_id'], row['record_id']))
            rank_y2 = {row['record_id']: rank for (rank, row) in enumerate(ranked_y2, 1)}
        negatives_y1 = [row for row in ranked_y1 if row['y1'] == 0]
        negative_rank_y1 = {row['record_id']: rank for (rank, row) in enumerate(negatives_y1, 1)}
        positives_y1 = [row for row in ranked_y1 if row['y1'] == 1]
        positive_scores = [row['score_y1'] for row in positives_y1]
        positive_logits = [row['logit_y1'] for row in positives_y1]
        positive_ranks = [rank_y1[row['record_id']] for row in positives_y1]
        best_positive_rank = min(positive_ranks) if positive_ranks else None
        worst_positive_rank = max(positive_ranks) if positive_ranks else None
        best_positive_score = max(positive_scores) if positive_scores else None
        lowest_positive_score = min(positive_scores) if positive_scores else None
        best_positive_logit = max(positive_logits) if positive_logits else None
        lowest_positive_logit = min(positive_logits) if positive_logits else None
        family_rows: List[Dict[str, Any]] = []
        for entry in ranked_y1:
            original = {key: copy.deepcopy(value) for (key, value) in entry['record'].items() if not key.startswith('_')}
            current_rank = rank_y1[entry['record_id']]
            metadata = {'record_id': entry['record_id'], 'candidate_id': entry['candidate_id'], 'dataset_index': entry['dataset_index'], 'source_file': entry['record'].get('_source_file'), 'source_line': entry['record'].get('_source_line'), 'y1': entry['y1'], 'y2': entry['y2'], 'logit_y1': entry['logit_y1'], 'score_y1': entry['score_y1'], 'rank_y1': current_rank, 'negative_rank_y1': negative_rank_y1.get(entry['record_id']), 'family_candidate_count': len(family_entries), 'family_positive_count_y1': len(positives_y1), 'best_positive_rank_y1': best_positive_rank, 'worst_positive_rank_y1': worst_positive_rank, 'best_positive_score_y1': best_positive_score, 'lowest_positive_score_y1': lowest_positive_score, 'best_positive_logit_y1': best_positive_logit, 'lowest_positive_logit_y1': lowest_positive_logit, 'margin_below_best_positive_probability': best_positive_score - entry['score_y1'] if best_positive_score is not None else None, 'margin_below_best_positive_logit': best_positive_logit - entry['logit_y1'] if best_positive_logit is not None else None, 'distance_to_nearest_positive_probability': _nearest_distance(entry['score_y1'], positive_scores), 'distance_to_nearest_positive_logit': _nearest_distance(entry['logit_y1'], positive_logits), 'outranks_best_positive': bool(entry['y1'] == 0 and best_positive_rank is not None and (current_rank < best_positive_rank)), 'outranks_any_positive': bool(entry['y1'] == 0 and worst_positive_rank is not None and (current_rank < worst_positive_rank))}
            if has_y2_head:
                metadata.update({'logit_y2': entry['logit_y2'], 'score_y2': entry['score_y2'], 'rank_y2': rank_y2[entry['record_id']]})
            original['_stage2'] = metadata
            family_rows.append(original)
        indexed_by_family[family_id] = family_rows
        summaries.append({'family_id': family_id, 'candidate_count': len(family_entries), 'positive_count_y1': len(positives_y1), 'positive_count_y2': sum((entry['y2'] for entry in family_entries)), 'has_y1_positive': bool(positives_y1), 'best_positive_rank_y1': best_positive_rank, 'worst_positive_rank_y1': worst_positive_rank, 'best_positive_score_y1': best_positive_score, 'lowest_positive_score_y1': lowest_positive_score, 'negatives_ahead_of_best_positive': sum((row['_stage2']['outranks_best_positive'] for row in family_rows)), 'negatives_ahead_of_any_positive': sum((row['_stage2']['outranks_any_positive'] for row in family_rows)), 'top_candidate_is_positive': bool(ranked_y1[0]['y1']), 'top_candidate_score_y1': ranked_y1[0]['score_y1'], 'top_candidate_id': ranked_y1[0]['candidate_id']})
    return (indexed_by_family, summaries)

def _compact_row(record: Mapping[str, Any]) -> Dict[str, Any]:
    variant = record.get('variant', {}) or {}
    stage2 = record['_stage2']
    row = {'family_id': record.get('family_id'), 'patient_id': record.get('patient_id'), 'record_id': stage2['record_id'], 'candidate_id': stage2['candidate_id'], 'gene': variant.get('gene'), 'transcript': variant.get('transcript'), 'hgvs_c': variant.get('hgvs_c'), 'hgvs_p': variant.get('hgvs_p'), 'source_file': stage2['source_file'], 'source_line': stage2['source_line'], 'y1': stage2['y1'], 'y2': stage2['y2'], 'logit_y1': stage2['logit_y1'], 'score_y1': stage2['score_y1'], 'rank_y1': stage2['rank_y1'], 'negative_rank_y1': stage2['negative_rank_y1'], 'best_positive_rank_y1': stage2['best_positive_rank_y1'], 'margin_below_best_positive_probability': stage2['margin_below_best_positive_probability'], 'margin_below_best_positive_logit': stage2['margin_below_best_positive_logit'], 'distance_to_nearest_positive_probability': stage2['distance_to_nearest_positive_probability'], 'distance_to_nearest_positive_logit': stage2['distance_to_nearest_positive_logit'], 'outranks_best_positive': stage2['outranks_best_positive'], 'outranks_any_positive': stage2['outranks_any_positive']}
    for key in ('logit_y2', 'score_y2', 'rank_y2'):
        if key in stage2:
            row[key] = stage2[key]
    return row

def _prepare_output_dir(path: Path, overwrite: bool) -> None:
    if path.exists() and any(path.iterdir()):
        if not overwrite:
            raise FileExistsError(f'Stage-2 index directory is not empty: {path}. Use a new index_dir or explicitly set overwrite_index=true.')
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)

def build_family_index(config: Stage2Config) -> Dict[str, Any] | None:
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    config.validate_for_inference()
    context = initialize_distributed(config.ddp_backend)
    _configure_logging(context.rank)
    index_dir = Path(config.index_dir)
    try:
        output_error = None
        if context.is_main:
            try:
                _prepare_output_dir(index_dir, config.overwrite_index)
            except Exception as exc:
                output_error = f'{type(exc).__name__}: {exc}'
        if context.enabled:
            payload = [output_error]
            dist.broadcast_object_list(payload, src=0)
            output_error = payload[0]
        if output_error:
            raise RuntimeError(output_error)
        barrier(context)
        checkpoint_dir = config.resolved_checkpoint_dir().resolve()
        stage1_config = load_stage1_config(str(checkpoint_dir / 'stage1_config.json'))
        stage1_config.validate()
        seed_everything(config.random_seed, context.rank, deterministic=False)
        tokenizer = load_tokenizer(stage1_config, str(checkpoint_dir))
        prompt_encoder = StructuredPromptEncoder(tokenizer=tokenizer, max_length=stage1_config.max_length, cls_token=stage1_config.cls_token, include_fewshots=stage1_config.include_fewshots, case_head_fraction=stage1_config.case_head_fraction, readout_mode=stage1_config.readout_mode)
        checkpoint_metadata_path = checkpoint_dir / 'stage1_metadata.json'
        checkpoint_metadata = json.loads(checkpoint_metadata_path.read_text(encoding='utf-8')) if checkpoint_metadata_path.is_file() else {}
        saved_prompt_version = checkpoint_metadata.get('prompt_version')
        if saved_prompt_version and saved_prompt_version != prompt_encoder.prompt_version and (not config.allow_prompt_version_mismatch):
            raise ValueError(f'Prompt version mismatch: checkpoint uses {saved_prompt_version!r}, current code builds {prompt_encoder.prompt_version!r}. Restore the matching prompt template or explicitly set allow_prompt_version_mismatch=true.')
        (records, input_counts) = _load_family_records(config, stage1_config.y2_positive_min_value)
        dataset = CandidateDataset(records, prompt_encoder, stage1_config.y2_positive_min_value)
        sampler = DistributedEvalSampler(dataset, context.rank, context.world_size) if context.enabled else None
        loader = DataLoader(dataset, batch_size=config.inference_batch_size, shuffle=False, sampler=sampler, num_workers=config.num_workers, pin_memory=config.pin_memory and context.device.type == 'cuda', persistent_workers=config.num_workers > 0, collate_fn=CandidateCollator(tokenizer.pad_token_id))
        model = build_stage1_model(stage1_config, tokenizer, context.device, str(checkpoint_dir))
        model.requires_grad_(False)
        model.to(context.device)
        LOGGER.info('Loaded Stage-1 checkpoint=%s records=%d world_size=%d', checkpoint_dir, len(records), context.world_size)
        predictions = _infer_predictions(model, loader, stage1_config, context)
        barrier(context)
        if not context.is_main:
            return None
        (indexed_by_family, family_summaries) = _rank_records(records, predictions, stage1_config.y2_positive_min_value)
        families_dir = index_dir / 'families'
        for (family_id, family_rows) in indexed_by_family.items():
            _atomic_jsonl(families_dir / f'{family_id}.jsonl', family_rows)
        all_rows = [_compact_row(record) for family_id in sorted(indexed_by_family) for record in indexed_by_family[family_id]]
        _atomic_jsonl(index_dir / 'all_candidates.jsonl', all_rows)
        _atomic_jsonl(index_dir / 'family_summary.jsonl', family_summaries)
        positive_family_count = sum((row['has_y1_positive'] for row in family_summaries))
        metadata = {'created_at_utc': datetime.now(timezone.utc).isoformat(), 'stage1_checkpoint': str(checkpoint_dir), 'stage1_prompt_version': saved_prompt_version or prompt_encoder.prompt_version, 'current_prompt_version': prompt_encoder.prompt_version, 'stage1_selection_metric': checkpoint_metadata.get('selection_metric'), 'stage1_checkpoint_metrics': checkpoint_metadata.get('metrics', {}), 'score_semantics': {'primary_ranking_score': 'sigmoid(logit_y1)', 'threshold_used': False, 'rank_order': 'score descending, candidate_id ascending, record_id ascending', 'margin_below_best_positive': 'best positive score minus candidate score; negative means the candidate scores above the best positive'}, 'classifier_architecture': 'dual_y1_y2_head' if stage1_config.use_y2_head else 'single_y1_head', 'input': input_counts, 'indexed_family_count': len(indexed_by_family), 'families_with_y1_positive': positive_family_count, 'families_without_y1_positive': len(family_summaries) - positive_family_count, 'y1_positive_count': sum((row['_stage2']['y1'] for family_rows in indexed_by_family.values() for row in family_rows)), 'y2_positive_count': sum((row['_stage2']['y2'] for family_rows in indexed_by_family.values() for row in family_rows)), 'in_sample_warning': 'These scores come from the selected Stage-1 model on training families. Use them for broad hard-example mining, not as unbiased performance estimates.', 'files': {'complete_family_records': 'families/<family_id>.jsonl', 'compact_all_candidates': 'all_candidates.jsonl', 'family_summary': 'family_summary.jsonl'}, 'stage2_config': config.to_dict()}
        if stage1_config.use_y2_head:
            metadata['score_semantics']['auxiliary_score'] = 'sigmoid(logit_y2)'
        _atomic_json(index_dir / 'metadata.json', metadata)
        config.save_json(index_dir / 'stage2_config.json')
        LOGGER.info('Stage-2 index complete: families=%d candidates=%d no_positive_families=%d output=%s', len(indexed_by_family), len(records), metadata['families_without_y1_positive'], index_dir)
        return metadata
    finally:
        cleanup_distributed(context)
__all__ = ['build_family_index']
