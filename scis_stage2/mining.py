from __future__ import annotations
import copy
import hashlib
import json
import logging
import math
import random
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence
from .config import Stage2Config
LOGGER = logging.getLogger('scis_stage2.mining')

def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open('r', encoding='utf-8') as handle:
        for (line_number, line) in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f'Invalid JSON at {path}:{line_number}') from exc
            if not isinstance(row, dict):
                raise ValueError(f'Expected JSON object at {path}:{line_number}')
            rows.append(row)
    return rows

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

def _prepare_selection_dir(path: Path, overwrite: bool) -> None:
    if path.exists() and any(path.iterdir()):
        if not overwrite:
            raise FileExistsError(f'Selection directory is not empty: {path}. Use a new selection_dir or explicitly set overwrite_selection=true.')
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)

def _family_rng(seed: int, family_id: str) -> random.Random:
    digest = hashlib.sha256(f'{seed}|{family_id}'.encode('utf-8')).hexdigest()
    return random.Random(int(digest[:16], 16))

def _is_margin_hard(record: Mapping[str, Any], config: Stage2Config) -> bool:
    stage2 = record['_stage2']
    if stage2['family_positive_count_y1'] == 0:
        return False
    suffix = 'probability' if config.margin_space == 'probability' else 'logit'
    if config.margin_reference == 'nearest':
        distance = stage2[f'distance_to_nearest_positive_{suffix}']
    else:
        candidate = stage2['score_y1'] if suffix == 'probability' else stage2['logit_y1']
        positive = stage2['best_positive_score_y1'] if suffix == 'probability' else stage2['best_positive_logit_y1']
        distance = abs(candidate - positive)
    return distance is not None and float(distance) <= config.positive_margin

def _compact_decision(record: Mapping[str, Any], reasons: Sequence[str]) -> Dict[str, Any]:
    stage2 = record['_stage2']
    variant = record.get('variant', {}) or {}
    row = {'family_id': record.get('family_id'), 'patient_id': record.get('patient_id'), 'record_id': stage2['record_id'], 'candidate_id': stage2['candidate_id'], 'gene': variant.get('gene'), 'hgvs_c': variant.get('hgvs_c'), 'hgvs_p': variant.get('hgvs_p'), 'y1': stage2['y1'], 'y2': stage2['y2'], 'score_y1': stage2['score_y1'], 'rank_y1': stage2['rank_y1'], 'negative_rank_y1': stage2['negative_rank_y1'], 'selected': bool(reasons), 'selection_reasons': list(reasons), 'source_file': stage2['source_file'], 'source_line': stage2['source_line']}
    if 'score_y2' in stage2:
        row['score_y2'] = stage2['score_y2']
    return row

def select_family_records(family_records: Sequence[Dict[str, Any]], config: Stage2Config) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    if not family_records:
        raise ValueError('Cannot select from an empty family')
    family_id = str(family_records[0].get('family_id'))
    if any((str(record.get('family_id')) != family_id for record in family_records)):
        raise ValueError('A family index file contains multiple family IDs')
    records = sorted(family_records, key=lambda record: (int(record['_stage2']['rank_y1']), record['_stage2']['record_id']))
    positives = [record for record in records if int(record['_stage2']['y1']) == 1]
    negatives = [record for record in records if int(record['_stage2']['y1']) == 0]
    allow_negative_selection = bool(positives) or config.families_without_positive == 'topk_and_easy'
    if positives:
        effective_top_k = config.top_k_negatives
        effective_easy_count = config.easy_negative_count
    else:
        effective_top_k = math.ceil(len(negatives) * config.negative_only_top_fraction) if config.negative_only_top_fraction is not None else config.negative_only_top_k
        effective_easy_count = math.ceil(len(negatives) * config.negative_only_easy_fraction) if config.negative_only_easy_fraction is not None else config.negative_only_easy_count
    reasons_by_id: Dict[str, List[str]] = {record['_stage2']['record_id']: [] for record in records}
    for record in positives:
        reasons_by_id[record['_stage2']['record_id']].append('positive')
    if allow_negative_selection:
        for record in negatives:
            metadata = record['_stage2']
            reasons = reasons_by_id[metadata['record_id']]
            outranks = metadata['outranks_best_positive'] if config.outrank_reference == 'best' else metadata['outranks_any_positive']
            if positives and outranks:
                reasons.append(f'outranks_{config.outrank_reference}_positive')
            if positives and _is_margin_hard(record, config):
                reasons.append('within_positive_margin')
            negative_rank = metadata.get('negative_rank_y1')
            if effective_top_k > 0 and negative_rank is not None and (int(negative_rank) <= effective_top_k):
                reasons.append('top_k_negative')
        remaining = [record for record in negatives if not reasons_by_id[record['_stage2']['record_id']]]
        remaining.sort(key=lambda record: (float(record['_stage2']['score_y1']), record['_stage2']['record_id']))
        easy_pool_size = math.ceil(len(remaining) * config.easy_pool_bottom_fraction)
        easy_pool = remaining[:easy_pool_size]
        easy_count = min(effective_easy_count, len(easy_pool))
        chosen_easy = _family_rng(config.random_seed, family_id).sample(easy_pool, easy_count)
        for record in chosen_easy:
            reasons_by_id[record['_stage2']['record_id']].append('random_easy_negative')
    selected: List[Dict[str, Any]] = []
    decisions: List[Dict[str, Any]] = []
    reason_counts: Counter[str] = Counter()
    for record in records:
        record_id = record['_stage2']['record_id']
        reasons = reasons_by_id[record_id]
        decisions.append(_compact_decision(record, reasons))
        if not reasons:
            continue
        output_record = copy.deepcopy(record)
        output_record['_stage3_selection'] = {'selected': True, 'reasons': reasons, 'top_k_negatives': config.top_k_negatives, 'effective_top_k_negatives': effective_top_k, 'positive_margin': config.positive_margin, 'margin_space': config.margin_space, 'margin_reference': config.margin_reference, 'outrank_reference': config.outrank_reference, 'random_seed': config.random_seed}
        selected.append(output_record)
        reason_counts.update(reasons)
    summary = {'family_id': family_id, 'candidate_count': len(records), 'positive_count_y1': len(positives), 'negative_count_y1': len(negatives), 'has_y1_positive': bool(positives), 'selected_count': len(selected), 'selected_positive_count': sum((int(record['_stage2']['y1']) for record in selected)), 'selected_negative_count': sum((1 - int(record['_stage2']['y1']) for record in selected)), 'selection_reason_counts': dict(reason_counts), 'excluded_because_no_positive': bool(not positives and config.families_without_positive == 'exclude')}
    return (selected, decisions, summary)

def build_stage3_selection(config: Stage2Config) -> Dict[str, Any]:
    config.validate_for_selection()
    index_dir = Path(config.index_dir)
    selection_dir = Path(config.selection_dir)
    _prepare_selection_dir(selection_dir, config.overwrite_selection)
    index_metadata = json.loads((index_dir / 'metadata.json').read_text(encoding='utf-8'))
    family_paths = sorted((index_dir / 'families').glob('*.jsonl'))
    if not family_paths:
        raise FileNotFoundError(f"No family indexes found in {index_dir / 'families'}")
    all_selected: List[Dict[str, Any]] = []
    all_decisions: List[Dict[str, Any]] = []
    family_summaries: List[Dict[str, Any]] = []
    selected_families_dir = selection_dir / 'families'
    for path in family_paths:
        records = _read_jsonl(path)
        (selected, decisions, summary) = select_family_records(records, config)
        all_selected.extend(selected)
        all_decisions.extend(decisions)
        family_summaries.append(summary)
        if selected:
            _atomic_jsonl(selected_families_dir / path.name, selected)
    _atomic_jsonl(selection_dir / 'selected_records.jsonl', all_selected)
    _atomic_jsonl(selection_dir / 'selection_manifest.jsonl', all_decisions)
    _atomic_jsonl(selection_dir / 'family_selection_summary.jsonl', family_summaries)
    reason_counts: Counter[str] = Counter()
    for record in all_selected:
        reason_counts.update(record['_stage3_selection']['reasons'])
    positive_count = sum((int(record['_stage2']['y1']) for record in all_selected))
    summary = {'created_at_utc': datetime.now(timezone.utc).isoformat(), 'index_dir': str(index_dir.resolve()), 'stage1_checkpoint': index_metadata.get('stage1_checkpoint'), 'indexed_candidate_count': index_metadata.get('input', {}).get('kept_records'), 'family_count': len(family_summaries), 'families_with_positive': sum((row['has_y1_positive'] for row in family_summaries)), 'families_without_positive': sum((not row['has_y1_positive'] for row in family_summaries)), 'families_excluded_because_no_positive': sum((row['excluded_because_no_positive'] for row in family_summaries)), 'selected_family_count': sum((row['selected_count'] > 0 for row in family_summaries)), 'selected_candidate_count': len(all_selected), 'selected_positive_count_y1': positive_count, 'selected_negative_count_y1': len(all_selected) - positive_count, 'selection_reason_counts': dict(reason_counts), 'selection_policy': {'all_y1_positives': True, 'outrank_reference': config.outrank_reference, 'margin': config.positive_margin, 'margin_space': config.margin_space, 'margin_reference': config.margin_reference, 'top_k_negatives': config.top_k_negatives, 'easy_negative_count_per_family': config.easy_negative_count, 'easy_pool_bottom_fraction': config.easy_pool_bottom_fraction, 'families_without_positive': config.families_without_positive, 'negative_only_top_k': config.negative_only_top_k, 'negative_only_easy_count': config.negative_only_easy_count, 'negative_only_top_fraction': config.negative_only_top_fraction, 'negative_only_easy_fraction': config.negative_only_easy_fraction, 'random_seed': config.random_seed}, 'overlap_note': 'selection_reason_counts are non-exclusive: one negative can be both Top-K and margin-hard, while selected_candidate_count counts it once.', 'files': {'stage3_training_records': 'selected_records.jsonl', 'complete_selection_decisions': 'selection_manifest.jsonl', 'selected_records_by_family': 'families/<family_id>.jsonl', 'family_summary': 'family_selection_summary.jsonl'}, 'stage2_config': config.to_dict()}
    _atomic_json(selection_dir / 'selection_summary.json', summary)
    config.save_json(selection_dir / 'stage2_selection_config.json')
    LOGGER.info('Stage-3 selection complete: selected=%d positives=%d negatives=%d output=%s', len(all_selected), positive_count, len(all_selected) - positive_count, selection_dir)
    return summary
__all__ = ['build_stage3_selection', 'select_family_records']
