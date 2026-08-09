from __future__ import annotations
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Sequence, Tuple
import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
SINGLE_VARIANT = 'single-variant'
HOMOZYGOUS_RECESSIVE = 'homozygous recessive'
PUTATIVE_COMPOUND_HET = 'putative compound heterozygous'
SEGREGATION_SUPPORTED_COMPOUND_HET = 'segregation-supported compound heterozygous'
ALL_COMPOUND_HET = 'all compound heterozygous'
MIXED_EXPLANATIONS = 'mixed explanations'
UNRESOLVED_POSITIVE = 'unresolved positive'
PURE_EXPLANATION_TYPES = (SINGLE_VARIANT, HOMOZYGOUS_RECESSIVE, PUTATIVE_COMPOUND_HET, SEGREGATION_SUPPORTED_COMPOUND_HET)
DISPLAY_NAMES = {'overall': 'Overall', SINGLE_VARIANT: 'Single-variant', HOMOZYGOUS_RECESSIVE: 'Homozygous recessive', PUTATIVE_COMPOUND_HET: 'Putative compound het', SEGREGATION_SUPPORTED_COMPOUND_HET: 'Segregation-supported CH', ALL_COMPOUND_HET: 'All compound het', MIXED_EXPLANATIONS: 'Mixed explanations', UNRESOLVED_POSITIVE: 'Unresolved positive'}
NUMERIC_EXPLANATION_TYPES = {0: SINGLE_VARIANT, 1: HOMOZYGOUS_RECESSIVE, 2: PUTATIVE_COMPOUND_HET, 3: SEGREGATION_SUPPORTED_COMPOUND_HET}
TEXT_EXPLANATION_ALIASES = {'single-variant': SINGLE_VARIANT, 'single variant': SINGLE_VARIANT, 'homozygous recessive': HOMOZYGOUS_RECESSIVE, 'homozygous': HOMOZYGOUS_RECESSIVE, 'putative compound heterozygous': PUTATIVE_COMPOUND_HET, 'putative compound-heterozygous': PUTATIVE_COMPOUND_HET, 'putative ch': PUTATIVE_COMPOUND_HET, 'segregation-supported compound heterozygous': SEGREGATION_SUPPORTED_COMPOUND_HET, 'segregation-supported compound-heterozygous': SEGREGATION_SUPPORTED_COMPOUND_HET, 'segregation supported compound heterozygous': SEGREGATION_SUPPORTED_COMPOUND_HET, 'supported ch': SEGREGATION_SUPPORTED_COMPOUND_HET}

def finite_number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None

def field_value(record: Mapping[str, Any], dotted_name: str) -> Any:
    value: Any = record
    for part in dotted_name.split('.'):
        if not isinstance(value, Mapping) or part not in value:
            return None
        value = value[part]
    return value

def values_equal(left: Any, right: str) -> bool:
    left_number = finite_number(left)
    right_number = finite_number(right)
    if left_number is not None and right_number is not None:
        return left_number == right_number
    return str(left).strip().casefold() == right.strip().casefold()

def load_jsonl(paths: Iterable[Path]) -> Tuple[List[Dict[str, Any]], int]:
    records: List[Dict[str, Any]] = []
    blank_lines = 0
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
        with path.open('r', encoding='utf-8') as handle:
            for (line_number, line) in enumerate(handle, 1):
                if not line.strip():
                    blank_lines += 1
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f'Invalid JSON at {path}:{line_number}: {exc.msg}') from exc
                if not isinstance(record, dict):
                    raise ValueError(f'Expected JSON object at {path}:{line_number}')
                records.append(record)
    return (records, blank_lines)

def normalize_explanation_type(value: Any) -> str | None:
    if value is None:
        return None
    number = finite_number(value)
    if number is not None and number.is_integer():
        return NUMERIC_EXPLANATION_TYPES.get(int(number))
    return TEXT_EXPLANATION_ALIASES.get(str(value).strip().casefold())

def _variant_field(record: Mapping[str, Any], name: str) -> Any:
    if name in record:
        return record.get(name)
    variant = record.get('variant', {})
    return variant.get(name) if isinstance(variant, Mapping) else None

def variant_identity_keys(record: Mapping[str, Any], family_field: str='family_id') -> Tuple[Tuple[Any, ...], ...]:
    family_id = field_value(record, family_field)
    family_id = None if family_id is None else str(family_id)
    gene = _variant_field(record, 'gene')
    hgvs_c = _variant_field(record, 'hgvs_c')
    hgvs_p = _variant_field(record, 'hgvs_p')
    variant_name = _variant_field(record, 'variant_name')
    return ((family_id, gene, hgvs_c, hgvs_p), (family_id, gene, hgvs_c, None), (family_id, variant_name))

def load_manifest_classes(path: Path, family_field: str='family_id') -> Tuple[Dict[Tuple[Any, ...], str], Dict[str, int]]:
    (records, _) = load_jsonl([path])
    mapping: Dict[Tuple[Any, ...], str] = {}
    conflicted: set[Tuple[Any, ...]] = set()
    positive_records = 0
    for record in records:
        if str(record.get('is_pathogenic', '')).lower() != 'positive':
            continue
        explanation = normalize_explanation_type(record.get('compound_candidate_numeric', record.get('compound_candidate')))
        if explanation is None:
            continue
        positive_records += 1
        for key in variant_identity_keys(record, family_field):
            if key in mapping and mapping[key] != explanation:
                conflicted.add(key)
            else:
                mapping[key] = explanation
    for key in conflicted:
        mapping.pop(key, None)
    return (mapping, {'positive_records': positive_records, 'conflicted_identity_keys': len(conflicted)})

def load_ground_truth_overrides(path: Path) -> Tuple[set[str], Dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    try:
        payload = json.loads(path.read_text(encoding='utf-8'))
    except json.JSONDecodeError as exc:
        raise ValueError(f'Invalid ground-truth overrides JSON at {path}: {exc.msg}') from exc
    if not isinstance(payload, Mapping):
        raise ValueError('Ground-truth overrides must be a JSON object')
    entries = payload.get('family_ranking_exclusions', [])
    if not isinstance(entries, list):
        raise ValueError('family_ranking_exclusions must be a JSON array')
    family_ids: set[str] = set()
    for (index, entry) in enumerate(entries, 1):
        if not isinstance(entry, Mapping):
            raise ValueError(f'family_ranking_exclusions[{index}] must be a JSON object')
        family_id = entry.get('family_id')
        reason = entry.get('reason')
        if family_id is None or not str(family_id).strip():
            raise ValueError(f'family_ranking_exclusions[{index}] lacks a non-empty family_id')
        if reason is None or not str(reason).strip():
            raise ValueError(f'family_ranking_exclusions[{index}] lacks a non-empty reason')
        family_id = str(family_id).strip()
        if family_id in family_ids:
            raise ValueError(f'Duplicate family-ranking exclusion: {family_id}')
        family_ids.add(family_id)
    return (family_ids, {'path': str(path.resolve()), 'version': payload.get('version'), 'family_ranking_exclusions': len(family_ids), 'excluded_family_ids': sorted(family_ids)})

def direct_explanation_type(record: Mapping[str, Any]) -> str | None:
    for field in ('explanation_type', 'family_explanation_type', 'compound_candidate_numeric', 'compound_candidate', 'labels.compound_candidate'):
        explanation = normalize_explanation_type(field_value(record, field))
        if explanation is not None:
            return explanation
    return None

def build_score_getter(score_fields: Sequence[str]) -> Callable[[Mapping[str, Any]], float]:

    def score_of(record: Mapping[str, Any]) -> float:
        for field in score_fields:
            number = finite_number(field_value(record, field))
            if number is not None:
                return number
        return -math.inf
    return score_of

def conservative_rank_map(records: Sequence[Mapping[str, Any]], family_field: str, score_of: Callable[[Mapping[str, Any]], float], ascending: bool=False) -> Tuple[Dict[int, int], Dict[str, List[int]]]:
    by_family: Dict[str, List[int]] = defaultdict(list)
    for (index, record) in enumerate(records):
        family_id = field_value(record, family_field)
        if family_id is None:
            raise ValueError(f'Record {index + 1} lacks family field {family_field!r}')
        by_family[str(family_id)].append(index)
    rank_by_index: Dict[int, int] = {}
    for indices in by_family.values():
        score_groups: Dict[float, List[int]] = defaultdict(list)
        for index in indices:
            score_groups[score_of(records[index])].append(index)
        finite_scores = [score for score in score_groups if score != -math.inf]
        ordered = sorted(finite_scores, reverse=not ascending)
        if -math.inf in score_groups:
            ordered.append(-math.inf)
        occupied = 0
        for score in ordered:
            tied = score_groups[score]
            occupied += len(tied)
            for index in tied:
                rank_by_index[index] = occupied
    return (rank_by_index, by_family)

def _positive_subtype(record: Mapping[str, Any], manifest_classes: Mapping[Tuple[Any, ...], str], family_field: str) -> str:
    direct = direct_explanation_type(record)
    if direct is not None:
        return direct
    for key in variant_identity_keys(record, family_field):
        if key in manifest_classes:
            return manifest_classes[key]
    return UNRESOLVED_POSITIVE

def build_family_rows(records: Sequence[Mapping[str, Any]], family_field: str, label_field: str, positive_value: str, score_fields: Sequence[str], manifest_classes: Mapping[Tuple[Any, ...], str], ascending: bool=False, excluded_family_ranking_ids: Iterable[str]=()) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    score_of = build_score_getter(score_fields)
    (rank_by_index, by_family) = conservative_rank_map(records, family_field, score_of, ascending)
    rows: List[Dict[str, Any]] = []
    unresolved_variants = 0
    positive_variant_count = 0
    positive_family_count = 0
    excluded_ids = {str(family_id) for family_id in excluded_family_ranking_ids}
    applied_exclusions: List[str] = []
    for (family_id, indices) in by_family.items():
        positives = [index for index in indices if values_equal(field_value(records[index], label_field), positive_value)]
        if not positives:
            continue
        positive_family_count += 1
        positive_variant_count += len(positives)
        classes = {_positive_subtype(records[index], manifest_classes, family_field) for index in positives}
        unresolved_variants += sum((_positive_subtype(records[index], manifest_classes, family_field) == UNRESOLVED_POSITIVE for index in positives))
        if family_id in excluded_ids:
            applied_exclusions.append(family_id)
            continue
        family_type = next(iter(classes)) if len(classes) == 1 else MIXED_EXPLANATIONS
        positive_ranks = [rank_by_index[index] for index in positives]
        rows.append({'family_id': family_id, 'candidate_count': len(indices), 'target_variant_count': len(positives), 'family_explanation_type': family_type, 'best_target_rank': min(positive_ranks), 'complete_recovery_depth': max(positive_ranks)})
    diagnostics = {'n_records': len(records), 'n_candidate_families': len(by_family), 'n_evaluable_families': len(rows), 'n_families_without_positive': len(by_family) - positive_family_count, 'n_positive_variants': positive_variant_count, 'n_records_without_finite_score': sum((score_of(record) == -math.inf for record in records)), 'n_unresolved_positive_variants': unresolved_variants, 'n_family_ranking_exclusions': len(applied_exclusions), 'family_ranking_excluded_ids': sorted(applied_exclusions)}
    return (rows, diagnostics)

def summarize_family_rows(rows: Sequence[Mapping[str, Any]], ks: Sequence[int]) -> Dict[str, Any]:
    complete = [int(row['complete_recovery_depth']) for row in rows]
    best = [int(row['best_target_rank']) for row in rows]
    count = len(rows)
    result: Dict[str, Any] = {'n_families': count, 'n_target_variants': sum((int(row['target_variant_count']) for row in rows)), 'mrr_complete': statistics.mean((1.0 / rank for rank in complete)) if complete else None, 'mean_complete_rank': statistics.mean(complete) if complete else None, 'median_complete_rank': statistics.median(complete) if complete else None, 'mrr_best_hit': statistics.mean((1.0 / rank for rank in best)) if best else None, 'mean_best_rank': statistics.mean(best) if best else None, 'median_best_rank': statistics.median(best) if best else None}
    for k in ks:
        complete_hits = sum((rank <= k for rank in complete))
        best_hits = sum((rank <= k for rank in best))
        result[f'complete_top{k}'] = complete_hits / count if count else None
        result[f'complete_top{k}_hits'] = complete_hits
        result[f'best_hit_top{k}'] = best_hits / count if count else None
        result[f'best_hit_top{k}_hits'] = best_hits
    return result

def grouped_family_metrics(family_rows: Sequence[Mapping[str, Any]], ks: Sequence[int]) -> Dict[str, Dict[str, Any]]:
    groups: Dict[str, List[Mapping[str, Any]]] = {'overall': list(family_rows), **{name: [row for row in family_rows if row['family_explanation_type'] == name] for name in PURE_EXPLANATION_TYPES}, ALL_COMPOUND_HET: [row for row in family_rows if row['family_explanation_type'] in {PUTATIVE_COMPOUND_HET, SEGREGATION_SUPPORTED_COMPOUND_HET}], MIXED_EXPLANATIONS: [row for row in family_rows if row['family_explanation_type'] == MIXED_EXPLANATIONS], UNRESOLVED_POSITIVE: [row for row in family_rows if row['family_explanation_type'] == UNRESOLVED_POSITIVE]}
    return {name: summarize_family_rows(rows, ks) for (name, rows) in groups.items()}

def candidate_metrics(records: Sequence[Mapping[str, Any]], label_field: str, positive_value: str, score_fields: Sequence[str], threshold: float) -> Dict[str, Any]:
    score_of = build_score_getter(score_fields)
    labels: List[int] = []
    scores: List[float] = []
    missing_scores = 0
    for record in records:
        score = score_of(record)
        if score == -math.inf:
            missing_scores += 1
            continue
        labels.append(int(values_equal(field_value(record, label_field), positive_value)))
        scores.append(score)
    y = np.asarray(labels, dtype=np.int64)
    p = np.asarray(scores, dtype=np.float64)
    predicted = (p >= threshold).astype(np.int64)
    (tn, fp, fn, tp) = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    beta2 = 4.0
    f2 = (1 + beta2) * precision * recall / (beta2 * precision + recall) if beta2 * precision + recall else 0.0
    two_classes = len(np.unique(y)) == 2
    return {'n_records': len(labels), 'n_missing_scores': missing_scores, 'n_positive': int(y.sum()), 'n_negative': int(len(y) - y.sum()), 'average_precision': float(average_precision_score(y, p)) if two_classes else None, 'roc_auc': float(roc_auc_score(y, p)) if two_classes else None, 'threshold': threshold, 'tp': int(tp), 'fp': int(fp), 'fn': int(fn), 'tn': int(tn), 'precision': precision, 'recall': recall, 'specificity': specificity, 'f1': f1, 'f2': f2}

def evaluate_predictions(records: Sequence[Mapping[str, Any]], ks: Sequence[int], family_field: str='family_id', ranking_label_field: str='y1', positive_value: str='1', ranking_score_fields: Sequence[str]=('score_y1', 'p1', 'score'), manifest_classes: Mapping[Tuple[Any, ...], str] | None=None, ascending: bool=False, threshold_y1: float=0.5, threshold_y2: float=0.5, excluded_family_ranking_ids: Iterable[str]=()) -> Dict[str, Any]:
    (family_rows, diagnostics) = build_family_rows(records, family_field, ranking_label_field, positive_value, ranking_score_fields, manifest_classes or {}, ascending, excluded_family_ranking_ids)
    result = {'diagnostics': diagnostics, 'candidate_y1': candidate_metrics(records, 'y1', '1', ('score_y1', 'p1', 'score'), threshold_y1), 'family_groups': grouped_family_metrics(family_rows, ks), 'family_rows': family_rows}
    has_y2_scores = any((finite_number(field_value(record, 'score_y2')) is not None or finite_number(field_value(record, 'p2')) is not None for record in records))
    if has_y2_scores:
        result['candidate_y2'] = candidate_metrics(records, 'y2', '1', ('score_y2', 'p2'), threshold_y2)
    return result

def _number(value: Any, digits: int=4) -> str:
    return 'NA' if value is None else f'{value:.{digits}f}' if isinstance(value, float) else str(value)

def format_text_report(label: str, result: Mapping[str, Any], ks: Sequence[int], score_fields: Sequence[str]) -> str:
    diagnostics = result['diagnostics']
    groups = result['family_groups']
    lines = [f'=== {label} ===', f"ranking score: {', '.join(score_fields)} (first finite field)", 'ranking rule: descending within family; ties use final occupied rank', 'records={n_records}; candidate families={n_candidate_families}; evaluable families={n_evaluable_families}; positive variants={n_positive_variants}; families without positive={n_families_without_positive}'.format(**diagnostics)]
    for task in ('candidate_y1', 'candidate_y2'):
        if task not in result:
            continue
        item = result[task]
        lines.append(f"{task}: AP={_number(item['average_precision'])}, AUC={_number(item['roc_auc'])}, threshold={item['threshold']:.4f}, TP/FP/FN/TN={item['tp']}/{item['fp']}/{item['fn']}/{item['tn']}, precision={item['precision']:.4f}, recall={item['recall']:.4f}, F1={item['f1']:.4f}, F2={item['f2']:.4f}")
    if 'candidate_y2' not in result:
        lines.append('candidate_y2: unavailable (checkpoint has no y2 score head)')
    order = ['overall', SINGLE_VARIANT, HOMOZYGOUS_RECESSIVE, PUTATIVE_COMPOUND_HET, SEGREGATION_SUPPORTED_COMPOUND_HET, ALL_COMPOUND_HET, MIXED_EXPLANATIONS, UNRESOLVED_POSITIVE]
    nonempty = [name for name in order if groups[name]['n_families']]
    lines.extend(['', 'Complete family recovery (all positives within Top-K)'])
    for name in nonempty:
        item = groups[name]
        cells = ', '.join((f"Top{k}={100 * item[f'complete_top{k}']:.1f}% ({item[f'complete_top{k}_hits']}/{item['n_families']})" for k in ks))
        lines.append(f"{DISPLAY_NAMES[name]}: families={item['n_families']}, targets={item['n_target_variants']}, {cells}")
    lines.extend(['', 'Best-hit family sensitivity (at least one positive within Top-K)'])
    for name in nonempty:
        item = groups[name]
        cells = ', '.join((f"Top{k}={100 * item[f'best_hit_top{k}']:.1f}% ({item[f'best_hit_top{k}_hits']}/{item['n_families']})" for k in ks))
        lines.append(f'{DISPLAY_NAMES[name]}: {cells}')
    lines.extend(['', 'Family rank summary'])
    for name in nonempty:
        item = groups[name]
        lines.append(f"{DISPLAY_NAMES[name]}: MRR-complete={_number(item['mrr_complete'])}, MRR-best={_number(item['mrr_best_hit'])}, mean/median complete rank={_number(item['mean_complete_rank'], 2)}/{_number(item['median_complete_rank'], 1)}, mean/median best rank={_number(item['mean_best_rank'], 2)}/{_number(item['median_best_rank'], 1)}")
    if diagnostics['n_unresolved_positive_variants']:
        lines.append(f"WARNING: subtype assignment is unresolved for {diagnostics['n_unresolved_positive_variants']} positive variants; overall metrics remain valid.")
    if diagnostics['n_family_ranking_exclusions']:
        lines.append(f"Family-ranking exclusions applied: {diagnostics['n_family_ranking_exclusions']} ({', '.join(diagnostics['family_ranking_excluded_ids'])}); candidate-level metrics are unchanged.")
    return '\n'.join(lines)
