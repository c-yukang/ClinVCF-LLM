from __future__ import annotations
import argparse
import hashlib
import json
import math
import random
import sys
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple
ROOT = Path('.')
CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))
from scis_stage1.data import candidate_identity, deduplicate_records, filter_patient_carriers, label_statistics, load_jsonl_files, map_binary_labels, safe
DEFAULT_LV12 = ROOT / 'data/raw/train/lv12.jsonl'
DEFAULT_BACKGROUND_FILES = [ROOT / 'data/raw/train/clean_positive.jsonl', ROOT / 'data/raw/train/LN_negative.jsonl', ROOT / 'data/raw/train/VUS_negative.jsonl']
DEFAULT_OUTPUT_DIR = ROOT / 'data/processed/stage1'

def _stable_family_seed(seed: int, family_id: str) -> int:
    digest = hashlib.sha256(f'{seed}:{family_id}'.encode('utf-8')).digest()
    return int.from_bytes(digest[:8], byteorder='big', signed=False)

def _strip_loader_metadata(record: Mapping[str, Any]) -> Dict[str, Any]:
    return {key: value for (key, value) in record.items() if key not in {'_source_file', '_source_line'}}

def _record_manifest(record: Mapping[str, Any], reason: str) -> Dict[str, Any]:
    variant = record.get('variant', {}) or {}
    (y1, y2) = map_binary_labels(record)
    return {'candidate_id': candidate_identity(record), 'family_id': safe(record.get('family_id')), 'patient_id': safe(record.get('patient_id')), 'gene': safe(variant.get('gene')), 'variant_name': safe(variant.get('variant_name')), 'y1': int(y1), 'y2': int(y2), 'selection_reason': reason, 'source_file': record.get('_source_file'), 'source_line': record.get('_source_line')}

def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')

def _prepare_records(paths: Sequence[str]) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    raw = load_jsonl_files(paths)
    (carriers, removed_noncarriers) = filter_patient_carriers(raw)
    (unique, removed_duplicates) = deduplicate_records(carriers, y2_positive_min_value=2.0)
    return (unique, {'raw': len(raw), 'patient_carriers': len(carriers), 'removed_patient_noncarriers': removed_noncarriers, 'removed_duplicates': removed_duplicates, 'deduplicated_patient_carriers': len(unique)})

def build_sampled_dataset(lv12_path: str, background_files: Sequence[str], negative_fraction: float, seed: int) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    if not 0.0 < negative_fraction <= 1.0:
        raise ValueError('negative_fraction must be in (0, 1]')
    (lv12_records, lv12_load) = _prepare_records([lv12_path])
    (background_records, background_load) = _prepare_records(background_files)
    nonnegative_background = [record for record in background_records if map_binary_labels(record)[0] != 0.0]
    if nonnegative_background:
        examples = [candidate_identity(record) for record in nonnegative_background[:10]]
        raise ValueError('Background files must contain y1-negative records only; examples: ' + ', '.join(examples))
    lv12_ids = {candidate_identity(record) for record in lv12_records}
    background_without_lv12 = [record for record in background_records if candidate_identity(record) not in lv12_ids]
    removed_cross_partition_duplicates = len(background_records) - len(background_without_lv12)
    by_family: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for record in background_without_lv12:
        by_family[safe(record.get('family_id'))].append(record)
    selected_background: List[Dict[str, Any]] = []
    family_rows: List[Dict[str, Any]] = []
    lv12_by_family: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for record in lv12_records:
        lv12_by_family[safe(record.get('family_id'))].append(record)
    all_families = sorted(set(by_family) | set(lv12_by_family))
    for family_id in all_families:
        pool = sorted(by_family.get(family_id, []), key=candidate_identity)
        selected_count = min(len(pool), math.ceil(len(pool) * negative_fraction))
        family_rng = random.Random(_stable_family_seed(seed, family_id))
        selected = family_rng.sample(pool, selected_count) if selected_count else []
        selected.sort(key=candidate_identity)
        selected_background.extend(selected)
        family_lv12 = lv12_by_family.get(family_id, [])
        family_rows.append({'family_id': family_id, 'lv12_total': len(family_lv12), 'lv12_y1_positive': sum((int(map_binary_labels(record)[0]) for record in family_lv12)), 'lv12_y1_negative': sum((int(map_binary_labels(record)[0] == 0.0) for record in family_lv12)), 'background_available': len(pool), 'background_selected': len(selected), 'realized_background_fraction': len(selected) / len(pool) if pool else 0.0})
    ordered_lv12 = sorted(lv12_records, key=lambda record: (safe(record.get('family_id')), candidate_identity(record)))
    selected_background.sort(key=lambda record: (safe(record.get('family_id')), candidate_identity(record)))
    combined = ordered_lv12 + selected_background
    combined.sort(key=lambda record: (safe(record.get('family_id')), candidate_identity(record)))
    manifest = [_record_manifest(record, 'keep_all_lv12') for record in ordered_lv12] + [_record_manifest(record, 'family_random_background') for record in selected_background]
    manifest.sort(key=lambda row: (row['family_id'], row['candidate_id']))
    final_stats = label_statistics(combined, y2_positive_min_value=2.0)
    selected_counts = [row['background_selected'] for row in family_rows]
    available_counts = [row['background_available'] for row in family_rows]
    summary: Dict[str, Any] = {'schema_version': 1, 'strategy': 'keep every patient-carried lv12 record, then sample the configured fraction independently within each family from the pooled background negatives', 'negative_fraction': negative_fraction, 'seed': seed, 'inputs': {'lv12': str(Path(lv12_path).resolve()), 'background_files': [str(Path(path).resolve()) for path in background_files]}, 'loading': {'lv12': lv12_load, 'background': background_load, 'removed_cross_partition_duplicates': removed_cross_partition_duplicates}, 'lv12': asdict(label_statistics(lv12_records, 2.0)), 'background_pool': asdict(label_statistics(background_without_lv12, 2.0)), 'selected_background': asdict(label_statistics(selected_background, 2.0)), 'final_train': asdict(final_stats), 'family_sampling': {'families': len(family_rows), 'available_min': min(available_counts) if available_counts else 0, 'available_max': max(available_counts) if available_counts else 0, 'available_mean': mean(available_counts) if available_counts else 0.0, 'selected_min': min(selected_counts) if selected_counts else 0, 'selected_max': max(selected_counts) if selected_counts else 0, 'selected_mean': mean(selected_counts) if selected_counts else 0.0, 'details': family_rows}}
    return (combined, manifest, summary)

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Build Stage-1 data by keeping all patient-carried lv12 records and randomly sampling pooled background negatives within every family.')
    parser.add_argument('--lv12', default=str(DEFAULT_LV12))
    parser.add_argument('--background-files', nargs='+', default=[str(path) for path in DEFAULT_BACKGROUND_FILES])
    parser.add_argument('--negative-fraction', type=float, default=0.15)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output-dir', default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument('--overwrite', action='store_true')
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    managed_outputs = [output_dir / 'train.jsonl', output_dir / 'selection_manifest.jsonl', output_dir / 'summary.json']
    existing = [path for path in managed_outputs if path.exists()]
    if existing and (not args.overwrite):
        raise FileExistsError(f'Prepared Stage-1 outputs already exist; pass --overwrite or choose a new --output-dir. Existing: {[str(path) for path in existing]}')
    if args.overwrite and output_dir.exists():
        for path in managed_outputs:
            if path.is_file():
                path.unlink()
    output_dir.mkdir(parents=True, exist_ok=True)
    (records, manifest, summary) = build_sampled_dataset(lv12_path=args.lv12, background_files=args.background_files, negative_fraction=args.negative_fraction, seed=args.seed)
    _write_jsonl(output_dir / 'train.jsonl', (_strip_loader_metadata(record) for record in records))
    _write_jsonl(output_dir / 'selection_manifest.jsonl', manifest)
    summary['outputs'] = {'train': str((output_dir / 'train.jsonl').resolve()), 'selection_manifest': str((output_dir / 'selection_manifest.jsonl').resolve()), 'summary': str((output_dir / 'summary.json').resolve())}
    (output_dir / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'negative_fraction': summary['negative_fraction'], 'seed': summary['seed'], 'lv12': summary['lv12'], 'selected_background': summary['selected_background'], 'final_train': summary['final_train'], 'family_sampling': {key: value for (key, value) in summary['family_sampling'].items() if key != 'details'}, 'outputs': summary['outputs']}, ensure_ascii=False, indent=2))
if __name__ == '__main__':
    main()
