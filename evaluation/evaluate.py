from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
from typing import Sequence
CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))
from scis_eval.metrics import evaluate_predictions, format_text_report, load_jsonl, load_ground_truth_overrides, load_manifest_classes
DEFAULT_KS = (1, 3, 5, 10)
DEFAULT_SCORE_FIELDS = ('score_y1', 'p1', 'score')

def parse_ks(text: str) -> tuple[int, ...]:
    try:
        values = tuple(sorted({int(item.strip()) for item in text.split(',')}))
    except ValueError as exc:
        raise argparse.ArgumentTypeError('--ks must contain comma-separated integers') from exc
    if not values or any((value < 1 for value in values)):
        raise argparse.ArgumentTypeError('--ks values must be positive')
    return values

def parse_args(argv: Sequence[str] | None=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Evaluate SCIS prediction JSONL: candidate AP/AUC/confusion metrics, best-hit and complete family Top-K, MRR, and explanation subtypes.')
    parser.add_argument('jsonl', nargs='+', type=Path)
    parser.add_argument('--ks', type=parse_ks, default=DEFAULT_KS)
    parser.add_argument('--score-field', action='append', dest='score_fields', help='ranking score field; repeat for fallbacks (default: score_y1,p1,score)')
    parser.add_argument('--family-field', default='family_id')
    parser.add_argument('--label-field', default='y1')
    parser.add_argument('--positive-value', default='1')
    parser.add_argument('--threshold-y1', type=float, default=0.5)
    parser.add_argument('--threshold-y2', type=float, default=0.5)
    parser.add_argument('--manifest', type=Path, default=None)
    parser.add_argument('--no-manifest', action='store_true')
    parser.add_argument('--ground-truth-overrides', type=Path, default=None, help='audited family-ranking exclusions')
    parser.add_argument('--no-ground-truth-overrides', action='store_true')
    parser.add_argument('--ascending', action='store_true')
    parser.add_argument('--per-file', action='store_true')
    parser.add_argument('--format', choices=('text', 'json'), default='text')
    parser.add_argument('--output-json', type=Path, default=None, help='also save the complete machine-readable report')
    parser.add_argument('--include-family-rows', action='store_true', help='retain per-family recovery rows in JSON output')
    return parser.parse_args(argv)

def main(argv: Sequence[str] | None=None) -> int:
    args = parse_args(argv)
    score_fields = tuple(args.score_fields or DEFAULT_SCORE_FIELDS)
    if args.no_manifest or args.manifest is None:
        manifest_classes = {}
        manifest_metadata = {'path': None, 'positive_records': 0, 'conflicts': 0}
    else:
        if not args.manifest.is_file():
            raise FileNotFoundError(f'Subtype manifest does not exist: {args.manifest}; use --no-manifest if not needed')
        (manifest_classes, counts) = load_manifest_classes(args.manifest, args.family_field)
        manifest_metadata = {'path': str(args.manifest.resolve()), **counts}
    if args.no_ground_truth_overrides or args.ground_truth_overrides is None:
        excluded_family_ids = set()
        overrides_metadata = {'path': None, 'family_ranking_exclusions': 0, 'excluded_family_ids': []}
    else:
        (excluded_family_ids, overrides_metadata) = load_ground_truth_overrides(args.ground_truth_overrides)
    if args.per_file:
        datasets = []
        for path in args.jsonl:
            (records, blank_lines) = load_jsonl([path])
            datasets.append((str(path), records, blank_lines))
    else:
        (records, blank_lines) = load_jsonl(args.jsonl)
        datasets = [(' + '.join((str(path) for path in args.jsonl)), records, blank_lines)]
    report = {'settings': {'ks': list(args.ks), 'score_fields': list(score_fields), 'family_field': args.family_field, 'label_field': args.label_field, 'positive_value': args.positive_value, 'threshold_y1': args.threshold_y1, 'threshold_y2': args.threshold_y2, 'ascending': args.ascending, 'tie_rule': 'final rank occupied by tied score block', 'manifest': manifest_metadata, 'ground_truth_overrides': overrides_metadata}, 'datasets': {}}
    text_sections = []
    for (label, records, blank_lines) in datasets:
        result = evaluate_predictions(records=records, ks=args.ks, family_field=args.family_field, ranking_label_field=args.label_field, positive_value=args.positive_value, ranking_score_fields=score_fields, manifest_classes=manifest_classes, ascending=args.ascending, threshold_y1=args.threshold_y1, threshold_y2=args.threshold_y2, excluded_family_ranking_ids=excluded_family_ids)
        result['diagnostics']['n_blank_lines_skipped'] = blank_lines
        if not args.include_family_rows:
            result.pop('family_rows', None)
        report['datasets'][label] = result
        text_sections.append(format_text_report(label, result, args.ks, score_fields))
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output_json.with_name(args.output_json.name + '.tmp')
        temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        temporary.replace(args.output_json)
    if args.format == 'json':
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print('\n\n'.join(text_sections))
        if args.output_json:
            print(f'\n[Saved] {args.output_json}')
    return 0
if __name__ == '__main__':
    raise SystemExit(main())
