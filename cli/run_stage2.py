from __future__ import annotations
import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict
CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))
from scis_stage2.config import Stage2Config, load_stage2_config
from scis_stage2.indexing import build_family_index
from scis_stage2.mining import build_stage3_selection

def _parse_override(text: str) -> tuple[str, Any]:
    if '=' not in text:
        raise argparse.ArgumentTypeError('Overrides must use KEY=VALUE')
    (key, raw_value) = text.split('=', 1)
    key = key.strip()
    if not key:
        raise argparse.ArgumentTypeError('Override key cannot be empty')
    try:
        import yaml
        value = yaml.safe_load(raw_value)
    except Exception:
        try:
            value = json.loads(raw_value)
        except json.JSONDecodeError:
            value = raw_value
    return (key, value)

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Stage 2: frozen Stage-1 full-family inference, ranking index, and configurable Stage-3 hard-example selection.')
    parser.add_argument('--config', default=None, help='Stage-2 YAML or JSON config')
    parser.add_argument('--mode', choices=('all', 'infer', 'select'), default='all', help='Run inference+selection, inference only, or selection only.')
    parser.add_argument('--set', dest='overrides', action='append', default=[], metavar='KEY=VALUE', help='Override one config key; may be repeated.')
    parser.add_argument('--top-k', type=int, default=None, help='Convenience override for top_k_negatives.')
    parser.add_argument('--show-config', action='store_true')
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    config = load_stage2_config(args.config)
    values: Dict[str, Any] = config.to_dict()
    for text in args.overrides:
        (key, value) = _parse_override(text)
        if key not in Stage2Config.__dataclass_fields__:
            raise ValueError(f'Unknown Stage-2 config override: {key}')
        values[key] = value
    if args.top_k is not None:
        values['top_k_negatives'] = args.top_k
    config = Stage2Config.from_dict(values)
    if args.show_config:
        print(json.dumps(config.to_dict(), ensure_ascii=False, indent=2))
        return
    if args.mode in {'all', 'infer'}:
        build_family_index(config)
    is_main_process = int(os.environ.get('RANK', '0')) == 0
    if args.mode in {'all', 'select'} and is_main_process:
        build_stage3_selection(config)
if __name__ == '__main__':
    main()
