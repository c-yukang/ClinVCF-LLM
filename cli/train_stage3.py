from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict
CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))
from scis_stage3.config import Stage3Config, load_stage3_config
from scis_stage3.trainer import run_stage3_training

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
    parser = argparse.ArgumentParser(description='Train SCIS Stage3-A hard-example FT, legacy Stage3-B family training, or Stage3-B2/B3 dual-stream family ranking.')
    parser.add_argument('--config', default=None, help='Stage-3 YAML or JSON config')
    parser.add_argument('--set', dest='overrides', action='append', default=[], metavar='KEY=VALUE', help='Override one config key; may be repeated.')
    parser.add_argument('--output-dir', default=None)
    parser.add_argument('--selection-file', default=None)
    parser.add_argument('--show-config', action='store_true')
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    config = load_stage3_config(args.config)
    values: Dict[str, Any] = config.to_dict()
    for text in args.overrides:
        (key, value) = _parse_override(text)
        if key not in Stage3Config.__dataclass_fields__:
            raise ValueError(f'Unknown Stage-3 config override: {key}')
        values[key] = value
    if args.output_dir is not None:
        values['output_dir'] = args.output_dir
    if args.selection_file is not None:
        values['selection_file'] = args.selection_file
    config = Stage3Config.from_dict(values)
    if args.show_config:
        config.validate(require_inputs=False)
        print(json.dumps(config.to_dict(), ensure_ascii=False, indent=2))
        return
    run_stage3_training(config)
if __name__ == '__main__':
    main()
