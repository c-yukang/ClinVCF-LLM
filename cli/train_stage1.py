from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict
CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))
from scis_stage1.config import Stage1Config, load_config
from scis_stage1.trainer import run_training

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
    parser = argparse.ArgumentParser(description='Train the modular SCIS Stage 1 Qwen dual-head candidate encoder.')
    parser.add_argument('--config', type=str, default=None, help='YAML or JSON config file')
    parser.add_argument('--set', dest='overrides', action='append', default=[], metavar='KEY=VALUE', help='Override one config key; may be repeated')
    parser.add_argument('--output-dir', type=str, default=None)
    parser.add_argument('--resume-from', type=str, default=None)
    parser.add_argument('--show-config', action='store_true')
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    values: Dict[str, Any] = config.to_dict()
    for text in args.overrides:
        (key, value) = _parse_override(text)
        if key not in Stage1Config.__dataclass_fields__:
            raise ValueError(f'Unknown config override: {key}')
        values[key] = value
    if args.output_dir is not None:
        values['output_dir'] = args.output_dir
    if args.resume_from is not None:
        values['resume_from'] = args.resume_from
    config = Stage1Config.from_dict(values)
    if args.show_config:
        print(json.dumps(config.to_dict(), ensure_ascii=False, indent=2))
        return
    run_training(config)
if __name__ == '__main__':
    main()
