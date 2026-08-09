from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))
from scis_eval.inference import InferenceConfig, run_inference

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Run SCIS Stage1/Stage3 checkpoint inference and write candidate scores plus conservative within-family ranks. Use python for one GPU or torchrun for multiple GPUs.')
    parser.add_argument('--checkpoint', required=True, help='best/epoch checkpoint directory')
    parser.add_argument('--inputs', nargs='+', required=True, help='JSONL files or directories containing JSONL files')
    parser.add_argument('--output', required=True, help='output prediction JSONL')
    parser.add_argument('--batch-size', type=int, default=16, help='per-GPU batch size')
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--recursive-directories', action='store_true', help='recursively find JSONL files under input directories')
    parser.add_argument('--keep-patient-noncarriers', action='store_true', help='do not filter patient_has_variant != yes')
    parser.add_argument('--keep-duplicates', action='store_true', help='do not deduplicate candidates by the Stage1 candidate identity')
    parser.add_argument('--allow-prompt-version-mismatch', action='store_true')
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--ddp-backend', default='nccl')
    parser.add_argument('--show-config', action='store_true', help='print the resolved inference settings without loading the model')
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    config = InferenceConfig(checkpoint_dir=args.checkpoint, input_paths=args.inputs, output_file=args.output, batch_size=args.batch_size, num_workers=args.num_workers, require_patient_has_variant=not args.keep_patient_noncarriers, deduplicate_records=not args.keep_duplicates, recursive_directories=args.recursive_directories, allow_prompt_version_mismatch=args.allow_prompt_version_mismatch, overwrite=args.overwrite, seed=args.seed, ddp_backend=args.ddp_backend)
    if args.show_config:
        config.validate()
        print(json.dumps(config.__dict__, ensure_ascii=False, indent=2, default=str))
        return
    run_inference(config)
if __name__ == '__main__':
    main()
