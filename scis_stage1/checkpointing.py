from __future__ import annotations
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
import torch
from .config import Stage1Config
from .modeling import DualHeadCandidateClassifier, save_model_components

def capture_rng_state() -> Dict[str, Any]:
    state: Dict[str, Any] = {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state()}
    if torch.cuda.is_available():
        state['cuda'] = torch.cuda.get_rng_state()
    return state

def restore_rng_state(state: Dict[str, Any]) -> None:
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if torch.cuda.is_available() and 'cuda' in state:
        torch.cuda.set_rng_state(state['cuda'])

def save_training_checkpoint(model: DualHeadCandidateClassifier, tokenizer: Any, checkpoint_dir: str | Path, config: Stage1Config, metrics: Dict[str, float], prompt_version: str, optimizer: torch.optim.Optimizer, scheduler: Any, scaler: Any, epoch: int, global_step: int, best_metric: float, best_epoch: int, rng_states: List[Dict[str, Any]]) -> None:
    checkpoint = Path(checkpoint_dir)
    checkpoint.mkdir(parents=True, exist_ok=True)
    save_model_components(model, tokenizer, checkpoint, config, metrics, prompt_version)
    config.save_json(checkpoint / 'stage1_config.json')
    state = {'epoch': epoch, 'global_step': global_step, 'best_metric': best_metric, 'best_epoch': best_epoch, 'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(), 'scaler': scaler.state_dict() if scaler is not None else None, 'rng_states': rng_states}
    temporary = checkpoint / 'training_state.pt.tmp'
    torch.save(state, temporary)
    temporary.replace(checkpoint / 'training_state.pt')

def load_training_state(checkpoint_dir: str | Path, optimizer: torch.optim.Optimizer, scheduler: Any, scaler: Any, device: torch.device, rank: int) -> Dict[str, Any]:
    state_path = Path(checkpoint_dir) / 'training_state.pt'
    if not state_path.is_file():
        raise FileNotFoundError(f'Missing resumable state: {state_path}')
    state = torch.load(state_path, map_location=device, weights_only=False)
    optimizer.load_state_dict(state['optimizer'])
    scheduler.load_state_dict(state['scheduler'])
    if scaler is not None and state.get('scaler') is not None:
        scaler.load_state_dict(state['scaler'])
    rng_states = state.get('rng_states') or []
    if rng_states:
        restore_rng_state(rng_states[min(rank, len(rng_states) - 1)])
    return state

def write_latest_pointer(output_dir: str | Path, checkpoint_dir: str | Path, epoch: int) -> None:
    output = Path(output_dir)
    payload = {'checkpoint': str(Path(checkpoint_dir).resolve()), 'epoch': epoch}
    temporary = output / 'latest.json.tmp'
    temporary.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    temporary.replace(output / 'latest.json')
