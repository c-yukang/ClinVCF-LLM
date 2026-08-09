from __future__ import annotations
import json
import logging
import math
import os
import shutil
import time
from collections import deque
from contextlib import nullcontext
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup
from scis_stage1.data import CandidateCollator, CandidateDataset, StructuredPromptEncoder, label_statistics, validate_family_disjoint
from scis_stage1.distributed import DistributedContext, DistributedEvalSampler, barrier, cleanup_distributed, initialize_distributed, seed_everything, unwrap_model
from scis_stage1.losses import build_multitask_loss
from scis_stage1.modeling import build_stage1_model, load_tokenizer, save_model_components, trainable_parameter_summary
from scis_stage1.trainer import _autocast_context, _build_optimizer, _evaluate, _is_improved, _move_batch
from scis_stage1.config import load_config as load_stage1_config
from .config import Stage3Config
from .data import DistributedFamilyBatchSampler, DistributedNegativePaddingSampler, DistributedRandomFamilyBatchSampler, DistributedTopKFamilyBatchSampler, load_full_training_records, load_selected_training_records, load_validation_records
from .losses import CompleteRecoveryFamilyRankingLoss, SmoothTopKDualAnchorFamilyLoss, SoftBestFamilyRankingLoss, Stage3Objective, TopKDualAnchorFamilyLoss

def _setup_logger(output_dir: Path, context: DistributedContext) -> logging.Logger:
    logger = logging.getLogger(f'scis_stage3.rank{context.rank}')
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    if context.is_main:
        formatter = logging.Formatter('%(asctime)s | %(levelname)s | %(message)s')
        stream = logging.StreamHandler()
        stream.setFormatter(formatter)
        file_handler = logging.FileHandler(output_dir / 'train.log', encoding='utf-8')
        file_handler.setFormatter(formatter)
        logger.addHandler(stream)
        logger.addHandler(file_handler)
    else:
        logger.addHandler(logging.NullHandler())
    logger.propagate = False
    return logger

def _json_safe(values: Mapping[str, Any]) -> Dict[str, Any]:
    output: Dict[str, Any] = {}
    for (key, value) in values.items():
        if isinstance(value, (float, np.floating)) and (not math.isfinite(float(value))):
            output[key] = None
        elif isinstance(value, np.generic):
            output[key] = value.item()
        else:
            output[key] = value
    return output

def _prepare_output_dir(path: Path, overwrite: bool) -> None:
    if path.exists() and any(path.iterdir()):
        if not overwrite:
            raise FileExistsError(f'Stage-3 output directory is not empty: {path}. Use a new output_dir or explicitly set overwrite_output_dir=true.')
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)

def _runtime_stage1_config(stage1_config: Any, config: Stage3Config) -> Any:
    if config.use_y2_head is not None and config.use_y2_head != stage1_config.use_y2_head:
        raise ValueError(f'Stage-3 use_y2_head does not match the Stage-1 checkpoint architecture: stage3={config.use_y2_head}, stage1={stage1_config.use_y2_head}')
    if not stage1_config.use_y2_head and config.loss_weight_y2 != 0.0:
        raise ValueError('A single-head Stage-1 checkpoint cannot be trained with a y2 loss')
    precision = config.precision or stage1_config.precision
    return replace(stage1_config, train_files=list(config.train_files or [config.selection_file]), val_files=[] if config.skip_validation else list(config.validation_files or stage1_config.val_files), output_dir=config.output_dir, resume_from=None, overwrite_output_dir=False, epochs=config.epochs, train_batch_size=config.train_batch_size, eval_batch_size=config.eval_batch_size, target_global_batch_size=config.target_global_batch_size, gradient_accumulation_steps=config.gradient_accumulation_steps, lora_learning_rate=config.lora_learning_rate, cls_learning_rate=config.cls_learning_rate, classifier_learning_rate=config.classifier_learning_rate, weight_decay=config.weight_decay, warmup_ratio=config.warmup_ratio, max_grad_norm=config.max_grad_norm, precision=precision, allow_tf32=config.allow_tf32, deterministic=config.deterministic, oversample_positive_ratio=0.0, oversample_max_repeats=1, use_y2_head=stage1_config.use_y2_head, use_focal_y1=config.use_focal_y1, focal_gamma_y1=config.focal_gamma_y1, use_focal_y2=config.use_focal_y2, focal_gamma_y2=config.focal_gamma_y2, label_smoothing=config.label_smoothing, pos_weight_cap_y1=config.pos_weight_cap_y1, pos_weight_cap_y2=config.pos_weight_cap_y2, loss_weight_y1=config.loss_weight_y1, loss_weight_y2=config.loss_weight_y2, y2_loss_scope=config.y2_loss_scope, selection_metric=config.selection_metric, selection_mode=config.selection_mode, early_stopping_patience=config.early_stopping_patience, save_every_epoch=config.save_every_epoch, seed=config.seed, num_workers=config.num_workers, pin_memory=config.pin_memory, log_every_steps=config.log_every_steps, ddp_backend=config.ddp_backend)

def _validate_stage2_checkpoint_provenance(config: Stage3Config, checkpoint_dir: Path, logger: logging.Logger) -> Dict[str, Any]:
    summary_path = Path(config.selection_file).parent / 'selection_summary.json'
    if not summary_path.is_file():
        return {}
    summary = json.loads(summary_path.read_text(encoding='utf-8'))
    indexed_checkpoint = summary.get('stage1_checkpoint')
    if indexed_checkpoint and Path(indexed_checkpoint).resolve() != checkpoint_dir.resolve():
        message = f'Stage-2 selection was scored by a different Stage-1 checkpoint:\nselection: {Path(indexed_checkpoint).resolve()}\ntraining:  {checkpoint_dir.resolve()}'
        if not config.allow_stage2_checkpoint_mismatch:
            raise ValueError(message)
        logger.warning('%s\nControlled override enabled: allow_stage2_checkpoint_mismatch=true', message)
    return summary

def _build_loaders(config: Stage3Config, runtime_config: Any, train_records: List[Dict[str, Any]], validation_records: List[Dict[str, Any]], prompt_encoder: StructuredPromptEncoder, pad_token_id: int, context: DistributedContext) -> tuple[DataLoader, Optional[DataLoader], Any, Optional[DataLoader], Any]:
    train_dataset = CandidateDataset(train_records, prompt_encoder, runtime_config.y2_positive_min_value, evidence_dropout_probability=config.evidence_dropout_probability, evidence_dropout_groups=config.evidence_dropout_groups, augmentation_seed=config.seed)
    collator = CandidateCollator(pad_token_id)
    common = {'num_workers': config.num_workers, 'pin_memory': config.pin_memory and context.device.type == 'cuda', 'persistent_workers': config.num_workers > 0, 'collate_fn': collator}
    family_loader: Optional[DataLoader] = None
    family_sampler: Any = None
    if config.variant in {'A', 'B2', 'B3'}:
        train_sampler = DistributedNegativePaddingSampler(train_records, y2_positive_min_value=runtime_config.y2_positive_min_value, rank=context.rank, world_size=context.world_size, seed=config.seed) if context.enabled else None
        train_loader = DataLoader(train_dataset, batch_size=config.train_batch_size, shuffle=train_sampler is None, sampler=train_sampler, **common)
        if config.variant in {'B2', 'B3'}:
            if config.family_negative_sampling == 'random':
                family_sampler = DistributedRandomFamilyBatchSampler(train_records, y2_positive_min_value=runtime_config.y2_positive_min_value, max_candidates_per_family=config.max_candidates_per_family, fixed_complete_k=config.family_fixed_complete_k, rank=context.rank, world_size=context.world_size, seed=config.seed, drop_remainder=config.family_sampler_drop_remainder)
            else:
                family_sampler = DistributedTopKFamilyBatchSampler(train_records, y2_positive_min_value=runtime_config.y2_positive_min_value, max_candidates_per_family=config.max_candidates_per_family, fixed_complete_k=config.family_fixed_complete_k, rotation_max_negative_rank=config.family_rotation_max_negative_rank, rank=context.rank, world_size=context.world_size, seed=config.seed, drop_remainder=config.family_sampler_drop_remainder)
            family_loader = DataLoader(train_dataset, batch_sampler=family_sampler, **common)
    else:
        train_sampler = DistributedFamilyBatchSampler(train_records, y2_positive_min_value=runtime_config.y2_positive_min_value, max_candidates_per_family=config.max_candidates_per_family, negative_only_max_candidates=config.negative_only_max_candidates, negative_only_family_ratio=config.negative_only_family_ratio, rank=context.rank, world_size=context.world_size, seed=config.seed, drop_remainder=config.family_sampler_drop_remainder)
        train_loader = DataLoader(train_dataset, batch_sampler=train_sampler, **common)
    validation_loader: Optional[DataLoader] = None
    if not config.skip_validation:
        validation_dataset = CandidateDataset(validation_records, prompt_encoder, runtime_config.y2_positive_min_value)
        validation_sampler = DistributedEvalSampler(validation_dataset, rank=context.rank, world_size=context.world_size) if context.enabled else None
        validation_loader = DataLoader(validation_dataset, batch_size=config.eval_batch_size, shuffle=False, sampler=validation_sampler, **common)
    return (train_loader, validation_loader, train_sampler, family_loader, family_sampler)

def _save_checkpoint(checkpoint_dir: Path, model: nn.Module, tokenizer: Any, runtime_config: Any, stage3_config: Stage3Config, metrics: Dict[str, Any], prompt_version: str, epoch: int, global_step: int, source_checkpoint: Path) -> None:
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    save_model_components(unwrap_model(model), tokenizer, checkpoint_dir, runtime_config, metrics, prompt_version)
    runtime_config.save_json(checkpoint_dir / 'stage1_config.json')
    stage3_config.save_json(checkpoint_dir / 'stage3_config.json')
    metadata = {'stage3_variant': stage3_config.variant, 'initialization_mode': stage3_config.initialization_mode, 'source_stage1_checkpoint': str(source_checkpoint.resolve()), 'stage2_selection_file': None if stage3_config.train_files else str(Path(stage3_config.selection_file).resolve()), 'training_files': [str(Path(path).resolve()) for path in stage3_config.train_files] if stage3_config.train_files else None, 'epoch': epoch, 'global_step': global_step, 'prompt_version': prompt_version, 'primary_score': 'sigmoid(logit_y1)', 'classifier_architecture': 'dual_y1_y2_head' if runtime_config.use_y2_head else 'single_y1_head', 'objective': {'loss_weight_y1': stage3_config.loss_weight_y1, 'loss_weight_y2': stage3_config.loss_weight_y2, 'use_y2_head': runtime_config.use_y2_head, 'family_rank_loss_weight': stage3_config.family_rank_loss_weight, 'family_rank_loss_type': stage3_config.family_rank_loss_type, 'family_rank_margin': stage3_config.family_rank_margin, 'family_rank_temperature': stage3_config.family_rank_temperature, 'positive_anchor_temperature': stage3_config.positive_anchor_temperature, 'family_rank_weight_warmup_ratio': stage3_config.family_rank_weight_warmup_ratio, 'family_keep_margin': stage3_config.family_keep_margin, 'family_tail_margin': stage3_config.family_tail_margin, 'family_tail_at3_margin': stage3_config.family_tail_at3_margin, 'family_tail_at5_margin': stage3_config.family_tail_at5_margin, 'family_keep_weight': stage3_config.family_keep_weight, 'family_tail_at3_weight': stage3_config.family_tail_at3_weight, 'family_tail_at5_weight': stage3_config.family_tail_at5_weight, 'family_fixed_complete_k': stage3_config.family_fixed_complete_k, 'family_rotation_max_negative_rank': stage3_config.family_rotation_max_negative_rank, 'family_negative_sampling': stage3_config.family_negative_sampling, 'family_stream_schedule': stage3_config.family_stream_schedule, 'evidence_dropout_probability': stage3_config.evidence_dropout_probability, 'evidence_dropout_groups': list(stage3_config.evidence_dropout_groups)}, 'metrics': metrics}
    temporary = checkpoint_dir / 'stage3_metadata.json.tmp'
    temporary.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(checkpoint_dir / 'stage3_metadata.json')

def _train_one_epoch(model: nn.Module, loader: DataLoader, sampler: Any, objective: Stage3Objective, optimizer: torch.optim.Optimizer, scheduler: Any, scaler: Any, runtime_config: Any, config: Stage3Config, context: DistributedContext, epoch_index: int, accumulation_steps: int, global_step: int, logger: logging.Logger) -> tuple[int, Dict[str, float]]:
    if sampler is not None and hasattr(sampler, 'set_epoch'):
        sampler.set_epoch(epoch_index)
    if hasattr(loader.dataset, 'set_epoch'):
        loader.dataset.set_epoch(epoch_index)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    keys = ('loss', 'loss_candidate', 'loss_y1', 'loss_y2', 'loss_family_rank')
    running = {key: 0.0 for key in keys}
    windows = {key: deque(maxlen=config.log_window_batches) for key in keys}
    valid_rank_families = 0
    masked_training_examples = 0
    batches = 0
    total_batches = len(loader)
    started = time.time()
    progress = tqdm(loader, desc=f'Stage3-{config.variant} epoch {epoch_index + 1}/{config.epochs}', disable=not context.is_main, dynamic_ncols=True)
    for (step, batch) in enumerate(progress):
        family_ids = list(batch['family_id'])
        masked_training_examples += sum((bool(groups) for groups in batch.get('masked_evidence_groups', [])))
        group_start = step // accumulation_steps * accumulation_steps
        group_size = min(accumulation_steps, total_batches - group_start)
        update_step = step + 1 == total_batches or (step + 1) % accumulation_steps == 0
        sync_context = model.no_sync() if context.enabled and hasattr(model, 'no_sync') and (not update_step) else nullcontext()
        batch = _move_batch(batch, context.device, include_y2=runtime_config.use_y2_head)
        with sync_context:
            with _autocast_context(runtime_config, context.device):
                outputs = model(input_ids=batch['input_ids'], attention_mask=batch['attention_mask'], cls_index=batch['cls_index'])
                losses = objective(outputs['logits_y1'], outputs.get('logits_y2'), batch['y1'], batch['y2'] if runtime_config.use_y2_head else None, family_ids)
                scaled_loss = losses['loss'] / group_size
            if scaler is not None:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()
        if update_step:
            if scaler is not None:
                scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1
        batches += 1
        valid_rank_families += int(losses['rank_valid_families'])
        for key in keys:
            value = float(losses[key].detach().float().item())
            running[key] += value
            windows[key].append(value)
        if context.is_main:
            progress.set_postfix(avg=f"{running['loss'] / batches:.4f}", win=f"{sum(windows['loss']) / len(windows['loss']):.4f}", rank=f"{sum(windows['loss_family_rank']) / len(windows['loss_family_rank']):.4f}", step=global_step)
            if update_step and global_step % config.log_every_steps == 0:
                logger.info('epoch=%d global_step=%d loss_epoch_avg=%.6f loss_window=%.6f loss_y1_window=%.6f loss_y2_window=%.6f rank_window=%.6f lr=%.3e', epoch_index + 1, global_step, running['loss'] / batches, sum(windows['loss']) / len(windows['loss']), sum(windows['loss_y1']) / len(windows['loss_y1']), sum(windows['loss_y2']) / len(windows['loss_y2']), sum(windows['loss_family_rank']) / len(windows['loss_family_rank']), optimizer.param_groups[0]['lr'])
    metrics = {f'train_{key}': value / max(1, batches) for (key, value) in running.items()}
    metrics.update({'train_batches': float(batches), 'train_rank_valid_family_batches': float(valid_rank_families), 'train_masked_evidence_examples': float(masked_training_examples), 'train_seconds': time.time() - started})
    return (global_step, metrics)

def _backward(loss: torch.Tensor, scaler: Any) -> None:
    if scaler is not None:
        scaler.scale(loss).backward()
    else:
        loss.backward()

def _train_one_epoch_dual_stream(model: nn.Module, candidate_loader: DataLoader, candidate_sampler: Any, family_loader: DataLoader, family_sampler: Any, candidate_objective: nn.Module, family_objective: nn.Module, optimizer: torch.optim.Optimizer, scheduler: Any, scaler: Any, runtime_config: Any, config: Stage3Config, context: DistributedContext, epoch_index: int, accumulation_steps: int, global_step: int, total_training_steps: int, logger: logging.Logger) -> tuple[int, Dict[str, float]]:
    for sampler in (candidate_sampler, family_sampler):
        if sampler is not None and hasattr(sampler, 'set_epoch'):
            sampler.set_epoch(epoch_index)
    if hasattr(candidate_loader.dataset, 'set_epoch'):
        candidate_loader.dataset.set_epoch(epoch_index)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    candidate_iterator = iter(candidate_loader)
    family_iterator = iter(family_loader)
    candidate_batch_count = len(candidate_loader)
    family_batch_count = len(family_loader)
    updates_per_epoch = math.ceil(candidate_batch_count / accumulation_steps)
    if config.family_stream_schedule == 'even':
        family_batches_by_update = [(update_index + 1) * family_batch_count // updates_per_epoch - update_index * family_batch_count // updates_per_epoch for update_index in range(updates_per_epoch)]
    else:
        (family_base, family_remainder) = divmod(family_batch_count, updates_per_epoch)
        family_batches_by_update = [family_base + int(update_index < family_remainder) for update_index in range(updates_per_epoch)]
    if sum(family_batches_by_update) != family_batch_count:
        raise RuntimeError(f'{config.variant} failed to allocate every family batch exactly once')
    rank_warmup_steps = int(math.ceil(config.family_rank_weight_warmup_ratio * total_training_steps))
    candidate_running = {'loss': 0.0, 'loss_y1': 0.0, 'loss_y2': 0.0}
    family_running = {'loss': 0.0, 'loss_keep': 0.0, 'loss_tail_at3': 0.0, 'loss_tail_at5': 0.0, 'weighted_loss': 0.0, 'lambda': 0.0}
    candidate_windows = {key: deque(maxlen=config.log_window_batches) for key in candidate_running}
    family_windows = {key: deque(maxlen=config.log_window_batches) for key in family_running}
    valid_families = 0
    valid_tail_at3_families = 0
    valid_tail_at5_families = 0
    smooth_diagnostics = {'valid_keep': 0.0, 'valid_tail3': 0.0, 'valid_tail5': 0.0, 'active_keep': 0.0, 'active_tail3': 0.0, 'active_tail5': 0.0, 'sum_keep_violation': 0.0, 'sum_tail3_violation': 0.0, 'sum_tail5_violation': 0.0}
    masked_training_examples = 0
    candidate_batches_seen = 0
    family_batches_seen = 0
    started = time.time()
    progress = tqdm(range(updates_per_epoch), desc=f'Stage3-{config.variant} epoch {epoch_index + 1}/{config.epochs}', disable=not context.is_main, dynamic_ncols=True)
    for update_index in progress:
        remaining_candidates = candidate_batch_count - candidate_batches_seen
        candidate_group_size = min(accumulation_steps, remaining_candidates)
        family_group_size = family_batches_by_update[update_index]
        if candidate_group_size <= 0:
            raise RuntimeError(f'{config.variant} candidate stream ended before its update schedule')
        next_global_step = global_step + 1
        if rank_warmup_steps > 0:
            rank_weight = config.family_rank_loss_weight * min(1.0, next_global_step / rank_warmup_steps)
        else:
            rank_weight = config.family_rank_loss_weight
        for candidate_offset in range(candidate_group_size):
            batch = next(candidate_iterator)
            family_ids = list(batch['family_id'])
            masked_training_examples += sum((bool(groups) for groups in batch.get('masked_evidence_groups', [])))
            sync_now = family_group_size == 0 and candidate_offset == candidate_group_size - 1
            sync_context = nullcontext() if sync_now or not context.enabled or (not hasattr(model, 'no_sync')) else model.no_sync()
            batch = _move_batch(batch, context.device, include_y2=runtime_config.use_y2_head)
            with sync_context:
                with _autocast_context(runtime_config, context.device):
                    outputs = model(input_ids=batch['input_ids'], attention_mask=batch['attention_mask'], cls_index=batch['cls_index'])
                    candidate_losses = candidate_objective(outputs['logits_y1'], outputs.get('logits_y2'), batch['y1'], batch['y2'] if runtime_config.use_y2_head else None)
                    scaled_candidate_loss = candidate_losses['loss'] / candidate_group_size
                _backward(scaled_candidate_loss, scaler)
            candidate_batches_seen += 1
            for key in candidate_running:
                source_key = 'loss' if key == 'loss' else key
                value = float(candidate_losses[source_key].detach().float().item())
                candidate_running[key] += value
                candidate_windows[key].append(value)
        for family_offset in range(family_group_size):
            batch = next(family_iterator)
            family_ids = list(batch['family_id'])
            sync_now = family_offset == family_group_size - 1
            sync_context = nullcontext() if sync_now or not context.enabled or (not hasattr(model, 'no_sync')) else model.no_sync()
            batch = _move_batch(batch, context.device, include_y2=runtime_config.use_y2_head)
            with sync_context:
                with _autocast_context(runtime_config, context.device):
                    outputs = model(input_ids=batch['input_ids'], attention_mask=batch['attention_mask'], cls_index=batch['cls_index'])
                    family_losses = family_objective(outputs['logits_y1'], batch['y1'], family_ids)
                    scaled_family_loss = rank_weight * family_losses['loss'] / max(1, family_group_size)
                    if runtime_config.use_y2_head:
                        scaled_family_loss = scaled_family_loss + 0.0 * outputs['logits_y2'].sum()
                _backward(scaled_family_loss, scaler)
            family_batches_seen += 1
            raw_family_loss = float(family_losses['loss'].detach().float().item())
            values = {'loss': raw_family_loss, 'loss_keep': float(family_losses['loss_keep'].detach().float().item()), 'loss_tail_at3': float(family_losses['loss_tail_at3'].detach().float().item()), 'loss_tail_at5': float(family_losses['loss_tail_at5'].detach().float().item()), 'weighted_loss': rank_weight * raw_family_loss, 'lambda': rank_weight}
            for (key, value) in values.items():
                family_running[key] += value
                family_windows[key].append(value)
            valid_families += int(family_losses['valid_families'])
            valid_tail_at3_families += int(family_losses['valid_tail_at3_families'])
            valid_tail_at5_families += int(family_losses['valid_tail_at5_families'])
            if 'active_keep_families' in family_losses:
                valid_keep = int(family_losses['valid_families'])
                valid_tail3 = int(family_losses['valid_tail_at3_families'])
                valid_tail5 = int(family_losses['valid_tail_at5_families'])
                smooth_diagnostics['valid_keep'] += valid_keep
                smooth_diagnostics['valid_tail3'] += valid_tail3
                smooth_diagnostics['valid_tail5'] += valid_tail5
                smooth_diagnostics['active_keep'] += int(family_losses['active_keep_families'])
                smooth_diagnostics['active_tail3'] += int(family_losses['active_tail_at3_families'])
                smooth_diagnostics['active_tail5'] += int(family_losses['active_tail_at5_families'])
                smooth_diagnostics['sum_keep_violation'] += float(family_losses['mean_keep_violation'].detach().float().item()) * valid_keep
                smooth_diagnostics['sum_tail3_violation'] += float(family_losses['mean_tail_at3_violation'].detach().float().item()) * valid_tail3
                smooth_diagnostics['sum_tail5_violation'] += float(family_losses['mean_tail_at5_violation'].detach().float().item()) * valid_tail5
        if scaler is not None:
            scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        global_step += 1
        if context.is_main:
            candidate_window = sum(candidate_windows['loss']) / max(1, len(candidate_windows['loss']))
            family_window = sum(family_windows['loss']) / max(1, len(family_windows['loss']))
            progress.set_postfix(cand=f'{candidate_window:.4f}', family=f'{family_window:.4f}', lam=f'{rank_weight:.3f}', step=global_step)
            if global_step % config.log_every_steps == 0:
                logger.info('epoch=%d global_step=%d candidate_loss_window=%.6f candidate_y1_window=%.6f candidate_y2_window=%.6f family_loss_window=%.6f family_keep_window=%.6f family_tail3_window=%.6f family_tail5_window=%.6f family_lambda=%.4f lr=%.3e', epoch_index + 1, global_step, candidate_window, sum(candidate_windows['loss_y1']) / max(1, len(candidate_windows['loss_y1'])), sum(candidate_windows['loss_y2']) / max(1, len(candidate_windows['loss_y2'])), family_window, sum(family_windows['loss_keep']) / max(1, len(family_windows['loss_keep'])), sum(family_windows['loss_tail_at3']) / max(1, len(family_windows['loss_tail_at3'])), sum(family_windows['loss_tail_at5']) / max(1, len(family_windows['loss_tail_at5'])), rank_weight, optimizer.param_groups[0]['lr'])
    try:
        next(candidate_iterator)
        raise RuntimeError(f'{config.variant} left candidate batches unconsumed')
    except StopIteration:
        pass
    try:
        next(family_iterator)
        raise RuntimeError(f'{config.variant} left family batches unconsumed')
    except StopIteration:
        pass
    candidate_denominator = max(1, candidate_batches_seen)
    family_denominator = max(1, family_batches_seen)
    candidate_mean = candidate_running['loss'] / candidate_denominator
    weighted_family_mean = family_running['weighted_loss'] / family_denominator
    smooth_metrics: Dict[str, float] = {}
    if config.variant == 'B3':
        diagnostic_keys = tuple(smooth_diagnostics)
        diagnostic_tensor = torch.tensor([smooth_diagnostics[key] for key in diagnostic_keys], dtype=torch.float64, device=context.device)
        if context.enabled:
            dist.all_reduce(diagnostic_tensor, op=dist.ReduceOp.SUM)
        global_diagnostics = {key: float(value) for (key, value) in zip(diagnostic_keys, diagnostic_tensor.cpu().tolist())}

        def ratio(numerator: str, denominator: str) -> float:
            return global_diagnostics[numerator] / max(1.0, global_diagnostics[denominator])
        smooth_metrics = {'train_family_keep_active_ratio': ratio('active_keep', 'valid_keep'), 'train_family_tail_at3_active_ratio': ratio('active_tail3', 'valid_tail3'), 'train_family_tail_at5_active_ratio': ratio('active_tail5', 'valid_tail5'), 'train_family_keep_violation_mean': ratio('sum_keep_violation', 'valid_keep'), 'train_family_tail_at3_violation_mean': ratio('sum_tail3_violation', 'valid_tail3'), 'train_family_tail_at5_violation_mean': ratio('sum_tail5_violation', 'valid_tail5'), 'train_family_diagnostic_families_global': global_diagnostics['valid_keep']}
    metrics = {'train_loss': candidate_mean + weighted_family_mean, 'train_loss_candidate': candidate_mean, 'train_loss_y1': candidate_running['loss_y1'] / candidate_denominator, 'train_loss_y2': candidate_running['loss_y2'] / candidate_denominator, 'train_loss_family_rank': family_running['loss'] / family_denominator, 'train_loss_family_keep': family_running['loss_keep'] / family_denominator, 'train_loss_family_tail_at3': family_running['loss_tail_at3'] / family_denominator, 'train_loss_family_tail_at5': family_running['loss_tail_at5'] / family_denominator, 'train_loss_family_weighted': weighted_family_mean, 'train_family_lambda_mean': family_running['lambda'] / family_denominator, 'train_candidate_batches': float(candidate_batches_seen), 'train_family_batches': float(family_batches_seen), 'train_optimizer_updates': float(updates_per_epoch), 'train_rank_valid_family_batches': float(valid_families), 'train_rank_valid_tail_at3_batches': float(valid_tail_at3_families), 'train_rank_valid_tail_at5_batches': float(valid_tail_at5_families), 'train_masked_evidence_examples': float(masked_training_examples), 'train_seconds': time.time() - started}
    metrics.update(smooth_metrics)
    return (global_step, metrics)

def _augment_stage3_validation_metrics(metrics: Dict[str, float]) -> Dict[str, float]:
    output = dict(metrics)
    required = ('family_complete_hit_at_3_y1', 'family_complete_hit_at_5_y1', 'family_complete_hit_at_10_y1')
    if all((key in output for key in required)):
        values = [float(output[key]) for key in required]
        output['family_complete_topk_composite_y1'] = 0.5 * values[0] + 0.3 * values[1] + 0.2 * values[2] if all((math.isfinite(value) for value in values)) else float('nan')
    return output

def _passes_top1_checkpoint_guard(metrics: Mapping[str, float], initial_metrics: Optional[Mapping[str, float]], max_family_drop: Optional[int]) -> bool:
    if max_family_drop is None:
        return True
    if initial_metrics is None:
        raise ValueError('Top-1 checkpoint guard requires initial validation metrics')
    family_count = int(round(float(initial_metrics['family_count_y1'])))
    if family_count <= 0:
        raise ValueError('Top-1 checkpoint guard requires evaluable y1 families')
    for metric_name in ('family_hit_at_1_y1', 'family_complete_hit_at_1_y1'):
        initial_count = int(round(float(initial_metrics[metric_name]) * family_count))
        current_count = int(round(float(metrics[metric_name]) * family_count))
        if current_count < initial_count - max_family_drop:
            return False
    return True

def run_stage3_training(config: Stage3Config) -> None:
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    config.validate(require_inputs=True)
    context = initialize_distributed(config.ddp_backend)
    output_dir = Path(config.output_dir)
    try:
        output_error = None
        if context.is_main:
            try:
                _prepare_output_dir(output_dir, config.overwrite_output_dir)
            except Exception as exc:
                output_error = f'{type(exc).__name__}: {exc}'
        if context.enabled:
            payload = [output_error]
            dist.broadcast_object_list(payload, src=0)
            output_error = payload[0]
        if output_error:
            raise RuntimeError(output_error)
        barrier(context)
        logger = _setup_logger(output_dir, context)
        checkpoint_dir: Optional[Path]
        checkpoint_argument: Optional[str]
        if config.initialization_mode == 'stage1_checkpoint':
            checkpoint_dir = config.resolved_checkpoint_dir().resolve()
            checkpoint_argument = str(checkpoint_dir)
            stage2_summary = _validate_stage2_checkpoint_provenance(config, checkpoint_dir, logger)
            stage1_config = load_stage1_config(str(checkpoint_dir / 'stage1_config.json'))
            source_model = checkpoint_dir
        else:
            checkpoint_dir = None
            checkpoint_argument = None
            stage2_summary = {}
            stage1_config = load_stage1_config(config.base_stage1_config_file)
            source_model = Path(stage1_config.model_name_or_path).resolve()
        runtime_config = _runtime_stage1_config(stage1_config, config)
        runtime_config.validate()
        seed_everything(config.seed, context.rank, config.deterministic)
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = config.allow_tf32
            torch.backends.cudnn.allow_tf32 = config.allow_tf32
        tokenizer = load_tokenizer(runtime_config, checkpoint_argument)
        prompt_encoder = StructuredPromptEncoder(tokenizer=tokenizer, max_length=runtime_config.max_length, cls_token=runtime_config.cls_token, include_fewshots=runtime_config.include_fewshots, case_head_fraction=runtime_config.case_head_fraction, readout_mode=runtime_config.readout_mode)
        stage1_metadata_path = checkpoint_dir / 'stage1_metadata.json' if checkpoint_dir is not None else None
        stage1_metadata = json.loads(stage1_metadata_path.read_text(encoding='utf-8')) if stage1_metadata_path is not None and stage1_metadata_path.is_file() else {}
        checkpoint_prompt_version = stage1_metadata.get('prompt_version')
        if checkpoint_prompt_version and checkpoint_prompt_version != prompt_encoder.prompt_version and (not config.allow_prompt_version_mismatch):
            raise ValueError(f'Prompt version mismatch between Stage-1 checkpoint and current code: {checkpoint_prompt_version!r} != {prompt_encoder.prompt_version!r}')
        if config.train_files:
            (train_records, train_input_summary) = load_full_training_records(list(config.train_files), config, runtime_config.y2_positive_min_value)
        else:
            (train_records, train_input_summary) = load_selected_training_records(config, runtime_config.y2_positive_min_value)
        if config.skip_validation:
            validation_paths: List[str] = []
            validation_records: List[Dict[str, Any]] = []
            validation_input_summary: Dict[str, Any] = {'validation_skipped': True, 'raw_validation_records': 0, 'kept_validation_records': 0}
        else:
            validation_paths = list(config.validation_files or runtime_config.val_files)
            (validation_records, validation_input_summary) = load_validation_records(validation_paths, config, runtime_config.y2_positive_min_value)
            if config.require_disjoint_families:
                validate_family_disjoint(train_records, validation_records)
        train_stats = label_statistics(train_records, runtime_config.y2_positive_min_value)
        validation_stats = label_statistics(validation_records, runtime_config.y2_positive_min_value)
        if train_stats.y1_positive == 0:
            raise ValueError('Stage-3 selection contains no y1 positive candidates')
        (train_loader, validation_loader, train_sampler, family_loader, family_sampler) = _build_loaders(config, runtime_config, train_records, validation_records, prompt_encoder, tokenizer.pad_token_id, context)
        model = build_stage1_model(runtime_config, tokenizer, context.device, checkpoint_argument)
        model.to(context.device)
        optimizer = _build_optimizer(model, runtime_config)
        accumulation_steps = config.resolved_accumulation(context.world_size)
        updates_per_epoch = math.ceil(len(train_loader) / accumulation_steps)
        total_training_steps = config.epochs * updates_per_epoch
        warmup_steps = int(config.warmup_ratio * total_training_steps)
        scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_training_steps)
        scaler = torch.amp.GradScaler('cuda', enabled=True) if context.device.type == 'cuda' and runtime_config.precision == 'fp16' else None
        (candidate_objective, candidate_loss_stats) = build_multitask_loss(runtime_config, train_records, context.device)
        family_objective: Optional[nn.Module] = None
        objective: Optional[Stage3Objective] = None
        if config.variant == 'B2':
            family_objective = TopKDualAnchorFamilyLoss(keep_margin=config.family_keep_margin, tail_margin=config.family_tail_margin, positive_anchor_temperature=config.positive_anchor_temperature, keep_weight=config.family_keep_weight, tail_at3_weight=config.family_tail_at3_weight, tail_at5_weight=config.family_tail_at5_weight).to(context.device)
        elif config.variant == 'B3':
            family_objective = SmoothTopKDualAnchorFamilyLoss(keep_margin=config.family_keep_margin, tail_at3_margin=config.family_tail_at3_margin, tail_at5_margin=config.family_tail_at5_margin, rank_temperature=config.family_rank_temperature, positive_anchor_temperature=config.positive_anchor_temperature, keep_weight=config.family_keep_weight, tail_at3_weight=config.family_tail_at3_weight, tail_at5_weight=config.family_tail_at5_weight).to(context.device)
        else:
            rank_loss_class = CompleteRecoveryFamilyRankingLoss if config.family_rank_loss_type == 'complete_recovery' else SoftBestFamilyRankingLoss
            objective = Stage3Objective(candidate_objective=candidate_objective, rank_objective=rank_loss_class(margin=config.family_rank_margin, rank_temperature=config.family_rank_temperature, positive_anchor_temperature=config.positive_anchor_temperature), rank_weight=config.family_rank_loss_weight).to(context.device)
        if context.enabled:
            model = DDP(model, device_ids=[context.local_rank], output_device=context.local_rank, find_unused_parameters=False, broadcast_buffers=False)
        if context.is_main:
            data_summary = {'variant': config.variant, 'initialization_mode': config.initialization_mode, 'source_model': str(source_model), 'selection_file': None if config.train_files else str(Path(config.selection_file).resolve()), 'training_files': [str(Path(path).resolve()) for path in config.train_files] if config.train_files else None, 'validation_files': [str(Path(path).resolve()) for path in validation_paths], 'validation_skipped': config.skip_validation, 'selection_policy': stage2_summary.get('selection_policy', {}), 'family_rank_loss_type': config.family_rank_loss_type, 'family_negative_sampling': config.family_negative_sampling, 'family_stream_schedule': config.family_stream_schedule, 'evidence_dropout_probability': config.evidence_dropout_probability, 'evidence_dropout_groups': list(config.evidence_dropout_groups), 'train_input': train_input_summary, 'validation_input': validation_input_summary, 'train_labels': asdict(train_stats), 'validation_labels': asdict(validation_stats), 'candidate_ddp_negative_padding_per_epoch': int(getattr(train_sampler, 'padding_size', 0)), 'prompt_version': prompt_encoder.prompt_version}
            (output_dir / 'data_summary.json').write_text(json.dumps(data_summary, ensure_ascii=False, indent=2), encoding='utf-8')
            config.save_json(output_dir / 'stage3_config.json')
            logger.info('Data summary: %s', json.dumps(data_summary, ensure_ascii=False))
            logger.info('Runtime: device=%s world_size=%d train_micro_batches_per_rank=%d accumulation=%d approximate_global_candidate_batch=%d updates_per_epoch=%d', context.device, context.world_size, len(train_loader), accumulation_steps, (config.train_batch_size if config.variant in {'A', 'B2', 'B3'} else config.max_candidates_per_family) * context.world_size * accumulation_steps, updates_per_epoch)
            if config.variant in {'A', 'B2', 'B3'}:
                logger.info('Candidate sampler: unique_records=%d negative_padding_global_per_epoch=%d samples_per_rank=%d', len(train_records), int(getattr(train_sampler, 'padding_size', 0)), len(train_sampler) if train_sampler is not None else len(train_records))
            logger.info('Trainable parameters: %s', json.dumps(trainable_parameter_summary(unwrap_model(model))))
            optimizer_summary = [{'group_name': group.get('group_name', 'unnamed'), 'learning_rate': group['lr'], 'weight_decay': group['weight_decay'], 'parameters': sum((parameter.numel() for parameter in group['params']))} for group in optimizer.param_groups]
            logger.info('Optimizer groups: %s', json.dumps(optimizer_summary))
            logger.info('Candidate loss: %s | family_rank_type=%s weight=%.4f margin=%.4f evidence_dropout=%.3f', asdict(candidate_loss_stats), config.family_rank_loss_type, config.family_rank_loss_weight, config.family_rank_margin, config.evidence_dropout_probability)
            if config.variant == 'B':
                logger.info('Family sampler: positive_families=%d negative_only_available=%d negative_only_per_epoch=%d family_batches_per_rank=%d max_candidates_per_family=%d', len(train_sampler.positive_family_ids), len(train_sampler.negative_only_family_ids), train_sampler.negative_only_per_epoch, len(train_sampler), config.max_candidates_per_family)
            elif config.variant in {'B2', 'B3'}:
                if family_loader is None or family_sampler is None:
                    raise RuntimeError(f'Stage3-{config.variant} family loader was not constructed')
                logger.info('%s dual stream: candidate_batches_per_rank=%d family_batches_per_rank=%d positive_families_global=%d negative_only_families_candidate_stream=%d max_candidates_per_family=%d fixed_complete_k=%d rotation_max_negative_rank=%d negative_sampling=%s family_stream_schedule=%s', config.variant, len(train_loader), len(family_loader), len(family_sampler.positive_family_ids), len(family_sampler.negative_only_family_ids), config.max_candidates_per_family, config.family_fixed_complete_k, config.family_rotation_max_negative_rank, config.family_negative_sampling, config.family_stream_schedule)
        metrics_path = output_dir / 'metrics.jsonl'
        best_metric = -math.inf if config.selection_mode == 'max' else math.inf
        best_epoch = -1
        global_step = 0
        initial_metrics: Optional[Dict[str, float]] = None
        if config.evaluate_before_training:
            if validation_loader is None:
                raise RuntimeError('Validation loader is unavailable while validation is enabled')
            initial_metrics = _augment_stage3_validation_metrics(_evaluate(model, validation_loader, runtime_config, context))
            if config.selection_metric not in initial_metrics:
                raise KeyError(f'selection_metric={config.selection_metric!r} unavailable; choose one of {sorted(initial_metrics)}')
            best_metric = float(initial_metrics[config.selection_metric])
            if not math.isfinite(best_metric):
                raise ValueError(f'Initial selection metric is not finite: {config.selection_metric}={best_metric}')
            best_epoch = 0
            if context.is_main:
                row = {'epoch': 0, 'global_step': 0, 'stage': 'before_stage3_training', 'selected_metric': config.selection_metric, 'selected_value': best_metric, 'is_best': True, **_json_safe(initial_metrics)}
                with metrics_path.open('a', encoding='utf-8') as handle:
                    handle.write(json.dumps(row, ensure_ascii=False) + '\n')
                if config.save_best_checkpoint:
                    _save_checkpoint(output_dir / 'best', model, tokenizer, runtime_config, config, _json_safe(initial_metrics), prompt_encoder.prompt_version, epoch=0, global_step=0, source_checkpoint=source_model)
                logger.info('Initial model validation baseline: %s=%.6f', config.selection_metric, best_metric)
        barrier(context)
        epochs_without_improvement = 0
        for epoch_index in range(config.epochs):
            if config.variant in {'B2', 'B3'}:
                if family_loader is None or family_sampler is None or family_objective is None:
                    raise RuntimeError(f'Stage3-{config.variant} objectives/loaders are incomplete')
                (global_step, train_metrics) = _train_one_epoch_dual_stream(model=model, candidate_loader=train_loader, candidate_sampler=train_sampler, family_loader=family_loader, family_sampler=family_sampler, candidate_objective=candidate_objective, family_objective=family_objective, optimizer=optimizer, scheduler=scheduler, scaler=scaler, runtime_config=runtime_config, config=config, context=context, epoch_index=epoch_index, accumulation_steps=accumulation_steps, global_step=global_step, total_training_steps=total_training_steps, logger=logger)
            else:
                if objective is None:
                    raise RuntimeError('Stage3 objective was not constructed')
                (global_step, train_metrics) = _train_one_epoch(model, train_loader, train_sampler, objective, optimizer, scheduler, scaler, runtime_config, config, context, epoch_index, accumulation_steps, global_step, logger)
            if config.skip_validation:
                if context.is_main:
                    safe_metrics = _json_safe(train_metrics)
                    row = {'epoch': epoch_index + 1, 'global_step': global_step, 'stage': f'stage3_{config.variant.lower()}', 'validation_skipped': True, **safe_metrics}
                    with metrics_path.open('a', encoding='utf-8') as handle:
                        handle.write(json.dumps(row, ensure_ascii=False) + '\n')
                    logger.info('Training epoch %d (validation skipped): %s', epoch_index + 1, json.dumps(row, ensure_ascii=False))
                    current_checkpoint = output_dir / f'epoch_{epoch_index + 1:02d}'
                    _save_checkpoint(current_checkpoint, model, tokenizer, runtime_config, config, safe_metrics, prompt_encoder.prompt_version, epoch_index + 1, global_step, source_model)
                    latest = {'checkpoint': str(current_checkpoint.resolve()), 'epoch': epoch_index + 1, 'global_step': global_step}
                    (output_dir / 'latest.json').write_text(json.dumps(latest, indent=2), encoding='utf-8')
                barrier(context)
                continue
            if validation_loader is None:
                raise RuntimeError('Validation loader is unavailable while validation is enabled')
            validation_metrics = _augment_stage3_validation_metrics(_evaluate(model, validation_loader, runtime_config, context))
            metrics = {**train_metrics, **validation_metrics}
            selected_value = float(metrics[config.selection_metric])
            if not math.isfinite(selected_value):
                raise ValueError(f'Selection metric is not finite: {config.selection_metric}={selected_value}')
            guard_passed = _passes_top1_checkpoint_guard(metrics, initial_metrics, config.selection_top1_guard_max_family_drop)
            improved = guard_passed and _is_improved(selected_value, best_metric, config.selection_mode)
            if improved:
                best_metric = selected_value
                best_epoch = epoch_index + 1
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
            if context.is_main:
                safe_metrics = _json_safe(metrics)
                row = {'epoch': epoch_index + 1, 'global_step': global_step, 'stage': f'stage3_{config.variant.lower()}', 'selected_metric': config.selection_metric, 'selected_value': selected_value, 'selection_top1_guard_passed': guard_passed, 'is_best': improved, **safe_metrics}
                with metrics_path.open('a', encoding='utf-8') as handle:
                    handle.write(json.dumps(row, ensure_ascii=False) + '\n')
                logger.info('Validation epoch %d: %s', epoch_index + 1, json.dumps(row, ensure_ascii=False))
                current_checkpoint = output_dir / f'epoch_{epoch_index + 1:02d}' if config.save_every_epoch else output_dir / 'last'
                _save_checkpoint(current_checkpoint, model, tokenizer, runtime_config, config, safe_metrics, prompt_encoder.prompt_version, epoch_index + 1, global_step, source_model)
                if improved and config.save_best_checkpoint:
                    _save_checkpoint(output_dir / 'best', model, tokenizer, runtime_config, config, safe_metrics, prompt_encoder.prompt_version, epoch_index + 1, global_step, source_model)
                    logger.info('New Stage3-%s best: epoch=%d %s=%.6f', config.variant, best_epoch, config.selection_metric, best_metric)
                latest = {'checkpoint': str(current_checkpoint.resolve()), 'epoch': epoch_index + 1, 'global_step': global_step}
                (output_dir / 'latest.json').write_text(json.dumps(latest, indent=2), encoding='utf-8')
            barrier(context)
            if config.early_stopping_patience > 0 and epochs_without_improvement >= config.early_stopping_patience:
                if context.is_main:
                    logger.info('Early stopping after epoch %d', epoch_index + 1)
                break
        if context.is_main:
            if config.skip_validation:
                logger.info('Stage3-%s complete without validation; retained %d epoch checkpoints in %s', config.variant, config.epochs, output_dir)
            elif config.save_best_checkpoint:
                logger.info('Stage3-%s complete. best_epoch=%d best_%s=%.6f checkpoint=%s', config.variant, best_epoch, config.selection_metric, best_metric, output_dir / 'best')
            else:
                logger.info('Stage3-%s complete. best_epoch=%d best_%s=%.6f; best checkpoint saving disabled, retained epoch checkpoints in %s', config.variant, best_epoch, config.selection_metric, best_metric, output_dir)
    finally:
        cleanup_distributed(context)
__all__ = ['run_stage3_training']
