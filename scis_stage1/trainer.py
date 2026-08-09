from __future__ import annotations
import json
import logging
import math
import os
import time
from collections import deque
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup
from .checkpointing import capture_rng_state, load_training_state, save_training_checkpoint, write_latest_pointer
from .config import Stage1Config
from .data import CandidateCollator, CandidateDataset, DistributedRandomFamilyBatchSampler, StructuredPromptEncoder, deduplicate_records, filter_patient_carriers, label_statistics, load_jsonl_files, oversample_y1_positives, validate_family_disjoint
from .distributed import DistributedContext, DistributedEvalSampler, barrier, cleanup_distributed, gather_objects, initialize_distributed, seed_everything, unwrap_model
from .losses import MultiTaskCandidateLoss, build_multitask_loss
from .metrics import compute_validation_metrics
from .modeling import DualHeadCandidateClassifier, build_stage1_model, load_tokenizer, resolve_model_dtype, trainable_parameter_summary
from scis_stage3.losses import SmoothTopKDualAnchorFamilyLoss

def _setup_logger(output_dir: Path, context: DistributedContext) -> logging.Logger:
    logger = logging.getLogger(f'scis_stage1.rank{context.rank}')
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

def _json_safe(values: Dict[str, Any]) -> Dict[str, Any]:
    safe_values: Dict[str, Any] = {}
    for (key, value) in values.items():
        if isinstance(value, (float, np.floating)) and (not math.isfinite(float(value))):
            safe_values[key] = None
        elif isinstance(value, np.generic):
            safe_values[key] = value.item()
        else:
            safe_values[key] = value
    return safe_values

def _build_optimizer(model: nn.Module, config: Stage1Config) -> torch.optim.Optimizer:
    grouped: Dict[str, Dict[str, List[nn.Parameter]]] = {'lora': {'decay': [], 'no_decay': []}, 'cls': {'decay': [], 'no_decay': []}, 'classifier': {'decay': [], 'no_decay': []}}
    for (name, parameter) in model.named_parameters():
        if not parameter.requires_grad:
            continue
        normalized = name.lower()
        if 'trainable_tokens' in normalized or 'embed_tokens' in normalized:
            module_group = 'cls'
        elif normalized.startswith('shared.') or normalized.startswith('head_y1.') or normalized.startswith('head_y2.'):
            module_group = 'classifier'
        else:
            module_group = 'lora'
        use_no_decay = parameter.ndim < 2 or 'norm' in normalized or 'bias' in normalized or (module_group == 'cls')
        grouped[module_group]['no_decay' if use_no_decay else 'decay'].append(parameter)
    learning_rates = {'lora': config.lora_learning_rate, 'cls': config.cls_learning_rate, 'classifier': config.classifier_learning_rate}
    parameter_groups = []
    for module_group in ('lora', 'cls', 'classifier'):
        for decay_name in ('decay', 'no_decay'):
            parameters = grouped[module_group][decay_name]
            if not parameters:
                continue
            parameter_groups.append({'params': parameters, 'lr': learning_rates[module_group], 'weight_decay': config.weight_decay if decay_name == 'decay' else 0.0, 'group_name': f'{module_group}_{decay_name}'})
    if config.use_lora and (not grouped['lora']['decay']) and (not grouped['lora']['no_decay']):
        raise RuntimeError('No trainable LoRA parameters were found')
    if not config.use_lora and (grouped['lora']['decay'] or grouped['lora']['no_decay']):
        raise RuntimeError('The no-LoRA ablation found unexpected trainable backbone parameters')
    if config.readout_mode == 'cls' and (not grouped['cls']['decay']) and (not grouped['cls']['no_decay']):
        raise RuntimeError('No trainable CLS token parameter was found')
    if config.readout_mode != 'cls' and (grouped['cls']['decay'] or grouped['cls']['no_decay']):
        raise RuntimeError(f'readout_mode={config.readout_mode} unexpectedly has a trainable token row')
    if not grouped['classifier']['decay'] and (not grouped['classifier']['no_decay']):
        raise RuntimeError('No trainable classifier parameters were found')
    return torch.optim.AdamW(parameter_groups)

def _autocast_context(config: Stage1Config, device: torch.device):
    if device.type != 'cuda' or config.precision == 'fp32':
        return nullcontext()
    dtype = torch.bfloat16 if config.precision == 'bf16' else torch.float16
    return torch.autocast(device_type='cuda', dtype=dtype)

def _move_batch(batch: Dict[str, Any], device: torch.device, include_y2: bool=True) -> Dict[str, Any]:
    keys = ['input_ids', 'attention_mask', 'cls_index', 'y1']
    if include_y2:
        keys.append('y2')
    for key in keys:
        batch[key] = batch[key].to(device, non_blocking=True)
    return batch

def _train_one_epoch(model: nn.Module, loader: DataLoader, sampler: Any, criterion: MultiTaskCandidateLoss, optimizer: torch.optim.Optimizer, scheduler: Any, scaler: Any, config: Stage1Config, context: DistributedContext, epoch_index: int, accumulation_steps: int, global_step: int, logger: logging.Logger) -> tuple[int, Dict[str, float]]:
    if sampler is not None and hasattr(sampler, 'set_epoch'):
        sampler.set_epoch(epoch_index)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    running = {'loss': 0.0, 'loss_y1': 0.0, 'loss_y2': 0.0}
    batches = 0
    progress = tqdm(loader, desc=f'Train epoch {epoch_index + 1}/{config.epochs}', disable=not context.is_main, dynamic_ncols=True)
    total_batches = len(loader)
    started = time.time()
    for (step, batch) in enumerate(progress):
        group_start = step // accumulation_steps * accumulation_steps
        group_size = min(accumulation_steps, total_batches - group_start)
        update_step = step + 1 == total_batches or (step + 1) % accumulation_steps == 0
        sync_context = model.no_sync() if context.enabled and hasattr(model, 'no_sync') and (not update_step) else nullcontext()
        batch = _move_batch(batch, context.device, include_y2=config.use_y2_head)
        with sync_context:
            with _autocast_context(config, context.device):
                outputs = model(input_ids=batch['input_ids'], attention_mask=batch['attention_mask'], cls_index=batch['cls_index'])
                losses = criterion(outputs['logits_y1'], outputs.get('logits_y2'), batch['y1'], batch['y2'] if config.use_y2_head else None)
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
        for key in running:
            running[key] += float(losses[key].detach().float().item())
        if context.is_main:
            progress.set_postfix(loss=f"{running['loss'] / batches:.4f}", y1=f"{running['loss_y1'] / batches:.4f}", y2=f"{running['loss_y2'] / batches:.4f}", step=global_step)
            if update_step and global_step % config.log_every_steps == 0:
                logger.info('epoch=%d global_step=%d loss=%.6f loss_y1=%.6f loss_y2=%.6f lr=%.3e', epoch_index + 1, global_step, running['loss'] / batches, running['loss_y1'] / batches, running['loss_y2'] / batches, optimizer.param_groups[0]['lr'])
    metrics = {f'train_{key}': value / max(1, batches) for (key, value) in running.items()}
    metrics['train_seconds'] = time.time() - started
    return (global_step, metrics)

def _backward(loss: torch.Tensor, scaler: Any) -> None:
    if scaler is not None:
        scaler.scale(loss).backward()
    else:
        loss.backward()

def _train_one_epoch_with_family_loss(model: nn.Module, candidate_loader: DataLoader, candidate_sampler: Any, family_loader: DataLoader, family_sampler: DistributedRandomFamilyBatchSampler, criterion: MultiTaskCandidateLoss, family_objective: SmoothTopKDualAnchorFamilyLoss, optimizer: torch.optim.Optimizer, scheduler: Any, scaler: Any, config: Stage1Config, context: DistributedContext, epoch_index: int, accumulation_steps: int, global_step: int, total_training_steps: int, logger: logging.Logger) -> tuple[int, Dict[str, float]]:
    for sampler in (candidate_sampler, family_sampler):
        if sampler is not None and hasattr(sampler, 'set_epoch'):
            sampler.set_epoch(epoch_index)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    candidate_iterator = iter(candidate_loader)
    family_iterator = iter(family_loader)
    candidate_batch_count = len(candidate_loader)
    family_batch_count = len(family_loader)
    updates_per_epoch = math.ceil(candidate_batch_count / accumulation_steps)
    family_batches_by_update = [(update_index + 1) * family_batch_count // updates_per_epoch - update_index * family_batch_count // updates_per_epoch for update_index in range(updates_per_epoch)]
    if sum(family_batches_by_update) != family_batch_count:
        raise RuntimeError('Stage 1 did not allocate every family batch exactly once')
    rank_warmup_steps = int(math.ceil(config.family_rank_weight_warmup_ratio * total_training_steps))
    candidate_running = {'loss': 0.0, 'loss_y1': 0.0, 'loss_y2': 0.0}
    family_running = {'loss': 0.0, 'loss_keep': 0.0, 'loss_tail_at3': 0.0, 'loss_tail_at5': 0.0, 'weighted_loss': 0.0, 'lambda': 0.0}
    candidate_windows = {key: deque(maxlen=20) for key in candidate_running}
    family_windows = {key: deque(maxlen=20) for key in family_running}
    candidate_batches_seen = 0
    family_batches_seen = 0
    valid_families = 0
    valid_tail_at3_families = 0
    valid_tail_at5_families = 0
    started = time.time()
    progress = tqdm(range(updates_per_epoch), desc=f'Train epoch {epoch_index + 1}/{config.epochs}', disable=not context.is_main, dynamic_ncols=True)
    for update_index in progress:
        candidate_group_size = min(accumulation_steps, candidate_batch_count - candidate_batches_seen)
        family_group_size = family_batches_by_update[update_index]
        if candidate_group_size <= 0:
            raise RuntimeError('Stage 1 candidate stream ended before its update')
        next_global_step = global_step + 1
        if rank_warmup_steps > 0:
            family_weight = config.family_rank_loss_weight * min(1.0, next_global_step / rank_warmup_steps)
        else:
            family_weight = config.family_rank_loss_weight
        for candidate_offset in range(candidate_group_size):
            batch = next(candidate_iterator)
            sync_now = family_group_size == 0 and candidate_offset == candidate_group_size - 1
            sync_context = nullcontext() if sync_now or not context.enabled or (not hasattr(model, 'no_sync')) else model.no_sync()
            batch = _move_batch(batch, context.device, include_y2=config.use_y2_head)
            with sync_context:
                with _autocast_context(config, context.device):
                    outputs = model(input_ids=batch['input_ids'], attention_mask=batch['attention_mask'], cls_index=batch['cls_index'])
                    candidate_losses = criterion(outputs['logits_y1'], outputs.get('logits_y2'), batch['y1'], batch['y2'] if config.use_y2_head else None)
                    scaled_candidate_loss = candidate_losses['loss'] / candidate_group_size
                _backward(scaled_candidate_loss, scaler)
            candidate_batches_seen += 1
            for (key, value) in candidate_losses.items():
                scalar = float(value.detach().float().item())
                candidate_running[key] += scalar
                candidate_windows[key].append(scalar)
        for family_offset in range(family_group_size):
            batch = next(family_iterator)
            family_ids = list(batch['family_id'])
            sync_now = family_offset == family_group_size - 1
            sync_context = nullcontext() if sync_now or not context.enabled or (not hasattr(model, 'no_sync')) else model.no_sync()
            batch = _move_batch(batch, context.device, include_y2=config.use_y2_head)
            with sync_context:
                with _autocast_context(config, context.device):
                    outputs = model(input_ids=batch['input_ids'], attention_mask=batch['attention_mask'], cls_index=batch['cls_index'])
                    family_losses = family_objective(outputs['logits_y1'], batch['y1'], family_ids)
                    scaled_family_loss = family_weight * family_losses['loss'] / max(1, family_group_size)
                    if config.use_y2_head:
                        scaled_family_loss = scaled_family_loss + 0.0 * outputs['logits_y2'].sum()
                _backward(scaled_family_loss, scaler)
            family_batches_seen += 1
            values = {'loss': float(family_losses['loss'].detach().float().item()), 'loss_keep': float(family_losses['loss_keep'].detach().float().item()), 'loss_tail_at3': float(family_losses['loss_tail_at3'].detach().float().item()), 'loss_tail_at5': float(family_losses['loss_tail_at5'].detach().float().item())}
            values['weighted_loss'] = family_weight * values['loss']
            values['lambda'] = family_weight
            for (key, value) in values.items():
                family_running[key] += value
                family_windows[key].append(value)
            valid_families += int(family_losses['valid_families'])
            valid_tail_at3_families += int(family_losses['valid_tail_at3_families'])
            valid_tail_at5_families += int(family_losses['valid_tail_at5_families'])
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
            progress.set_postfix(cand=f'{candidate_window:.4f}', family=f'{family_window:.4f}', lam=f'{family_weight:.3f}', step=global_step)
            if global_step % config.log_every_steps == 0:
                logger.info('epoch=%d global_step=%d candidate_loss_window=%.6f family_loss_window=%.6f family_keep_window=%.6f family_tail3_window=%.6f family_tail5_window=%.6f family_lambda=%.4f lr=%.3e', epoch_index + 1, global_step, candidate_window, family_window, sum(family_windows['loss_keep']) / max(1, len(family_windows['loss_keep'])), sum(family_windows['loss_tail_at3']) / max(1, len(family_windows['loss_tail_at3'])), sum(family_windows['loss_tail_at5']) / max(1, len(family_windows['loss_tail_at5'])), family_weight, optimizer.param_groups[0]['lr'])
    for (name, iterator) in (('candidate', candidate_iterator), ('family', family_iterator)):
        try:
            next(iterator)
        except StopIteration:
            continue
        raise RuntimeError(f'Stage 1 left {name} batches unconsumed')
    candidate_denominator = max(1, candidate_batches_seen)
    family_denominator = max(1, family_batches_seen)
    weighted_family_mean = family_running['weighted_loss'] / family_denominator
    return (global_step, {'train_loss': candidate_running['loss'] / candidate_denominator + weighted_family_mean, 'train_loss_candidate': candidate_running['loss'] / candidate_denominator, 'train_loss_y1': candidate_running['loss_y1'] / candidate_denominator, 'train_loss_y2': candidate_running['loss_y2'] / candidate_denominator, 'train_loss_family_rank': family_running['loss'] / family_denominator, 'train_loss_family_keep': family_running['loss_keep'] / family_denominator, 'train_loss_family_tail_at3': family_running['loss_tail_at3'] / family_denominator, 'train_loss_family_tail_at5': family_running['loss_tail_at5'] / family_denominator, 'train_loss_family_weighted': weighted_family_mean, 'train_family_lambda_mean': family_running['lambda'] / family_denominator, 'train_candidate_batches': float(candidate_batches_seen), 'train_family_batches': float(family_batches_seen), 'train_optimizer_updates': float(updates_per_epoch), 'train_rank_valid_family_batches': float(valid_families), 'train_rank_valid_tail_at3_batches': float(valid_tail_at3_families), 'train_rank_valid_tail_at5_batches': float(valid_tail_at5_families), 'train_seconds': time.time() - started})

@torch.no_grad()
def _evaluate(model: nn.Module, loader: DataLoader, config: Stage1Config, context: DistributedContext) -> Dict[str, float]:
    model_for_eval = unwrap_model(model)
    model_for_eval.eval()
    local: Dict[str, List[Any]] = {'dataset_index': [], 'family_id': [], 'candidate_id': [], 'labels_y1': [], 'scores_y1': []}
    if config.use_y2_head:
        local['labels_y2'] = []
        local['scores_y2'] = []
    progress = tqdm(loader, desc='Validation', disable=not context.is_main, dynamic_ncols=True, leave=False)
    for batch in progress:
        local['dataset_index'].extend(batch['dataset_index'].tolist())
        local['family_id'].extend(batch['family_id'])
        local['candidate_id'].extend(batch['candidate_id'])
        batch = _move_batch(batch, context.device, include_y2=config.use_y2_head)
        with _autocast_context(config, context.device):
            outputs = model_for_eval(input_ids=batch['input_ids'], attention_mask=batch['attention_mask'], cls_index=batch['cls_index'])
        local['labels_y1'].extend(batch['y1'].float().cpu().tolist())
        local['scores_y1'].extend(torch.sigmoid(outputs['logits_y1']).float().cpu().tolist())
        if config.use_y2_head:
            local['labels_y2'].extend(batch['y2'].float().cpu().tolist())
            local['scores_y2'].extend(torch.sigmoid(outputs['logits_y2']).float().cpu().tolist())
    gathered = gather_objects(local, context)
    rows = []
    for payload in gathered:
        for index in range(len(payload['dataset_index'])):
            rows.append({key: payload[key][index] for key in payload})
    rows.sort(key=lambda row: row['dataset_index'])
    indices = [row['dataset_index'] for row in rows]
    if len(indices) != len(set(indices)):
        raise RuntimeError('Validation sampler produced duplicate dataset indices')
    metrics = compute_validation_metrics(family_ids=[row['family_id'] for row in rows], candidate_ids=[row['candidate_id'] for row in rows], labels_y1=[row['labels_y1'] for row in rows], scores_y1=[row['scores_y1'] for row in rows], labels_y2=[row['labels_y2'] for row in rows] if config.use_y2_head else None, scores_y2=[row['scores_y2'] for row in rows] if config.use_y2_head else None)
    return metrics

def _is_improved(value: float, best: float, mode: str) -> bool:
    return value > best if mode == 'max' else value < best

def run_training(config: Stage1Config) -> None:
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    config.validate()
    context = initialize_distributed(config.ddp_backend)
    output_dir = Path(config.output_dir)
    try:
        output_error = None
        if context.is_main and (output_dir.exists() and any(output_dir.iterdir()) and (config.resume_from is None) and (not config.overwrite_output_dir)):
            output_error = f'Output directory is not empty: {output_dir}. Choose a new output_dir, set overwrite_output_dir=true, or use --resume-from.'
        if context.enabled:
            payload = [output_error]
            dist.broadcast_object_list(payload, src=0)
            output_error = payload[0]
        if output_error:
            raise FileExistsError(output_error)
        if context.is_main:
            output_dir.mkdir(parents=True, exist_ok=True)
        barrier(context)
        logger = _setup_logger(output_dir, context)
        seed_everything(config.seed, context.rank, config.deterministic)
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = config.allow_tf32
            torch.backends.cudnn.allow_tf32 = config.allow_tf32
        tokenizer = load_tokenizer(config, config.resume_from)
        prompt_encoder = StructuredPromptEncoder(tokenizer=tokenizer, max_length=config.max_length, cls_token=config.cls_token, include_fewshots=config.include_fewshots, case_head_fraction=config.case_head_fraction, readout_mode=config.readout_mode)
        raw_train = load_jsonl_files(config.train_files)
        raw_val = load_jsonl_files(config.val_files)
        train_noncarriers = val_noncarriers = 0
        if config.require_patient_has_variant:
            (raw_train, train_noncarriers) = filter_patient_carriers(raw_train)
            (raw_val, val_noncarriers) = filter_patient_carriers(raw_val)
        train_duplicates = val_duplicates = 0
        if config.deduplicate_records:
            (raw_train, train_duplicates) = deduplicate_records(raw_train, config.y2_positive_min_value)
            (raw_val, val_duplicates) = deduplicate_records(raw_val, config.y2_positive_min_value)
        if config.require_disjoint_families:
            validate_family_disjoint(raw_train, raw_val)
        train_stats = label_statistics(raw_train, config.y2_positive_min_value)
        val_stats = label_statistics(raw_val, config.y2_positive_min_value)
        sampled_train = oversample_y1_positives(raw_train, target_ratio=config.oversample_positive_ratio, max_repeats=config.oversample_max_repeats, seed=config.seed, y2_positive_min_value=config.y2_positive_min_value)
        if context.is_main:
            data_summary = {'raw_train': asdict(train_stats), 'raw_validation': asdict(val_stats), 'sampled_train_count': len(sampled_train), 'removed_train_patient_noncarriers': train_noncarriers, 'removed_validation_patient_noncarriers': val_noncarriers, 'removed_train_duplicates': train_duplicates, 'removed_validation_duplicates': val_duplicates, 'family_loss': {'enabled': config.family_rank_loss_weight > 0, 'type': config.family_rank_loss_type, 'weight': config.family_rank_loss_weight, 'warmup_ratio': config.family_rank_weight_warmup_ratio, 'max_candidates_per_family': config.family_max_candidates_per_family, 'fixed_complete_k': config.family_fixed_complete_k, 'negative_sampling': 'uniform_random_per_family_epoch'}, 'prompt_version': prompt_encoder.prompt_version}
            (output_dir / 'data_summary.json').write_text(json.dumps(data_summary, ensure_ascii=False, indent=2), encoding='utf-8')
            config.save_json(output_dir / 'stage1_config.json')
            logger.info('Data summary: %s', json.dumps(data_summary, ensure_ascii=False))
        train_dataset = CandidateDataset(sampled_train, prompt_encoder, config.y2_positive_min_value)
        val_dataset = CandidateDataset(raw_val, prompt_encoder, config.y2_positive_min_value)
        collator = CandidateCollator(tokenizer.pad_token_id)
        family_loader: Optional[DataLoader] = None
        family_sampler: Optional[DistributedRandomFamilyBatchSampler] = None
        if context.enabled:
            train_sampler = DistributedSampler(train_dataset, num_replicas=context.world_size, rank=context.rank, shuffle=True, seed=config.seed, drop_last=False)
            val_sampler = DistributedEvalSampler(val_dataset, rank=context.rank, world_size=context.world_size)
        else:
            train_sampler = None
            val_sampler = None
        loader_kwargs = {'num_workers': config.num_workers, 'pin_memory': config.pin_memory and context.device.type == 'cuda', 'persistent_workers': config.num_workers > 0, 'collate_fn': collator}
        train_loader = DataLoader(train_dataset, batch_size=config.train_batch_size, shuffle=train_sampler is None, sampler=train_sampler, **loader_kwargs)
        if config.family_rank_loss_weight > 0:
            family_dataset = CandidateDataset(raw_train, prompt_encoder, config.y2_positive_min_value)
            family_sampler = DistributedRandomFamilyBatchSampler(raw_train, y2_positive_min_value=config.y2_positive_min_value, max_candidates_per_family=config.family_max_candidates_per_family, fixed_complete_k=config.family_fixed_complete_k, rank=context.rank, world_size=context.world_size, seed=config.seed, drop_remainder=config.family_sampler_drop_remainder)
            family_loader = DataLoader(family_dataset, batch_sampler=family_sampler, **loader_kwargs)
        val_loader = DataLoader(val_dataset, batch_size=config.eval_batch_size, shuffle=False, sampler=val_sampler, **loader_kwargs)
        model = build_stage1_model(config, tokenizer, context.device, config.resume_from)
        model.to(context.device)
        if context.is_main:
            parameter_summary = trainable_parameter_summary(model)
            logger.info('Trainable parameters: %s', json.dumps(parameter_summary))
        optimizer = _build_optimizer(model, config)
        if context.is_main:
            optimizer_summary = [{'group_name': group.get('group_name', 'unnamed'), 'learning_rate': group['lr'], 'weight_decay': group['weight_decay'], 'parameters': sum((parameter.numel() for parameter in group['params']))} for group in optimizer.param_groups]
            logger.info('Optimizer groups: %s', json.dumps(optimizer_summary))
        accumulation_steps = config.resolved_gradient_accumulation(context.world_size)
        update_steps_per_epoch = math.ceil(len(train_loader) / accumulation_steps)
        total_training_steps = config.epochs * update_steps_per_epoch
        warmup_steps = int(config.warmup_ratio * total_training_steps)
        scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_training_steps)
        use_scaler = context.device.type == 'cuda' and config.precision == 'fp16'
        scaler = torch.amp.GradScaler('cuda', enabled=True) if use_scaler else None
        (criterion, loss_stats) = build_multitask_loss(config, raw_train, context.device)
        family_objective: Optional[SmoothTopKDualAnchorFamilyLoss] = None
        if config.family_rank_loss_weight > 0:
            family_objective = SmoothTopKDualAnchorFamilyLoss(keep_margin=config.family_keep_margin, tail_at3_margin=config.family_tail_at3_margin, tail_at5_margin=config.family_tail_at5_margin, rank_temperature=config.family_rank_temperature, positive_anchor_temperature=config.family_positive_anchor_temperature, keep_weight=config.family_keep_weight, tail_at3_weight=config.family_tail_at3_weight, tail_at5_weight=config.family_tail_at5_weight).to(context.device)
        start_epoch = 0
        global_step = 0
        best_metric = -math.inf if config.selection_mode == 'max' else math.inf
        best_epoch = 0
        if config.resume_from:
            state = load_training_state(config.resume_from, optimizer, scheduler, scaler, context.device, context.rank)
            start_epoch = int(state['epoch'])
            global_step = int(state['global_step'])
            best_metric = float(state['best_metric'])
            best_epoch = int(state['best_epoch'])
        if context.enabled:
            model = DDP(model, device_ids=[context.local_rank], output_device=context.local_rank, find_unused_parameters=False, broadcast_buffers=False)
        if context.is_main:
            actual_global_batch = config.train_batch_size * context.world_size * accumulation_steps
            logger.info('Runtime: device=%s world_size=%d accumulation=%d global_batch=%d updates_per_epoch=%d loss_stats=%s', context.device, context.world_size, accumulation_steps, actual_global_batch, update_steps_per_epoch, asdict(loss_stats))
            if family_loader is not None and family_sampler is not None:
                logger.info('Stage1 family stream: batches_per_rank=%d positive_families_global=%d max_candidates_per_family=%d objective=%s weight=%.4f warmup_ratio=%.3f', len(family_loader), len(family_sampler.positive_family_ids), config.family_max_candidates_per_family, config.family_rank_loss_type, config.family_rank_loss_weight, config.family_rank_weight_warmup_ratio)
        epochs_without_improvement = 0
        metrics_path = output_dir / 'metrics.jsonl'
        for epoch_index in range(start_epoch, config.epochs):
            if config.family_rank_loss_weight > 0:
                if family_loader is None or family_sampler is None or family_objective is None:
                    raise RuntimeError('Stage 1 family-loss stream was not constructed')
                (global_step, train_metrics) = _train_one_epoch_with_family_loss(model=model, candidate_loader=train_loader, candidate_sampler=train_sampler, family_loader=family_loader, family_sampler=family_sampler, criterion=criterion, family_objective=family_objective, optimizer=optimizer, scheduler=scheduler, scaler=scaler, config=config, context=context, epoch_index=epoch_index, accumulation_steps=accumulation_steps, global_step=global_step, total_training_steps=total_training_steps, logger=logger)
            else:
                (global_step, train_metrics) = _train_one_epoch(model=model, loader=train_loader, sampler=train_sampler, criterion=criterion, optimizer=optimizer, scheduler=scheduler, scaler=scaler, config=config, context=context, epoch_index=epoch_index, accumulation_steps=accumulation_steps, global_step=global_step, logger=logger)
            validation_metrics = _evaluate(model, val_loader, config, context)
            metrics = {**train_metrics, **validation_metrics}
            if config.selection_metric not in metrics:
                raise KeyError(f'selection_metric={config.selection_metric!r} is unavailable; choose one of {sorted(metrics)}')
            selected = float(metrics[config.selection_metric])
            if not math.isfinite(selected):
                raise ValueError(f'Selection metric {config.selection_metric} is not finite: {selected}')
            improved = _is_improved(selected, best_metric, config.selection_mode)
            if improved:
                best_metric = selected
                best_epoch = epoch_index + 1
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
            rng_states = gather_objects(capture_rng_state(), context)
            unwrapped = unwrap_model(model)
            if context.is_main:
                row = {'epoch': epoch_index + 1, 'global_step': global_step, 'selected_metric': config.selection_metric, 'selected_value': selected, 'is_best': improved, **_json_safe(metrics)}
                with metrics_path.open('a', encoding='utf-8') as handle:
                    handle.write(json.dumps(row, ensure_ascii=False) + '\n')
                logger.info('Validation epoch %d: %s', epoch_index + 1, json.dumps(row))
                if config.save_every_epoch:
                    epoch_dir = output_dir / f'epoch_{epoch_index + 1:02d}'
                else:
                    epoch_dir = output_dir / 'last'
                save_training_checkpoint(unwrapped, tokenizer, epoch_dir, config, _json_safe(metrics), prompt_encoder.prompt_version, optimizer, scheduler, scaler, epoch_index + 1, global_step, best_metric, best_epoch, rng_states)
                write_latest_pointer(output_dir, epoch_dir, epoch_index + 1)
                if improved:
                    best_dir = output_dir / 'best'
                    save_training_checkpoint(unwrapped, tokenizer, best_dir, config, _json_safe(metrics), prompt_encoder.prompt_version, optimizer, scheduler, scaler, epoch_index + 1, global_step, best_metric, best_epoch, rng_states)
                    logger.info('New best checkpoint: epoch=%d %s=%.6f', best_epoch, config.selection_metric, best_metric)
            barrier(context)
            if config.early_stopping_patience > 0 and epochs_without_improvement >= config.early_stopping_patience:
                if context.is_main:
                    logger.info('Early stopping after epoch %d', epoch_index + 1)
                break
        if context.is_main:
            logger.info('Training complete. best_epoch=%d best_%s=%.6f checkpoint=%s', best_epoch, config.selection_metric, best_metric, output_dir / 'best')
    finally:
        cleanup_distributed(context)
