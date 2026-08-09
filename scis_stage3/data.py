from __future__ import annotations
import math
import random
from collections import defaultdict
from typing import Any, Dict, Iterator, List, Mapping, Sequence
from torch.utils.data import Sampler
from scis_stage1.data import deduplicate_records, filter_patient_carriers, load_jsonl_files, map_binary_labels, safe
from .config import Stage3Config

def load_selected_training_records(config: Stage3Config, y2_positive_min_value: float) -> tuple[List[Dict[str, Any]], Dict[str, int]]:
    records = load_jsonl_files([config.selection_file])
    raw_count = len(records)
    removed_noncarriers = 0
    removed_duplicates = 0
    if config.require_patient_has_variant:
        (records, removed_noncarriers) = filter_patient_carriers(records)
    if config.deduplicate_train_records:
        (records, removed_duplicates) = deduplicate_records(records, y2_positive_min_value)
    counts = {'raw_selected_records': raw_count, 'kept_selected_records': len(records), 'removed_patient_noncarriers': removed_noncarriers, 'removed_duplicate_candidates': removed_duplicates, 'families': len({safe(record.get('family_id')) for record in records}), 'positive_families': len({safe(record.get('family_id')) for record in records if map_binary_labels(record, y2_positive_min_value)[0] == 1.0}), 'negative_only_families': 0}
    counts['negative_only_families'] = counts['families'] - counts['positive_families']
    return (records, counts)

def load_full_training_records(paths: Sequence[str], config: Stage3Config, y2_positive_min_value: float) -> tuple[List[Dict[str, Any]], Dict[str, int]]:
    records = load_jsonl_files(paths)
    raw_count = len(records)
    removed_noncarriers = 0
    removed_duplicates = 0
    if config.require_patient_has_variant:
        (records, removed_noncarriers) = filter_patient_carriers(records)
    if config.deduplicate_train_records:
        (records, removed_duplicates) = deduplicate_records(records, y2_positive_min_value)
    families = {safe(record.get('family_id')) for record in records}
    positive_families = {safe(record.get('family_id')) for record in records if map_binary_labels(record, y2_positive_min_value)[0] == 1.0}
    return (records, {'raw_training_records': raw_count, 'kept_training_records': len(records), 'removed_patient_noncarriers': removed_noncarriers, 'removed_duplicate_candidates': removed_duplicates, 'families': len(families), 'positive_families': len(positive_families), 'negative_only_families': len(families - positive_families)})

def load_validation_records(paths: Sequence[str], config: Stage3Config, y2_positive_min_value: float) -> tuple[List[Dict[str, Any]], Dict[str, int]]:
    records = load_jsonl_files(paths)
    raw_count = len(records)
    removed_noncarriers = 0
    removed_duplicates = 0
    if config.require_patient_has_variant:
        (records, removed_noncarriers) = filter_patient_carriers(records)
    if config.deduplicate_validation_records:
        (records, removed_duplicates) = deduplicate_records(records, y2_positive_min_value)
    return (records, {'raw_validation_records': raw_count, 'kept_validation_records': len(records), 'removed_patient_noncarriers': removed_noncarriers, 'removed_duplicate_candidates': removed_duplicates, 'families': len({safe(record.get('family_id')) for record in records})})

def _negative_priority(record: Mapping[str, Any]) -> int:
    reasons = set((record.get('_stage3_selection', {}) or {}).get('reasons', []))
    if any((reason.startswith('outranks_') for reason in reasons)):
        return 0
    if 'within_positive_margin' in reasons:
        return 1
    if 'top_k_negative' in reasons:
        return 2
    if 'random_easy_negative' in reasons:
        return 4
    return 3

def _score_y1(record: Mapping[str, Any]) -> float:
    try:
        return float((record.get('_stage2', {}) or {}).get('score_y1', 0.0))
    except (TypeError, ValueError):
        return 0.0

class DistributedNegativePaddingSampler(Sampler[int]):

    def __init__(self, records: Sequence[Mapping[str, Any]], y2_positive_min_value: float, rank: int, world_size: int, seed: int):
        if world_size < 1:
            raise ValueError('world_size must be >= 1')
        if rank < 0 or rank >= world_size:
            raise ValueError('rank must be in [0, world_size)')
        self.records = records
        self.rank = rank
        self.world_size = world_size
        self.seed = seed
        self.epoch = 0
        self.num_samples = math.ceil(len(records) / world_size)
        self.total_size = self.num_samples * world_size
        self.padding_size = self.total_size - len(records)
        self.negative_indices = [index for (index, record) in enumerate(records) if map_binary_labels(record, y2_positive_min_value)[0] == 0.0]
        if self.padding_size > 0 and (not self.negative_indices):
            raise ValueError('Distributed candidate padding requires at least one y1 negative')

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.num_samples

    def __iter__(self) -> Iterator[int]:
        padding_order = list(self.negative_indices)
        random.Random(f'{self.seed}|{self.epoch}|candidate_padding').shuffle(padding_order)
        padding = [padding_order[offset % len(padding_order)] for offset in range(self.padding_size)]
        indices = list(range(len(self.records))) + padding
        random.Random(self.seed + self.epoch).shuffle(indices)
        rank_indices = indices[self.rank:self.total_size:self.world_size]
        if len(rank_indices) != self.num_samples:
            raise RuntimeError('Candidate sampler produced unequal DDP lengths')
        return iter(rank_indices)

class DistributedFamilyBatchSampler(Sampler[List[int]]):

    def __init__(self, records: Sequence[Mapping[str, Any]], y2_positive_min_value: float, max_candidates_per_family: int, negative_only_max_candidates: int, negative_only_family_ratio: float, rank: int, world_size: int, seed: int, drop_remainder: bool):
        self.records = records
        self.y2_positive_min_value = y2_positive_min_value
        self.max_candidates_per_family = max_candidates_per_family
        self.negative_only_max_candidates = negative_only_max_candidates
        self.negative_only_family_ratio = negative_only_family_ratio
        self.rank = rank
        self.world_size = world_size
        self.seed = seed
        self.drop_remainder = drop_remainder
        self.epoch = 0
        family_to_indices: Dict[str, List[int]] = defaultdict(list)
        for (index, record) in enumerate(records):
            family_to_indices[safe(record.get('family_id'))].append(index)
        self.family_to_indices = dict(family_to_indices)
        self.positive_family_ids: List[str] = []
        self.negative_only_family_ids: List[str] = []
        for (family_id, indices) in sorted(self.family_to_indices.items()):
            positives = [index for index in indices if map_binary_labels(records[index], y2_positive_min_value)[0] == 1.0]
            if positives:
                if len(positives) > max_candidates_per_family:
                    raise ValueError(f'Family {family_id} has {len(positives)} positives, exceeding max_candidates_per_family={max_candidates_per_family}. Positives will not be silently dropped; increase the family limit.')
                self.positive_family_ids.append(family_id)
            else:
                self.negative_only_family_ids.append(family_id)
        if not self.positive_family_ids:
            raise ValueError('Stage3-B requires at least one family with a y1 positive')
        if world_size > 1 and (not drop_remainder):
            raise ValueError('Distributed family training requires drop_remainder=true to keep every rank on the same number of DDP synchronization steps without duplicating families.')
        requested_negative_only = min(len(self.negative_only_family_ids), round(len(self.positive_family_ids) * negative_only_family_ratio))
        divisible_choices = [count for count in range(len(self.negative_only_family_ids) + 1) if (len(self.positive_family_ids) + count) % world_size == 0]
        self.negative_only_per_epoch = min(divisible_choices, key=lambda count: (abs(count - requested_negative_only), -count)) if divisible_choices else requested_negative_only
        total = len(self.positive_family_ids) + self.negative_only_per_epoch
        self.total_families_per_epoch = total // world_size * world_size if drop_remainder else total
        if self.total_families_per_epoch < world_size:
            raise ValueError('Too few family batches for the distributed world size')

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.total_families_per_epoch // self.world_size

    def _choose_negatives(self, family_id: str, indices: Sequence[int], budget: int) -> List[int]:
        if budget <= 0:
            return []
        tiers: Dict[int, List[int]] = defaultdict(list)
        for index in indices:
            tiers[_negative_priority(self.records[index])].append(index)
        chosen: List[int] = []
        for priority in sorted(tiers):
            tier = tiers[priority]
            tier.sort(key=lambda index: (-_score_y1(self.records[index]), index))
            rng = random.Random(f'{self.seed}|{self.epoch}|{family_id}|{priority}')
            rng.shuffle(tier)
            remaining = budget - len(chosen)
            chosen.extend(tier[:remaining])
            if len(chosen) >= budget:
                break
        return chosen

    def _family_batch(self, family_id: str) -> List[int]:
        indices = self.family_to_indices[family_id]
        positives = [index for index in indices if map_binary_labels(self.records[index], self.y2_positive_min_value)[0] == 1.0]
        positive_set = set(positives)
        negatives = [index for index in indices if index not in positive_set]
        positives.sort()
        if positives:
            negative_budget = self.max_candidates_per_family - len(positives)
            selected_negatives = self._choose_negatives(family_id, negatives, negative_budget)
            batch = positives + selected_negatives
        else:
            batch = self._choose_negatives(family_id, negatives, self.negative_only_max_candidates)
        if not batch:
            raise RuntimeError(f'Family {family_id} produced an empty batch')
        return batch

    def __iter__(self) -> Iterator[List[int]]:
        rng = random.Random(self.seed + self.epoch)
        positive_families = list(self.positive_family_ids)
        negative_only_families = list(self.negative_only_family_ids)
        rng.shuffle(positive_families)
        base_negative_rng = random.Random(self.seed)
        base_negative_rng.shuffle(negative_only_families)
        if negative_only_families and self.negative_only_per_epoch:
            start = self.epoch * self.negative_only_per_epoch % len(negative_only_families)
            chosen_negative_only = [negative_only_families[(start + offset) % len(negative_only_families)] for offset in range(self.negative_only_per_epoch)]
        else:
            chosen_negative_only = []
        family_ids = positive_families + chosen_negative_only
        rng.shuffle(family_ids)
        family_ids = family_ids[:self.total_families_per_epoch]
        rank_family_ids = family_ids[self.rank::self.world_size]
        if len(rank_family_ids) != len(self):
            raise RuntimeError('Family sampler produced unequal distributed lengths')
        for family_id in rank_family_ids:
            yield self._family_batch(family_id)

class DistributedTopKFamilyBatchSampler(Sampler[List[int]]):

    def __init__(self, records: Sequence[Mapping[str, Any]], y2_positive_min_value: float, max_candidates_per_family: int, fixed_complete_k: int, rotation_max_negative_rank: int, rank: int, world_size: int, seed: int, drop_remainder: bool):
        self.records = records
        self.y2_positive_min_value = y2_positive_min_value
        self.max_candidates_per_family = max_candidates_per_family
        self.fixed_complete_k = fixed_complete_k
        self.rotation_max_negative_rank = rotation_max_negative_rank
        self.rank = rank
        self.world_size = world_size
        self.seed = seed
        self.drop_remainder = drop_remainder
        self.epoch = 0
        family_to_indices: Dict[str, List[int]] = defaultdict(list)
        for (index, record) in enumerate(records):
            family_to_indices[safe(record.get('family_id'))].append(index)
        self.family_to_indices = dict(family_to_indices)
        self.positive_family_ids: List[str] = []
        self.negative_only_family_ids: List[str] = []
        self.family_positive_counts: Dict[str, int] = {}
        for (family_id, indices) in sorted(self.family_to_indices.items()):
            positives = [index for index in indices if map_binary_labels(records[index], y2_positive_min_value)[0] == 1.0]
            if not positives:
                self.negative_only_family_ids.append(family_id)
                continue
            if len(positives) > max_candidates_per_family:
                raise ValueError(f'Family {family_id} has {len(positives)} positives, exceeding max_candidates_per_family={max_candidates_per_family}.')
            negative_count = len(indices) - len(positives)
            budget = max_candidates_per_family - len(positives)
            fixed_count = max(0, fixed_complete_k - len(positives) + 1)
            fixed_count = min(fixed_count, budget)
            if negative_count < fixed_count:
                raise ValueError(f'Family {family_id} has only {negative_count} negatives; {fixed_count} are required for Complete@{fixed_complete_k}.')
            available_rotation_pool = max(0, min(negative_count, rotation_max_negative_rank) - fixed_count)
            rotating_slots = budget - fixed_count
            if rotating_slots > available_rotation_pool:
                raise ValueError(f'Family {family_id} cannot fill {rotating_slots} rotating negative slots from ranks {fixed_count + 1}..{rotation_max_negative_rank}.')
            self.positive_family_ids.append(family_id)
            self.family_positive_counts[family_id] = len(positives)
        if not self.positive_family_ids:
            raise ValueError('Dual-stream Stage3 requires at least one y1-positive family')
        if world_size > 1 and (not drop_remainder):
            raise ValueError('Dual-stream Stage3 family training requires family_sampler_drop_remainder=true.')
        if len(self.positive_family_ids) % world_size != 0:
            raise ValueError(f'Dual-stream Stage3 does not duplicate or silently drop positive families. The {len(self.positive_family_ids)} positive families are not divisible by world_size={world_size}. Change the GPU count or use an explicitly designed padding policy.')

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.positive_family_ids) // self.world_size

    def _sorted_family_parts(self, family_id: str) -> tuple[List[int], List[int]]:
        indices = self.family_to_indices[family_id]
        positives = [index for index in indices if map_binary_labels(self.records[index], self.y2_positive_min_value)[0] == 1.0]
        positive_set = set(positives)
        negatives = [index for index in indices if index not in positive_set]
        positives.sort()
        negatives.sort(key=lambda index: (-_score_y1(self.records[index]), index))
        return (positives, negatives)

    def _family_batch(self, family_id: str) -> List[int]:
        (positives, negatives) = self._sorted_family_parts(family_id)
        budget = self.max_candidates_per_family - len(positives)
        fixed_count = max(0, self.fixed_complete_k - len(positives) + 1)
        fixed_count = min(fixed_count, budget)
        fixed_negatives = negatives[:fixed_count]
        rotating_slots = budget - len(fixed_negatives)
        rotation_pool = negatives[fixed_count:self.rotation_max_negative_rank]
        if rotating_slots:
            start = self.epoch * rotating_slots % len(rotation_pool)
            rotating_negatives = [rotation_pool[(start + offset) % len(rotation_pool)] for offset in range(rotating_slots)]
        else:
            rotating_negatives = []
        batch = positives + fixed_negatives + rotating_negatives
        if len(batch) > self.max_candidates_per_family:
            raise RuntimeError('Dual-stream Stage3 family sampler exceeded its memory bound')
        return batch

    def __iter__(self) -> Iterator[List[int]]:
        family_ids = list(self.positive_family_ids)
        random.Random(self.seed + self.epoch).shuffle(family_ids)
        rank_family_ids = family_ids[self.rank::self.world_size]
        if len(rank_family_ids) != len(self):
            raise RuntimeError('Dual-stream Stage3 family sampler produced unequal DDP lengths')
        for family_id in rank_family_ids:
            yield self._family_batch(family_id)

class DistributedRandomFamilyBatchSampler(Sampler[List[int]]):

    def __init__(self, records: Sequence[Mapping[str, Any]], y2_positive_min_value: float, max_candidates_per_family: int, fixed_complete_k: int, rank: int, world_size: int, seed: int, drop_remainder: bool):
        self.records = records
        self.y2_positive_min_value = y2_positive_min_value
        self.max_candidates_per_family = max_candidates_per_family
        self.fixed_complete_k = fixed_complete_k
        self.rank = rank
        self.world_size = world_size
        self.seed = seed
        self.drop_remainder = drop_remainder
        self.epoch = 0
        family_to_indices: Dict[str, List[int]] = defaultdict(list)
        for (index, record) in enumerate(records):
            family_to_indices[safe(record.get('family_id'))].append(index)
        self.family_to_indices = dict(family_to_indices)
        self.positive_family_ids: List[str] = []
        self.negative_only_family_ids: List[str] = []
        for (family_id, indices) in sorted(self.family_to_indices.items()):
            positives = [index for index in indices if map_binary_labels(records[index], y2_positive_min_value)[0] == 1.0]
            if not positives:
                self.negative_only_family_ids.append(family_id)
                continue
            if len(positives) > max_candidates_per_family:
                raise ValueError(f'Family {family_id} has {len(positives)} positives, exceeding max_candidates_per_family={max_candidates_per_family}.')
            negative_count = len(indices) - len(positives)
            negative_budget = max_candidates_per_family - len(positives)
            boundary_count = max(0, fixed_complete_k - len(positives) + 1)
            if negative_budget < boundary_count:
                raise ValueError(f'Family {family_id} cannot expose the Complete@{fixed_complete_k} boundary with max_candidates_per_family={max_candidates_per_family}.')
            if negative_count < negative_budget:
                raise ValueError(f'Family {family_id} has only {negative_count} negatives; {negative_budget} are required for the bounded random family batch.')
            self.positive_family_ids.append(family_id)
        if not self.positive_family_ids:
            raise ValueError('Random family sampling requires at least one y1-positive family')
        if world_size > 1 and (not drop_remainder):
            raise ValueError('Distributed random family sampling requires family_sampler_drop_remainder=true.')
        if len(self.positive_family_ids) % world_size != 0:
            raise ValueError(f'Random family sampling does not duplicate or silently drop positive families. The {len(self.positive_family_ids)} positive families are not divisible by world_size={world_size}.')

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.positive_family_ids) // self.world_size

    def _family_batch(self, family_id: str) -> List[int]:
        indices = self.family_to_indices[family_id]
        positives = [index for index in indices if map_binary_labels(self.records[index], self.y2_positive_min_value)[0] == 1.0]
        positive_set = set(positives)
        negatives = [index for index in indices if index not in positive_set]
        positives.sort()
        random.Random(f'{self.seed}|{self.epoch}|{family_id}|random_family_negatives').shuffle(negatives)
        budget = self.max_candidates_per_family - len(positives)
        batch = positives + negatives[:budget]
        if len(batch) != self.max_candidates_per_family:
            raise RuntimeError(f'Family {family_id} did not fill its random family batch')
        return batch

    def __iter__(self) -> Iterator[List[int]]:
        family_ids = list(self.positive_family_ids)
        random.Random(self.seed + self.epoch).shuffle(family_ids)
        rank_family_ids = family_ids[self.rank::self.world_size]
        if len(rank_family_ids) != len(self):
            raise RuntimeError('Random family sampler produced unequal distributed lengths')
        for family_id in rank_family_ids:
            yield self._family_batch(family_id)
__all__ = ['DistributedNegativePaddingSampler', 'DistributedFamilyBatchSampler', 'DistributedTopKFamilyBatchSampler', 'DistributedRandomFamilyBatchSampler', 'load_selected_training_records', 'load_full_training_records', 'load_validation_records']
