from __future__ import annotations
import os
import random
from dataclasses import dataclass
from typing import Any, Iterator, List, Optional, Sized
import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import Sampler

@dataclass(frozen=True)
class DistributedContext:
    enabled: bool
    rank: int
    local_rank: int
    world_size: int
    device: torch.device

    @property
    def is_main(self) -> bool:
        return self.rank == 0

def initialize_distributed(backend: str='nccl') -> DistributedContext:
    enabled = 'LOCAL_RANK' in os.environ and int(os.environ.get('WORLD_SIZE', '1')) > 1
    if enabled:
        local_rank = int(os.environ['LOCAL_RANK'])
        if not torch.cuda.is_available():
            raise RuntimeError('torchrun multi-process training requires CUDA for this Qwen setup')
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend=backend, init_method='env://')
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        device = torch.device('cuda', local_rank)
    else:
        local_rank = 0
        rank = 0
        world_size = 1
        device = torch.device('cuda', 0) if torch.cuda.is_available() else torch.device('cpu')
    return DistributedContext(enabled, rank, local_rank, world_size, device)

def seed_everything(seed: int, rank: int=0, deterministic: bool=False) -> None:
    process_seed = seed + rank
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(process_seed)
    np.random.seed(process_seed)
    torch.manual_seed(process_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(process_seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False

def barrier(context: DistributedContext) -> None:
    if context.enabled and dist.is_initialized():
        dist.barrier()

def cleanup_distributed(context: DistributedContext) -> None:
    if context.enabled and dist.is_initialized():
        dist.destroy_process_group()

def gather_objects(value: Any, context: DistributedContext) -> List[Any]:
    if not context.enabled:
        return [value]
    gathered: List[Any] = [None for _ in range(context.world_size)]
    dist.all_gather_object(gathered, value)
    return gathered

class DistributedEvalSampler(Sampler[int]):

    def __init__(self, dataset: Sized, rank: int, world_size: int):
        self.dataset = dataset
        self.rank = rank
        self.world_size = world_size

    def __iter__(self) -> Iterator[int]:
        return iter(range(self.rank, len(self.dataset), self.world_size))

    def __len__(self) -> int:
        n = len(self.dataset)
        if self.rank >= n:
            return 0
        return (n - 1 - self.rank) // self.world_size + 1

def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    return model.module if hasattr(model, 'module') else model
