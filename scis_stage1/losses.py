from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Sequence
import torch
import torch.nn as nn
import torch.nn.functional as F
from .config import Stage1Config
from .data import map_binary_labels

class BinaryFocalWithLogitsLoss(nn.Module):

    def __init__(self, gamma: float, pos_weight: float, label_smoothing: float):
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        self.register_buffer('pos_weight', torch.tensor(float(pos_weight), dtype=torch.float32))

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets = targets.float()
        if self.label_smoothing > 0:
            targets = targets * (1.0 - self.label_smoothing) + 0.5 * self.label_smoothing
        bce = F.binary_cross_entropy_with_logits(logits.float(), targets, reduction='none', pos_weight=self.pos_weight)
        probability = torch.sigmoid(logits.float())
        pt = probability * targets + (1.0 - probability) * (1.0 - targets)
        return (1.0 - pt).pow(self.gamma) * bce

class BinaryBCEWithLogitsLoss(nn.Module):

    def __init__(self, pos_weight: float, label_smoothing: float):
        super().__init__()
        self.label_smoothing = label_smoothing
        self.register_buffer('pos_weight', torch.tensor(float(pos_weight), dtype=torch.float32))

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets = targets.float()
        if self.label_smoothing > 0:
            targets = targets * (1.0 - self.label_smoothing) + 0.5 * self.label_smoothing
        return F.binary_cross_entropy_with_logits(logits.float(), targets, reduction='none', pos_weight=self.pos_weight)

def _capped_pos_weight(positive: int, negative: int, cap: float) -> float:
    if positive <= 0:
        raise ValueError('Cannot build a positive-class loss without positive samples')
    if negative <= 0:
        return 1.0
    return min(float(cap), negative / positive)

@dataclass(frozen=True)
class LossStatistics:
    y1_positive: int
    y1_negative: int
    y2_positive: Optional[int]
    y2_negative: Optional[int]
    pos_weight_y1: float
    pos_weight_y2: Optional[float]
    y2_scope: Optional[str]
    loss_type_y1: str
    loss_type_y2: Optional[str]
    focal_gamma_y1: float
    focal_gamma_y2: Optional[float]
    loss_weight_y1: float
    loss_weight_y2: float
    use_y2_head: bool

class MultiTaskCandidateLoss(nn.Module):

    def __init__(self, loss_y1: nn.Module, loss_y2: Optional[nn.Module], weight_y1: float, weight_y2: float, y2_scope: Optional[str], use_y2_head: bool=True):
        super().__init__()
        self.loss_y1 = loss_y1
        self.loss_y2 = loss_y2
        self.weight_y1 = weight_y1
        self.weight_y2 = weight_y2
        self.y2_scope = y2_scope
        self.use_y2_head = use_y2_head

    def forward(self, logits_y1: torch.Tensor, logits_y2: Optional[torch.Tensor], targets_y1: torch.Tensor, targets_y2: Optional[torch.Tensor]) -> Dict[str, torch.Tensor]:
        per_item_y1 = self.loss_y1(logits_y1, targets_y1)
        loss_y1 = per_item_y1.mean()
        if not self.use_y2_head:
            if logits_y2 is not None:
                raise ValueError('Single-head objective received unexpected y2 logits')
            loss_y2 = loss_y1.detach() * 0.0
        elif self.weight_y2 == 0.0:
            if logits_y2 is None:
                raise ValueError('Dual-head objective requires y2 logits')
            loss_y2 = logits_y2.sum() * 0.0
        else:
            if logits_y2 is None or targets_y2 is None or self.loss_y2 is None:
                raise ValueError('Dual-head objective requires y2 logits, targets, and loss')
            per_item_y2 = self.loss_y2(logits_y2, targets_y2)
            if self.y2_scope == 'y1_positive':
                mask = targets_y1 > 0.5
                loss_y2 = per_item_y2[mask].mean() if mask.any() else logits_y2.sum() * 0.0
            else:
                loss_y2 = per_item_y2.mean()
        total = self.weight_y1 * loss_y1 + self.weight_y2 * loss_y2
        return {'loss': total, 'loss_y1': loss_y1, 'loss_y2': loss_y2}

def build_multitask_loss(config: Stage1Config, raw_train_records: Sequence[Mapping], device: torch.device) -> tuple[MultiTaskCandidateLoss, LossStatistics]:
    labels = [map_binary_labels(record, config.y2_positive_min_value) for record in raw_train_records]
    y1_positive = sum((int(y1) for (y1, _) in labels))
    y1_negative = len(labels) - y1_positive
    pos_weight_y1 = _capped_pos_weight(y1_positive, y1_negative, config.pos_weight_cap_y1)
    loss_type_y1 = BinaryFocalWithLogitsLoss if config.use_focal_y1 else BinaryBCEWithLogitsLoss
    kwargs_y1 = {'pos_weight': pos_weight_y1, 'label_smoothing': config.label_smoothing}
    if config.use_focal_y1:
        kwargs_y1['gamma'] = config.focal_gamma_y1
    loss_y2: Optional[nn.Module] = None
    y2_positive: Optional[int] = None
    y2_negative: Optional[int] = None
    pos_weight_y2: Optional[float] = None
    loss_type_y2: Optional[str] = None
    focal_gamma_y2: Optional[float] = None
    if config.use_y2_head:
        if config.y2_loss_scope == 'y1_positive':
            y2_labels = [y2 for (y1, y2) in labels if y1 == 1.0]
        else:
            y2_labels = [y2 for (_, y2) in labels]
        y2_positive = sum((int(value) for value in y2_labels))
        y2_negative = len(y2_labels) - y2_positive
        if config.loss_weight_y2 > 0.0:
            pos_weight_y2 = _capped_pos_weight(y2_positive, y2_negative, config.pos_weight_cap_y2)
            loss_type_y2_cls = BinaryFocalWithLogitsLoss if config.use_focal_y2 else BinaryBCEWithLogitsLoss
            kwargs_y2 = {'pos_weight': pos_weight_y2, 'label_smoothing': config.label_smoothing}
            if config.use_focal_y2:
                kwargs_y2['gamma'] = config.focal_gamma_y2
            loss_y2 = loss_type_y2_cls(**kwargs_y2)
            loss_type_y2 = 'focal' if config.use_focal_y2 else 'bce'
            focal_gamma_y2 = config.focal_gamma_y2 if config.use_focal_y2 else 0.0
    criterion = MultiTaskCandidateLoss(loss_y1=loss_type_y1(**kwargs_y1), loss_y2=loss_y2, weight_y1=config.loss_weight_y1, weight_y2=config.loss_weight_y2, y2_scope=config.y2_loss_scope if config.use_y2_head else None, use_y2_head=config.use_y2_head).to(device)
    stats = LossStatistics(y1_positive=y1_positive, y1_negative=y1_negative, y2_positive=y2_positive, y2_negative=y2_negative, pos_weight_y1=pos_weight_y1, pos_weight_y2=pos_weight_y2, y2_scope=config.y2_loss_scope if config.use_y2_head else None, loss_type_y1='focal' if config.use_focal_y1 else 'bce', loss_type_y2=loss_type_y2, focal_gamma_y1=config.focal_gamma_y1 if config.use_focal_y1 else 0.0, focal_gamma_y2=focal_gamma_y2, loss_weight_y1=config.loss_weight_y1, loss_weight_y2=config.loss_weight_y2, use_y2_head=config.use_y2_head)
    return (criterion, stats)
