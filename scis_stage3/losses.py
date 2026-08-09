from __future__ import annotations
from typing import Any, Dict, List, Optional, Sequence
import torch
import torch.nn as nn
import torch.nn.functional as F

class SoftBestFamilyRankingLoss(nn.Module):

    def __init__(self, margin: float, rank_temperature: float, positive_anchor_temperature: float):
        super().__init__()
        self.margin = margin
        self.rank_temperature = rank_temperature
        self.positive_anchor_temperature = positive_anchor_temperature

    def forward(self, logits_y1: torch.Tensor, targets_y1: torch.Tensor, family_ids: Sequence[str]) -> tuple[torch.Tensor, int]:
        if logits_y1.ndim != 1 or targets_y1.ndim != 1:
            raise ValueError('Family ranking loss expects one-dimensional logits and targets')
        if len(family_ids) != logits_y1.numel():
            raise ValueError('family_ids and logits_y1 length mismatch')
        grouped: Dict[str, List[int]] = {}
        for (index, family_id) in enumerate(family_ids):
            grouped.setdefault(str(family_id), []).append(index)
        family_losses: List[torch.Tensor] = []
        for indices in grouped.values():
            index_tensor = torch.tensor(indices, device=logits_y1.device, dtype=torch.long)
            family_logits = logits_y1[index_tensor].float()
            family_targets = targets_y1[index_tensor] > 0.5
            positives = family_logits[family_targets]
            negatives = family_logits[~family_targets]
            if positives.numel() == 0 or negatives.numel() == 0:
                continue
            weights = torch.softmax(positives / self.positive_anchor_temperature, dim=0)
            soft_best_positive = torch.sum(weights * positives)
            violations = (negatives - soft_best_positive + self.margin) / self.rank_temperature
            family_losses.append(F.softplus(violations).mean())
        if not family_losses:
            return (logits_y1.sum() * 0.0, 0)
        return (torch.stack(family_losses).mean(), len(family_losses))

class CompleteRecoveryFamilyRankingLoss(nn.Module):

    def __init__(self, margin: float, rank_temperature: float, positive_anchor_temperature: float):
        super().__init__()
        self.margin = margin
        self.rank_temperature = rank_temperature
        self.positive_anchor_temperature = positive_anchor_temperature

    def forward(self, logits_y1: torch.Tensor, targets_y1: torch.Tensor, family_ids: Sequence[str]) -> tuple[torch.Tensor, int]:
        if logits_y1.ndim != 1 or targets_y1.ndim != 1:
            raise ValueError('Complete-recovery loss expects one-dimensional logits and targets')
        if len(family_ids) != logits_y1.numel():
            raise ValueError('family_ids and logits_y1 length mismatch')
        grouped: Dict[str, List[int]] = {}
        for (index, family_id) in enumerate(family_ids):
            grouped.setdefault(str(family_id), []).append(index)
        family_losses: List[torch.Tensor] = []
        for indices in grouped.values():
            index_tensor = torch.tensor(indices, device=logits_y1.device, dtype=torch.long)
            family_logits = logits_y1[index_tensor].float()
            family_targets = targets_y1[index_tensor] > 0.5
            positives = family_logits[family_targets]
            negatives = family_logits[~family_targets]
            if positives.numel() == 0 or negatives.numel() == 0:
                continue
            softmin_weights = torch.softmax(-positives / self.positive_anchor_temperature, dim=0)
            soft_worst_positive = torch.sum(softmin_weights * positives)
            violations = (negatives - soft_worst_positive + self.margin) / self.rank_temperature
            log_mean_exp = torch.logsumexp(violations, dim=0) - torch.log(violations.new_tensor(float(violations.numel())))
            family_losses.append(F.softplus(log_mean_exp))
        if not family_losses:
            return (logits_y1.sum() * 0.0, 0)
        return (torch.stack(family_losses).mean(), len(family_losses))

class TopKDualAnchorFamilyLoss(nn.Module):

    def __init__(self, keep_margin: float, tail_margin: float, positive_anchor_temperature: float, keep_weight: float, tail_at3_weight: float, tail_at5_weight: float):
        super().__init__()
        self.keep_margin = keep_margin
        self.tail_margin = tail_margin
        self.positive_anchor_temperature = positive_anchor_temperature
        self.keep_weight = keep_weight
        self.tail_at3_weight = tail_at3_weight
        self.tail_at5_weight = tail_at5_weight

    def forward(self, logits_y1: torch.Tensor, targets_y1: torch.Tensor, family_ids: Sequence[str]) -> Dict[str, Any]:
        if logits_y1.ndim != 1 or targets_y1.ndim != 1:
            raise ValueError('Top-K dual-anchor loss expects one-dimensional logits and targets')
        if len(family_ids) != logits_y1.numel():
            raise ValueError('family_ids and logits_y1 length mismatch')
        grouped: Dict[str, List[int]] = {}
        for (index, family_id) in enumerate(family_ids):
            grouped.setdefault(str(family_id), []).append(index)
        keep_losses: List[torch.Tensor] = []
        tail_at3_losses: List[torch.Tensor] = []
        tail_at5_losses: List[torch.Tensor] = []
        for indices in grouped.values():
            index_tensor = torch.tensor(indices, device=logits_y1.device, dtype=torch.long)
            family_logits = logits_y1[index_tensor].float()
            family_targets = targets_y1[index_tensor] > 0.5
            positives = family_logits[family_targets]
            negatives = family_logits[~family_targets]
            if positives.numel() == 0 or negatives.numel() == 0:
                continue
            best_weights = torch.softmax(positives / self.positive_anchor_temperature, dim=0)
            worst_weights = torch.softmax(-positives / self.positive_anchor_temperature, dim=0)
            soft_best_positive = torch.sum(best_weights * positives)
            soft_worst_positive = torch.sum(worst_weights * positives)
            sorted_negatives = torch.sort(negatives, descending=True).values
            keep_losses.append(F.relu(self.keep_margin + sorted_negatives[0] - soft_best_positive))
            positive_count = int(positives.numel())
            for (top_k, destination) in ((3, tail_at3_losses), (5, tail_at5_losses)):
                boundary_rank = top_k - positive_count + 1
                if boundary_rank < 1 or boundary_rank > sorted_negatives.numel():
                    continue
                boundary_negative = sorted_negatives[boundary_rank - 1]
                destination.append(F.relu(self.tail_margin + boundary_negative - soft_worst_positive))
        zero = logits_y1.sum() * 0.0

        def mean_or_zero(values: List[torch.Tensor]) -> torch.Tensor:
            return torch.stack(values).mean() if values else zero
        loss_keep = mean_or_zero(keep_losses)
        loss_tail_at3 = mean_or_zero(tail_at3_losses)
        loss_tail_at5 = mean_or_zero(tail_at5_losses)
        total = self.keep_weight * loss_keep + self.tail_at3_weight * loss_tail_at3 + self.tail_at5_weight * loss_tail_at5
        return {'loss': total, 'loss_keep': loss_keep, 'loss_tail_at3': loss_tail_at3, 'loss_tail_at5': loss_tail_at5, 'valid_families': len(keep_losses), 'valid_tail_at3_families': len(tail_at3_losses), 'valid_tail_at5_families': len(tail_at5_losses)}

class SmoothTopKDualAnchorFamilyLoss(nn.Module):

    def __init__(self, keep_margin: float, tail_at3_margin: float, tail_at5_margin: float, rank_temperature: float, positive_anchor_temperature: float, keep_weight: float, tail_at3_weight: float, tail_at5_weight: float):
        super().__init__()
        self.keep_margin = keep_margin
        self.tail_at3_margin = tail_at3_margin
        self.tail_at5_margin = tail_at5_margin
        self.rank_temperature = rank_temperature
        self.positive_anchor_temperature = positive_anchor_temperature
        self.keep_weight = keep_weight
        self.tail_at3_weight = tail_at3_weight
        self.tail_at5_weight = tail_at5_weight

    def _smooth_anchor(self, positives: torch.Tensor, *, best: bool) -> torch.Tensor:
        direction = 1.0 if best else -1.0
        scaled = direction * positives / self.positive_anchor_temperature
        log_count = torch.log(positives.new_tensor(float(positives.numel())))
        anchor = self.positive_anchor_temperature * (torch.logsumexp(scaled, dim=0) - log_count)
        return direction * anchor

    def _smooth_hinge(self, violation: torch.Tensor) -> torch.Tensor:
        return self.rank_temperature * F.softplus(violation / self.rank_temperature)

    def forward(self, logits_y1: torch.Tensor, targets_y1: torch.Tensor, family_ids: Sequence[str]) -> Dict[str, Any]:
        if logits_y1.ndim != 1 or targets_y1.ndim != 1:
            raise ValueError('Smooth Top-K dual-anchor loss expects one-dimensional logits and targets')
        if len(family_ids) != logits_y1.numel():
            raise ValueError('family_ids and logits_y1 length mismatch')
        grouped: Dict[str, List[int]] = {}
        for (index, family_id) in enumerate(family_ids):
            grouped.setdefault(str(family_id), []).append(index)
        keep_losses: List[torch.Tensor] = []
        tail_at3_losses: List[torch.Tensor] = []
        tail_at5_losses: List[torch.Tensor] = []
        keep_violations: List[torch.Tensor] = []
        tail_at3_violations: List[torch.Tensor] = []
        tail_at5_violations: List[torch.Tensor] = []
        for indices in grouped.values():
            index_tensor = torch.tensor(indices, device=logits_y1.device, dtype=torch.long)
            family_logits = logits_y1[index_tensor].float()
            family_targets = targets_y1[index_tensor] > 0.5
            positives = family_logits[family_targets]
            negatives = family_logits[~family_targets]
            if positives.numel() == 0 or negatives.numel() == 0:
                continue
            smooth_best_positive = self._smooth_anchor(positives, best=True)
            smooth_worst_positive = self._smooth_anchor(positives, best=False)
            sorted_negatives = torch.sort(negatives, descending=True).values
            keep_violation = self.keep_margin + sorted_negatives[0] - smooth_best_positive
            keep_violations.append(keep_violation)
            keep_losses.append(self._smooth_hinge(keep_violation))
            positive_count = int(positives.numel())
            for (top_k, margin, loss_destination, violation_destination) in ((3, self.tail_at3_margin, tail_at3_losses, tail_at3_violations), (5, self.tail_at5_margin, tail_at5_losses, tail_at5_violations)):
                boundary_rank = top_k - positive_count + 1
                if boundary_rank < 1 or boundary_rank > sorted_negatives.numel():
                    continue
                boundary_negative = sorted_negatives[boundary_rank - 1]
                violation = margin + boundary_negative - smooth_worst_positive
                violation_destination.append(violation)
                loss_destination.append(self._smooth_hinge(violation))
        zero = logits_y1.sum() * 0.0

        def mean_or_zero(values: List[torch.Tensor]) -> torch.Tensor:
            return torch.stack(values).mean() if values else zero

        def active_count(values: List[torch.Tensor]) -> int:
            return sum((int(value.detach().float().item() > 0.0) for value in values))
        loss_keep = mean_or_zero(keep_losses)
        loss_tail_at3 = mean_or_zero(tail_at3_losses)
        loss_tail_at5 = mean_or_zero(tail_at5_losses)
        total = self.keep_weight * loss_keep + self.tail_at3_weight * loss_tail_at3 + self.tail_at5_weight * loss_tail_at5
        return {'loss': total, 'loss_keep': loss_keep, 'loss_tail_at3': loss_tail_at3, 'loss_tail_at5': loss_tail_at5, 'valid_families': len(keep_losses), 'valid_tail_at3_families': len(tail_at3_losses), 'valid_tail_at5_families': len(tail_at5_losses), 'active_keep_families': active_count(keep_violations), 'active_tail_at3_families': active_count(tail_at3_violations), 'active_tail_at5_families': active_count(tail_at5_violations), 'mean_keep_violation': mean_or_zero(keep_violations), 'mean_tail_at3_violation': mean_or_zero(tail_at3_violations), 'mean_tail_at5_violation': mean_or_zero(tail_at5_violations)}

class Stage3Objective(nn.Module):

    def __init__(self, candidate_objective: nn.Module, rank_objective: nn.Module, rank_weight: float):
        super().__init__()
        self.candidate_objective = candidate_objective
        self.rank_objective = rank_objective
        self.rank_weight = rank_weight

    def forward(self, logits_y1: torch.Tensor, logits_y2: Optional[torch.Tensor], targets_y1: torch.Tensor, targets_y2: Optional[torch.Tensor], family_ids: Sequence[str]) -> Dict[str, Any]:
        candidate = self.candidate_objective(logits_y1, logits_y2, targets_y1, targets_y2)
        if self.rank_weight > 0:
            (rank_loss, valid_families) = self.rank_objective(logits_y1, targets_y1, family_ids)
        else:
            rank_loss = logits_y1.sum() * 0.0
            valid_families = 0
        total = candidate['loss'] + self.rank_weight * rank_loss
        return {'loss': total, 'loss_candidate': candidate['loss'], 'loss_y1': candidate['loss_y1'], 'loss_y2': candidate['loss_y2'], 'loss_family_rank': rank_loss, 'rank_valid_families': valid_families}
__all__ = ['CompleteRecoveryFamilyRankingLoss', 'SmoothTopKDualAnchorFamilyLoss', 'SoftBestFamilyRankingLoss', 'Stage3Objective', 'TopKDualAnchorFamilyLoss']
