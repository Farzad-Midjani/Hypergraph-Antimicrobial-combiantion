from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import config
from utils import compute_dynamic_class_weights

def compute_class_margin_loss(
    logits: torch.Tensor,
    labels: torch.Tensor
) -> torch.Tensor:

    if logits.numel() == 0 or labels.numel() == 0:
        return logits.new_tensor(0.0)

    num_classes = logits.size(1)
    class_margins = logits.new_tensor([
        float(config.get("synergy_margin", 0.30)),
        float(config.get("antagonism_margin", 0.18)),
        float(config.get("non_interaction_margin", 0.12)),
    ])[:num_classes]
    class_margin_weights = logits.new_tensor([
        float(config.get("synergy_margin_weight", 1.35)),
        float(config.get("antagonism_margin_weight", 1.00)),
        float(config.get("non_interaction_margin_weight", 0.85)),
    ])[:num_classes]

    true_logits = logits.gather(1, labels.view(-1, 1)).squeeze(1)
    competitor_logits = logits.masked_fill(
        F.one_hot(labels, num_classes=num_classes).bool(),
        float("-inf")
    )
    hardest_competitor = competitor_logits.max(dim=1).values

    required_margin = class_margins.gather(0, labels)
    sample_weights = class_margin_weights.gather(0, labels)

    margin_violations = F.relu(required_margin - (true_logits - hardest_competitor))
    return (sample_weights * margin_violations).mean()


def compute_synergy_pairwise_penalty(
    logits: torch.Tensor,
    labels: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:

    if logits.numel() == 0 or labels.numel() == 0:
        zero = logits.new_tensor(0.0)
        return zero, zero

    synergy_mask = (labels == 0)
    if not synergy_mask.any():
        zero = logits.new_tensor(0.0)
        return zero, zero

    synergy_logits = logits[synergy_mask]
    margin_vs_antagonism = float(config.get("synergy_vs_antagonism_margin", 0.25))
    margin_vs_noninteraction = float(config.get("synergy_vs_noninteraction_margin", 0.15))

    penalty_vs_antagonism = F.relu(synergy_logits[:, 1] - synergy_logits[:, 0] + margin_vs_antagonism).mean()
    penalty_vs_noninteraction = F.relu(synergy_logits[:, 2] - synergy_logits[:, 0] + margin_vs_noninteraction).mean()

    return penalty_vs_antagonism, penalty_vs_noninteraction


def compute_non_interaction_auxiliary_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    criterion: nn.Module,
    sample_weights: Optional[torch.Tensor] = None
) -> torch.Tensor:

    if logits.numel() == 0 or labels.numel() == 0:
        return logits.new_tensor(0.0)

    if logits.size(1) < 3:
        return logits.new_tensor(0.0)

    non_interaction_logit = logits[:, 2] - torch.logsumexp(logits[:, :2], dim=1)
    non_interaction_target = (labels == 2).float()
    loss = criterion(non_interaction_logit, non_interaction_target)
    if loss.dim() > 0:
        if sample_weights is not None:
            loss = loss * sample_weights.to(device=loss.device, dtype=loss.dtype)
        return loss.mean()
    return loss


class DynamicClassBalancedFocalLoss(nn.Module):
    """
    Fold-level weighted classification loss.
    """
    def __init__(self, gamma=0.0, reduction='mean', class_boosts=None, label_smoothing: float = 0.0):
        super(DynamicClassBalancedFocalLoss, self).__init__()
        self.gamma = float(gamma)
        self.reduction = reduction
        self.eps = 1e-6
        self.label_smoothing = float(label_smoothing)

        if class_boosts is None:
            class_boosts = {0: 1.0, 1: 1.0, 2: 1.0}
        self.class_boosts = class_boosts

        self.register_buffer('running_weights', torch.ones(3))
        self.register_buffer('update_count', torch.tensor(0))

    def update_weights(self, labels: torch.Tensor):
        if not config.get('use_dynamic_weights', False):
            return

        if self.update_count % config.get('weight_update_frequency', 10) == 0:
            current_weights = compute_dynamic_class_weights(
                labels,
                num_classes=int(self.running_weights.numel()),
                smoothing_factor=config.get('weight_smoothing_factor', 0.9),
                previous_weights=self.running_weights,
                max_weight_ratio=config.get('max_weight_ratio', 5.0)
            )
            self.running_weights = current_weights
        self.update_count += 1

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor, sample_weights: Optional[torch.Tensor] = None) -> torch.Tensor:
        if inputs.numel() == 0 or targets.numel() == 0:
            return inputs.new_tensor(0.0)

        if config.get('use_dynamic_weights', False) and self.training:
            self.update_weights(targets)

        log_probs = F.log_softmax(inputs, dim=1)
        nll = -log_probs.gather(1, targets.view(-1, 1)).squeeze(1)

        if self.label_smoothing > 0.0:
            smooth_loss = -log_probs.mean(dim=1)
            base_loss = (1.0 - self.label_smoothing) * nll + self.label_smoothing * smooth_loss
        else:
            base_loss = nll

        class_weights = self.running_weights.to(device=inputs.device, dtype=inputs.dtype)
        class_sample_weights = class_weights.gather(0, targets)

        boost_factors = torch.ones_like(targets, dtype=inputs.dtype, device=inputs.device)
        for cls, boost in self.class_boosts.items():
            boost_factors[targets == cls] = float(boost)

        loss = base_loss * class_sample_weights * boost_factors

        if sample_weights is not None:
            loss = loss * sample_weights.to(device=inputs.device, dtype=inputs.dtype)

        if self.gamma > 0.0:
            pt = torch.exp(-base_loss).clamp(min=self.eps, max=1.0)
            loss = loss * (1.0 - pt).pow(self.gamma)

        if self.reduction == 'sum':
            return loss.sum()
        if self.reduction == 'none':
            return loss
        return loss.mean()
