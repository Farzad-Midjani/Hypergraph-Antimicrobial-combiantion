from __future__ import annotations

import random
from typing import Dict

import numpy as np
import torch
import torch.nn as nn

from config import config

def set_seed(seed: int = 42):
    """
    Random seed for reproducibility in Python, NumPy, and PyTorch.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
                                                           
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def reset_weights(m: nn.Module):

    if isinstance(m, (nn.Linear, nn.Embedding)):
        if hasattr(m, 'weight') and m.weight is not None:
            if m.weight.requires_grad:
                                                        
                nn.init.xavier_uniform_(m.weight)
        if hasattr(m, 'bias') and m.bias is not None:
            if m.bias.requires_grad:
                nn.init.zeros_(m.bias)
    elif isinstance(m, (nn.LayerNorm, nn.GroupNorm)):
        if m.weight is not None and m.weight.requires_grad:
            nn.init.ones_(m.weight)
        if m.bias is not None and m.bias.requires_grad:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.Conv2d):
                                                         
        if m.weight.requires_grad:
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        if m.bias is not None and m.bias.requires_grad:
            nn.init.zeros_(m.bias)


def apply_protected_class_weight_policy(weights: torch.Tensor, num_classes: int) -> torch.Tensor:

    protected = weights.clone().float()

    if config.get("protect_synergy_from_inverse_reweighting", True) and num_classes >= 2:
        protected[0] = torch.clamp(
            protected[0],
            min=float(config.get("synergy_weight_floor", 1.0)),
            max=float(config.get("synergy_weight_cap", 1.25))
        )
        protected[1] = torch.clamp(
            protected[1],
            min=float(config.get("antagonism_weight_floor", 1.0)),
            max=float(config.get("antagonism_weight_cap", 1.5))
        )

    if num_classes >= 3:
        protected[2] = torch.clamp(
            protected[2],
            min=float(config.get("non_interaction_weight_floor", 1.0)),
            max=float(config.get("non_interaction_weight_cap", 1.0))
        )

    return protected


def compute_dynamic_class_weights(labels: torch.Tensor, num_classes: int = 3, 
                                  smoothing_factor: float = 0.9,
                                  previous_weights: Optional[torch.Tensor] = None,
                                  max_weight_ratio: float = 2.0) -> torch.Tensor:

    counts = torch.bincount(labels, minlength=num_classes).float()
    counts = counts + 1e-8

    total = labels.size(0)
    weights = torch.sqrt(total / (counts * num_classes))
    weights = weights / weights.mean()

    min_weight = weights.min()
    max_allowed = min_weight * max_weight_ratio
    weights = torch.clamp(weights, min=0.1, max=max_allowed)

    if previous_weights is not None:
        weights = smoothing_factor * previous_weights + (1 - smoothing_factor) * weights

    weights = apply_protected_class_weight_policy(weights, num_classes=num_classes)
    return weights


def init_ema_state(model: nn.Module) -> Dict[str, torch.Tensor]:

    ema_state = {}
    for name, param in model.state_dict().items():
        if torch.is_tensor(param):
            ema_state[name] = param.detach().clone()
    return ema_state


def update_ema_state(model: nn.Module, ema_state: Dict[str, torch.Tensor], decay: float) -> None:

    with torch.no_grad():
        current_state = model.state_dict()
        for name, tensor in current_state.items():
            if not torch.is_tensor(tensor):
                continue
            if name not in ema_state:
                ema_state[name] = tensor.detach().clone()
            else:
                ema_state[name].mul_(decay).add_(tensor.detach(), alpha=(1.0 - decay))


def swap_in_ema_weights(model: nn.Module, ema_state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:

    backup = {}
    current_state = model.state_dict()
    for name, tensor in current_state.items():
        if torch.is_tensor(tensor):
            backup[name] = tensor.detach().clone()
    model.load_state_dict(ema_state, strict=False)
    return backup


def restore_model_weights(model: nn.Module, backup_state: Dict[str, torch.Tensor]) -> None:

    model.load_state_dict(backup_state, strict=False)


def get_negative_curriculum_fraction(epoch_idx: int) -> float:

    warmup_epochs = int(config.get("negative_curriculum_warmup_epochs", 0))
    if epoch_idx < warmup_epochs:
        return 0.0

    start_fraction = float(config.get("negative_curriculum_start_fraction", 1.0))
    start_fraction = min(max(start_fraction, 0.0), 1.0)

    ramp_epochs = int(config.get("negative_curriculum_ramp_epochs", 0))
    if ramp_epochs <= 1:
        return 1.0

    steps_since_warmup = epoch_idx - warmup_epochs
    progress = min(1.0, max(0.0, steps_since_warmup / float(ramp_epochs - 1)))
    return float(start_fraction + (1.0 - start_fraction) * progress)


def get_dynamic_non_interaction_selection_floor(epoch_idx: Optional[int] = None) -> float:

    base_floor = float(config.get("selection_min_non_interaction_accuracy", 0.12))
    early_floor = float(config.get("selection_min_non_interaction_accuracy_early", min(0.05, base_floor)))

    if epoch_idx is None:
        return base_floor

    ramp_start = int(config.get("selection_non_interaction_floor_ramp_start_epoch", 8))
    ramp_epochs = max(int(config.get("selection_non_interaction_floor_ramp_epochs", 12)), 1)
    epoch_number = int(epoch_idx) + 1

    if epoch_number <= ramp_start:
        return early_floor

    progress = min(1.0, max(0.0, (epoch_number - ramp_start) / float(ramp_epochs)))
    return float(early_floor + (base_floor - early_floor) * progress)


def compute_class_weights(labels: np.ndarray, num_classes: int = 3) -> torch.Tensor:

    counts = np.bincount(labels, minlength=num_classes)
    counts = np.maximum(counts, 1e-8)

    total = len(labels)
    weights = np.sqrt(total / (counts * num_classes))
    weights = weights / weights.mean()
    weights = np.minimum(weights, 5.0)

    weight_tensor = torch.tensor(weights, dtype=torch.float32)
    weight_tensor = apply_protected_class_weight_policy(weight_tensor, num_classes=num_classes)
    return weight_tensor
