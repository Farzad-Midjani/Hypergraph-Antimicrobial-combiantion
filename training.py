from __future__ import annotations

import os
import random
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from config import config
from data_processing import construct_dynamic_adjacency_matrix
from evaluation import (
    compute_combination_index,
    compute_metrics,
    compute_per_class_accuracies,
    compute_selection_score,
    perform_statistical_tests,
    search_optimal_class_logit_bias,
)
from losses import (
    DynamicClassBalancedFocalLoss,
    compute_class_margin_loss,
    compute_non_interaction_auxiliary_loss,
    compute_synergy_pairwise_penalty,
)
from sampling import (
    _build_positive_relation_index,
    stratified_edge_mini_batches,
)
from utils import (
    get_dynamic_non_interaction_selection_floor,
    get_negative_curriculum_fraction,
    init_ema_state,
    restore_model_weights,
    swap_in_ema_weights,
    update_ema_state,
)

def train_model(
    model: nn.Module,
    optimizer: optim.Optimizer,
    scheduler: Any,
    all_3node_edges: List[List[int]],
    base_labels: torch.Tensor,
    node_features: torch.Tensor,
    train_edge_indices: np.ndarray,
    val_edge_indices: np.ndarray,
    drug_indices: List[int],
    bacteria_indices: List[int],
    class_weights: torch.Tensor,
    fold_id: int = 0,
    checkpoint_path: Optional[str] = None
) -> Dict[str, Any]:

    device = config["device"]
    base_labels = base_labels.to(device)
    node_features = node_features.to(device)
    class_weights = class_weights.to(device=device, dtype=torch.float32)

    if checkpoint_path is None:
        checkpoint_path = os.path.join(config["best_model_dir"], f"best_model_fold{fold_id}.pt")
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)

    checkpoint_root, checkpoint_ext = os.path.splitext(checkpoint_path)
    provisional_checkpoint_path = f"{checkpoint_root}_provisional{checkpoint_ext or '.pt'}"
    confirmed_checkpoint_path = f"{checkpoint_root}_confirmed{checkpoint_ext or '.pt'}"

    class_boosts = {
        0: float(config.get("synergy_class_boost", 1.0)),
        1: float(config.get("antagonism_detection_boost", 1.0)),
        2: float(config.get("non_interaction_class_boost", 1.0)),
    }

    classification_criterion = DynamicClassBalancedFocalLoss(
        gamma=config["focal_loss_gamma"],
        class_boosts=class_boosts,
        label_smoothing=float(config.get("label_smoothing", 0.0))
    ).to(device)
    with torch.no_grad():
        classification_criterion.running_weights.copy_(class_weights)

    antagonism_criterion = nn.BCEWithLogitsLoss().to(device)

    train_label_array = np.asarray([int(base_labels[i].item()) for i in train_edge_indices], dtype=np.int64)
    num_non_interaction = max(int(np.sum(train_label_array == 2)), 1)
    num_real_interaction = max(int(np.sum(train_label_array != 2)), 1)
    non_interaction_pos_weight = min(
        float(num_real_interaction) / float(num_non_interaction),
        float(config.get("non_interaction_aux_pos_weight_cap", 3.0))
    )
    non_interaction_criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(non_interaction_pos_weight, dtype=torch.float32, device=device),
        reduction='none'
    ).to(device)
    interaction_criterion = nn.BCEWithLogitsLoss(reduction='none').to(device)

    use_ema = bool(config.get("use_ema_for_validation", True))
    ema_decay = float(config.get("ema_decay", 0.995))
    ema_state = init_ema_state(model) if use_ema else None

    best_val_loss = float("inf")
    best_epoch = 0
    best_val_f1_macro = 0.0
    best_balanced_accuracy = 0.0
    best_positive_acc = 0.0
    best_synergy_acc = 0.0
    best_antagonism_acc = 0.0
    best_non_interaction_acc = 0.0
    best_selection_score = -float("inf")
    best_checkpoint_status = "none"
    best_model_path = checkpoint_path

    confirmed_epoch = 0
    confirmed_val_loss = float("inf")
    confirmed_selection_score = -float("inf")
    confirmed_positive_acc = 0.0
    confirmed_synergy_acc = 0.0
    confirmed_antagonism_acc = 0.0
    confirmed_non_interaction_acc = 0.0

    best_early_stop_score = -float("inf")
    smoothed_selection_score = None
    best_class_accuracies = {"synergy": 0.0, "antagonism": 0.0, "non-interaction": 0.0}
    best_logit_bias = torch.zeros(3, dtype=torch.float32, device=device)
    epochs_no_improve = 0

    all_train_edges = [all_3node_edges[i] for i in train_edge_indices]
    all_train_labels = [int(base_labels[i].item()) for i in train_edge_indices]
    observed_real_edge_tuples = config.get("_real_observed_edge_tuples", set())

    positive_train_edges_all = [
        edge for edge, label in zip(all_train_edges, all_train_labels)
        if label in (0, 1)
    ]
    positive_train_labels_all = [
        label for label in all_train_labels
        if label in (0, 1)
    ]
    verified_non_interaction_train_edges_all = [
        edge for edge, label in zip(all_train_edges, all_train_labels)
        if label == 2 and tuple(edge) in observed_real_edge_tuples
    ]
    synthetic_negative_train_edges_all = [
        edge for edge, label in zip(all_train_edges, all_train_labels)
        if label == 2 and tuple(edge) not in observed_real_edge_tuples
    ]

    positive_train_support_edges = list(positive_train_edges_all)
    if len(positive_train_support_edges) == 0:
        positive_train_support_edges = all_train_edges

    negative_warmup_epochs = int(config.get("negative_curriculum_warmup_epochs", 0))

    for epoch in range(config["num_epochs"]):
        model.train()
        train_losses = []

        negative_fraction = get_negative_curriculum_fraction(epoch)
        if negative_fraction <= 0.0 or len(synthetic_negative_train_edges_all) == 0:
            real_train_edges = list(positive_train_edges_all) + list(verified_non_interaction_train_edges_all)
            real_train_labels = (
                list(positive_train_labels_all)
                + [2] * len(verified_non_interaction_train_edges_all)
            )
        else:
            num_negatives_active = max(1, int(round(len(synthetic_negative_train_edges_all) * negative_fraction)))
            num_negatives_active = min(num_negatives_active, len(synthetic_negative_train_edges_all))
            active_negative_indices = np.random.choice(
                len(synthetic_negative_train_edges_all),
                size=num_negatives_active,
                replace=False
            )
            active_negative_edges = [synthetic_negative_train_edges_all[i] for i in active_negative_indices]

            real_train_edges = (
                list(positive_train_edges_all)
                + list(verified_non_interaction_train_edges_all)
                + active_negative_edges
            )
            real_train_labels = (
                list(positive_train_labels_all)
                + [2] * len(verified_non_interaction_train_edges_all)
                + [2] * len(active_negative_edges)
            )

            epoch_perm = np.random.permutation(len(real_train_edges))
            real_train_edges = [real_train_edges[i] for i in epoch_perm]
            real_train_labels = [real_train_labels[i] for i in epoch_perm]

        train_edges = list(real_train_edges)
        train_labels = torch.tensor(real_train_labels, dtype=torch.long, device=device)

        combined_edges = list(train_edges)
        combined_class_labels = train_labels.tolist()
        combined_minority_labels = [1.0 if lab == 1 else 0.0 for lab in combined_class_labels]

        if epoch >= 5 and len(combined_class_labels) > 0:
            class_counts = {}
            for label in combined_class_labels:
                class_counts[label] = class_counts.get(label, 0) + 1

            max_class_count = max(class_counts.values())
            class_indices = {c: [] for c in class_counts.keys()}
            for idx, label in enumerate(combined_class_labels):
                class_indices[label].append(idx)

                                                                                 
                                                                                      
                                                                                       
            upsample_targets = {
                1: float(config.get("antagonism_upsample_target_fraction", 0.25)),
                2: float(config.get("non_interaction_upsample_target_fraction", 0.0)),
            }
            for cls, upsample_fraction in upsample_targets.items():
                if upsample_fraction <= 0:
                    continue
                if cls in class_indices and len(class_indices[cls]) > 0:
                    target_count = min(
                        int(max_class_count * upsample_fraction),
                        max_class_count - class_counts[cls]
                    )
                    num_to_add = min(target_count, len(class_indices[cls]))
                    for _ in range(num_to_add):
                        sample_idx = random.choice(class_indices[cls])
                        edge = combined_edges[sample_idx]
                        label = combined_class_labels[sample_idx]
                        combined_edges.append(edge)
                        combined_class_labels.append(label)
                        combined_minority_labels.append(1.0 if label == 1 else 0.0)

        combined_class_labels = torch.tensor(combined_class_labels, dtype=torch.long, device=device)
        combined_minority_labels = torch.tensor(combined_minority_labels, dtype=torch.float, device=device)

        support_edges_for_training = positive_train_support_edges if len(positive_train_support_edges) > 0 else real_train_edges
        support_relation_index_for_training = _build_positive_relation_index(support_edges_for_training) if support_edges_for_training else None
        train_adjacency = construct_dynamic_adjacency_matrix(
            len(node_features), support_edges_for_training, device
        )

        try:
            batches = list(stratified_edge_mini_batches(
                combined_edges,
                combined_class_labels,
                config["batch_size"],
                config["min_samples_per_class"]
            ))
        except Exception as e:
            print(f"Batch creation error: {e}")
            batches = []

        random.shuffle(batches)
        optimizer.zero_grad()

        for batch_idx, (batch_edges, batch_labels) in enumerate(batches):
            try:
                batch_labels = batch_labels.to(device)
                batch_minority_labels = torch.tensor(
                    [1.0 if label == 1 else 0.0 for label in batch_labels.detach().cpu().tolist()],
                    dtype=torch.float,
                    device=device
                )
                real_interaction_mask = (batch_labels != 2)

                class_out, minority_out, interaction_out = model(
                    node_features,
                    batch_edges,
                    train_adjacency,
                    support_edges=support_edges_for_training
                )

                batch_size = class_out.size(0)
                if batch_labels.size(0) != batch_size:
                    if batch_labels.size(0) > batch_size:
                        batch_labels = batch_labels[:batch_size]
                        batch_minority_labels = batch_minority_labels[:batch_size]
                    else:
                        class_out = class_out[:batch_labels.size(0)]
                        minority_out = minority_out[:batch_labels.size(0)]
                        interaction_out = interaction_out[:batch_labels.size(0)]
                        batch_size = batch_labels.size(0)

                batch_confidence_weights = compute_negative_sample_confidence_weights(
                    batch_edges,
                    batch_labels,
                    support_relation_index_for_training,
                    device=device,
                    dtype=class_out.dtype
                )

                loss_class = classification_criterion(class_out, batch_labels, sample_weights=batch_confidence_weights)
                if minority_out.size(0) == batch_minority_labels.size(0) and real_interaction_mask.any():
                    loss_minority = antagonism_criterion(
                        minority_out.squeeze(-1)[real_interaction_mask],
                        batch_minority_labels[real_interaction_mask]
                    )
                else:
                    loss_minority = torch.tensor(0.0, device=device)

                interaction_targets = (batch_labels != 2).float()
                if interaction_out.size(0) == interaction_targets.size(0):
                    interaction_loss_vec = interaction_criterion(
                        interaction_out.squeeze(-1),
                        interaction_targets
                    )
                    interaction_loss = (interaction_loss_vec * batch_confidence_weights).mean()
                else:
                    interaction_loss = torch.tensor(0.0, device=device)

                loss_non_interaction = compute_non_interaction_auxiliary_loss(
                    class_out,
                    batch_labels,
                    non_interaction_criterion,
                    sample_weights=batch_confidence_weights
                )
                loss_margin = compute_class_margin_loss(class_out, batch_labels)

                loss_synergy_vs_antagonism, loss_synergy_vs_noninteraction = compute_synergy_pairwise_penalty(
                    class_out, batch_labels
                )

                loss_train = (
                    loss_class
                    + float(config.get("antagonism_aux_weight", 0.06)) * loss_minority
                    + float(config.get("interaction_aux_weight", 0.12)) * interaction_loss
                    + float(config.get("non_interaction_aux_weight", 0.05)) * loss_non_interaction
                    + float(config.get("margin_loss_weight", 0.03)) * loss_margin
                    + float(config.get("synergy_vs_antagonism_penalty_weight", 0.10)) * loss_synergy_vs_antagonism
                    + float(config.get("synergy_vs_noninteraction_penalty_weight", 0.04)) * loss_synergy_vs_noninteraction
                )
                train_losses.append(float(loss_train.detach().cpu().item()))

                scaled_loss = loss_train / config["gradient_accumulation_steps"]
                scaled_loss.backward()

                should_step = (
                    (batch_idx + 1) % config["gradient_accumulation_steps"] == 0
                    or (batch_idx + 1) == len(batches)
                )
                if should_step:
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(),
                        config["gradient_clip_val"]
                    )
                    optimizer.step()
                    if ema_state is not None:
                        update_ema_state(model, ema_state, decay=ema_decay)
                    optimizer.zero_grad()

            except Exception as e:
                print(f"Forward/loss error in batch {batch_idx}: {e}")
                continue


        ema_backup_state = None
        if ema_state is not None:
            ema_backup_state = swap_in_ema_weights(model, ema_state)

        model.eval()
        val_metrics = {}
        with torch.no_grad():
            val_real_edges = [all_3node_edges[i] for i in val_edge_indices]
            val_real_labels = [int(base_labels[i].item()) for i in val_edge_indices]

            val_labels_combined = torch.tensor(val_real_labels, dtype=torch.long, device=device)
            val_minority_combined = torch.tensor(
                [1.0 if lab == 1 else 0.0 for lab in val_real_labels],
                dtype=torch.float,
                device=device
            )
            val_real_interaction_mask = (val_labels_combined != 2)

            support_edges_for_validation = positive_train_support_edges if len(positive_train_support_edges) > 0 else val_real_edges
            val_adjacency = construct_dynamic_adjacency_matrix(
                len(node_features), support_edges_for_validation, device
            )

            try:
                val_support_relation_index = _build_positive_relation_index(support_edges_for_validation) if support_edges_for_validation else None
                val_class_out, val_minority_out, val_interaction_out = model(
                    node_features,
                    val_real_edges,
                    val_adjacency,
                    support_edges=support_edges_for_validation
                )

                val_batch_size = val_class_out.size(0)
                if val_labels_combined.size(0) != val_batch_size:
                    if val_labels_combined.size(0) > val_batch_size:
                        val_labels_combined = val_labels_combined[:val_batch_size]
                        val_minority_combined = val_minority_combined[:val_batch_size]
                    else:
                        val_class_out = val_class_out[:val_labels_combined.size(0)]
                        val_minority_out = val_minority_out[:val_labels_combined.size(0)]
                        val_interaction_out = val_interaction_out[:val_labels_combined.size(0)]
                        val_batch_size = val_labels_combined.size(0)

                val_confidence_weights = compute_negative_sample_confidence_weights(
                    val_real_edges,
                    val_labels_combined,
                    val_support_relation_index,
                    device=device,
                    dtype=val_class_out.dtype
                )

                val_loss_class = classification_criterion(val_class_out, val_labels_combined, sample_weights=val_confidence_weights)
                if val_minority_out.size(0) == val_minority_combined.size(0) and val_real_interaction_mask.any():
                    val_loss_minority = antagonism_criterion(
                        val_minority_out.squeeze(-1)[val_real_interaction_mask],
                        val_minority_combined[val_real_interaction_mask]
                    )
                else:
                    val_loss_minority = torch.tensor(0.0, device=device)

                val_interaction_targets = (val_labels_combined != 2).float()
                if val_interaction_out.size(0) == val_interaction_targets.size(0):
                    val_interaction_loss_vec = interaction_criterion(
                        val_interaction_out.squeeze(-1),
                        val_interaction_targets
                    )
                    val_interaction_loss = (val_interaction_loss_vec * val_confidence_weights).mean()
                else:
                    val_interaction_loss = torch.tensor(0.0, device=device)

                val_loss_non_interaction = compute_non_interaction_auxiliary_loss(
                    val_class_out,
                    val_labels_combined,
                    non_interaction_criterion,
                    sample_weights=val_confidence_weights
                )
                val_loss_margin = compute_class_margin_loss(val_class_out, val_labels_combined)

                val_loss_synergy_vs_antagonism, val_loss_synergy_vs_noninteraction = compute_synergy_pairwise_penalty(
                    val_class_out, val_labels_combined
                )

                val_loss = (
                    val_loss_class
                    + float(config.get("antagonism_aux_weight", 0.06)) * val_loss_minority
                    + float(config.get("interaction_aux_weight", 0.12)) * val_interaction_loss
                    + float(config.get("non_interaction_aux_weight", 0.05)) * val_loss_non_interaction
                    + float(config.get("margin_loss_weight", 0.03)) * val_loss_margin
                    + float(config.get("synergy_vs_antagonism_penalty_weight", 0.10)) * val_loss_synergy_vs_antagonism
                    + float(config.get("synergy_vs_noninteraction_penalty_weight", 0.04)) * val_loss_synergy_vs_noninteraction
                )

                val_true = val_labels_combined.detach().cpu().numpy()

                if config.get("enable_validation_logit_calibration", True):
                    best_bias_np, val_metrics, val_class_accuracies, val_preds, val_probs, selection_score = search_optimal_class_logit_bias(
                        val_class_out, val_labels_combined, epoch_idx=epoch
                    )
                    best_bias_tensor_epoch = torch.tensor(best_bias_np, dtype=torch.float32, device=device)
                else:
                    val_preds = val_class_out.argmax(dim=1).detach().cpu().numpy()
                    val_probs = F.softmax(val_class_out, dim=1).detach().cpu().numpy()
                    val_metrics = compute_metrics(val_true, val_preds, val_probs)
                    val_class_accuracies = compute_per_class_accuracies(val_true, val_preds)
                    best_bias_tensor_epoch = torch.zeros(3, dtype=torch.float32, device=device)
                    selection_score = compute_selection_score(val_metrics, val_class_accuracies)

                val_ci = compute_combination_index(val_true, val_preds)
                val_stats = perform_statistical_tests(val_true, val_preds)

                present_class_accuracies = list(val_class_accuracies.values())
                balanced_accuracy = float(np.mean(present_class_accuracies)) if present_class_accuracies else 0.0
                geo_mean_acc = float(
                    np.exp(np.mean(np.log(np.array(present_class_accuracies) + 1e-5))) - 1e-5
                ) if present_class_accuracies else 0.0
                val_metrics["balanced_acc"] = balanced_accuracy
                val_metrics["geo_mean_acc"] = geo_mean_acc
                val_f1_macro = float(val_metrics.get("f1_macro", 0.0))

            except Exception as e:
                print(f"Validation error: {e}")
                val_loss = torch.tensor(float("inf"), device=device)
                val_f1_macro = 0.0
                val_metrics = {
                    "accuracy": 0.0,
                    "f1_score": 0.0,
                    "f1_macro": 0.0,
                    "precision": 0.0,
                    "recall": 0.0,
                    "roc_auc": 0.5
                }
                val_ci = float("inf")
                val_stats = {"p_value": 1.0}
                val_class_accuracies = {}
                balanced_accuracy = 0.0
                geo_mean_acc = 0.0
                selection_score = -float("inf")
                best_bias_tensor_epoch = torch.zeros(3, dtype=torch.float32, device=device)

        if ema_backup_state is not None:
            restore_model_weights(model, ema_backup_state)

        train_loss_avg = float(np.mean(train_losses)) if len(train_losses) > 0 else 0.0
        print(
            f"Fold {fold_id}, Epoch {epoch+1}/{config['num_epochs']} | "
            f"NegFrac: {negative_fraction:.2f} | "
            f"Train Loss: {train_loss_avg:.4f}, Val Loss: {val_loss.item():.4f} | "
            f"Accuracy: {val_metrics.get('accuracy', 0):.4f}, F1(weighted): {val_metrics.get('f1_score', 0):.4f} | "
            f"Precision: {val_metrics.get('precision', 0):.4f}, Recall: {val_metrics.get('recall', 0):.4f} | "
            f"ROC AUC: {val_metrics.get('roc_auc', 0):.4f}, CI: {val_ci:.4f} | "
            f"F1 Macro: {val_metrics.get('f1_macro', 0):.4f}, p-value: {val_stats.get('p_value', np.nan):.4e}"
        )

        smooth_beta = float(config.get("early_stopping_score_smoothing", 0.60))
        if smoothed_selection_score is None:
            smoothed_selection_score = float(selection_score)
        else:
            smoothed_selection_score = (
                smooth_beta * float(smoothed_selection_score)
                + (1.0 - smooth_beta) * float(selection_score)
            )

        if isinstance(scheduler, ReduceLROnPlateau):
            scheduler.step(smoothed_selection_score)
        else:
            scheduler.step()

        if val_class_accuracies:
            accuracy_str = " | ".join([f"{cls}: {acc:.4f}" for cls, acc in val_class_accuracies.items()])
            print(f"Per-class accuracy: {accuracy_str}")
            print(
                f"Balanced accuracy: {balanced_accuracy:.4f}, Geometric mean: {geo_mean_acc:.4f}, "
                f"Selection score: {selection_score:.4f}, Smoothed selection: {smoothed_selection_score:.4f}, "
                f"Bias: {best_bias_tensor_epoch.detach().cpu().numpy().round(3).tolist()}"
            )

        min_class_threshold = float(config.get("min_validation_class_accuracy", 0.05))
        warmup_epochs = int(config.get("model_selection_warmup_epochs", 5))
        synergy_floor = float(config.get("selection_min_synergy_accuracy", 0.80))
        antagonism_floor = float(config.get("selection_min_antagonism_accuracy", 0.62))
        non_interaction_floor = get_dynamic_non_interaction_selection_floor(epoch)

        current_synergy_acc = float(val_class_accuracies.get("synergy", 0.0))
        current_antagonism_acc = float(val_class_accuracies.get("antagonism", 0.0))
        current_non_interaction_acc = float(val_class_accuracies.get("non-interaction", 0.0))
        current_positive_acc = float(np.mean([
            current_synergy_acc,
            current_antagonism_acc
        ]))
        min_positive_acc = float(config.get("selection_min_positive_accuracy", 0.0))

        strict_confirmed_floor = (
            current_synergy_acc >= max(min_class_threshold, synergy_floor)
            and current_antagonism_acc >= max(min_class_threshold, antagonism_floor)
            and current_non_interaction_acc >= max(min_class_threshold, non_interaction_floor)
        )

        replacement_confirmed_floor = (
            current_positive_acc >= min_positive_acc
            and current_synergy_acc >= min_class_threshold
            and current_antagonism_acc >= min_class_threshold
            and current_non_interaction_acc >= max(min_class_threshold, non_interaction_floor)
        )

        meets_confirmed_checkpoint_floor = (
            strict_confirmed_floor
            if confirmed_epoch == 0
            else replacement_confirmed_floor
        )

        has_failed_class = (
            (epoch + 1) > warmup_epochs
            and not meets_confirmed_checkpoint_floor
        )

        improves_selection = selection_score > (best_selection_score + 1e-4)
        comparable_selection = selection_score >= (best_selection_score - 1e-4)
        better_loss_tiebreak = val_loss.item() < (best_val_loss - 1e-4)

        checkpoint_kind = None
        is_better_model = False
        promoted_to_confirmed = False

        if meets_confirmed_checkpoint_floor:
            checkpoint_kind = "confirmed"
            if confirmed_epoch == 0:
                                                                                 
                                                                               
                is_better_model = True
                promoted_to_confirmed = True
            else:
                improves_confirmed_selection = selection_score > (confirmed_selection_score + 1e-4)
                comparable_confirmed_selection = selection_score >= (confirmed_selection_score - 1e-4)
                better_confirmed_loss_tiebreak = val_loss.item() < (confirmed_val_loss - 1e-4)

                is_better_model = (
                    improves_confirmed_selection
                    or (comparable_confirmed_selection and better_confirmed_loss_tiebreak)
                )
        elif confirmed_epoch == 0:
            checkpoint_kind = "provisional"
            provisional_min_positive_acc = float(
                config.get("provisional_selection_min_positive_accuracy", 0.0)
            )
            provisional_ok = current_positive_acc >= provisional_min_positive_acc
            is_better_model = provisional_ok and (
                best_epoch == 0
                or improves_selection
                or (comparable_selection and better_loss_tiebreak)
            )

        if is_better_model and checkpoint_kind is not None:
            best_val_loss = float(val_loss.item())
            best_val_f1_macro = float(val_f1_macro)
            best_balanced_accuracy = float(balanced_accuracy)
            best_positive_acc = float(current_positive_acc)
            best_synergy_acc = float(current_synergy_acc)
            best_antagonism_acc = float(current_antagonism_acc)
            best_non_interaction_acc = float(current_non_interaction_acc)
            best_selection_score = float(selection_score)
            best_class_accuracies = dict(val_class_accuracies)
            best_logit_bias = best_bias_tensor_epoch.detach().clone()
            best_epoch = epoch + 1
            best_checkpoint_status = checkpoint_kind

            if checkpoint_kind == "confirmed":
                confirmed_epoch = epoch + 1
                confirmed_val_loss = float(val_loss.item())
                confirmed_selection_score = float(selection_score)
                confirmed_positive_acc = float(current_positive_acc)
                confirmed_synergy_acc = float(current_synergy_acc)
                confirmed_antagonism_acc = float(current_antagonism_acc)
                confirmed_non_interaction_acc = float(current_non_interaction_acc)
                best_model_path = confirmed_checkpoint_path
            else:
                best_model_path = provisional_checkpoint_path

            previous_bias = model.class_logit_bias.detach().clone()
            with torch.no_grad():
                model.class_logit_bias.copy_(best_logit_bias)
            torch.save(model.state_dict(), best_model_path)
            with torch.no_grad():
                model.class_logit_bias.copy_(previous_bias)

            print(
                f"► New {checkpoint_kind} best model saved (current: val_loss={val_loss.item():.4f}, "
                f"f1_macro={val_f1_macro:.4f}, balanced_acc={balanced_accuracy:.4f}, "
                f"positive_acc={current_positive_acc:.4f}, selection={selection_score:.4f}, "
                f"smoothed_selection={smoothed_selection_score:.4f})"
            )
            if checkpoint_kind == "provisional":
                print("   ↳ Provisional checkpoint only; waiting for the first balanced 3-class checkpoint.")
            elif promoted_to_confirmed:
                print("   ↳ First balanced 3-class checkpoint locked in; future confirmed replacements will be ranked by selection score.")

        min_epochs_before_stop = int(config.get("early_stopping_min_epochs", 20))
        min_delta = float(config.get("early_stopping_min_delta", 0.002))
        if smoothed_selection_score > (best_early_stop_score + min_delta):
            best_early_stop_score = float(smoothed_selection_score)
            epochs_no_improve = 0
        elif (epoch + 1) >= min_epochs_before_stop:
            epochs_no_improve += 1

        if has_failed_class and confirmed_epoch == 0:
            print("⚠ Validation is still below the balanced checkpoint floor; only provisional checkpointing is allowed so far.")
        elif has_failed_class:
            print("⚠ Validation is below the confirmed-checkpoint floor this epoch; confirmed checkpoint not updated")

        if epochs_no_improve >= config["patience"]:
            print(
                f"Early stopping triggered after {epoch+1} epochs "
                f"(no smoothed-selection improvement for {config['patience']} epochs)"
            )
            break

    if confirmed_epoch > 0 and os.path.exists(confirmed_checkpoint_path):
        best_model_path = confirmed_checkpoint_path
        if best_checkpoint_status == "none":
            best_checkpoint_status = "confirmed"
    elif best_epoch > 0 and os.path.exists(provisional_checkpoint_path):
        best_model_path = provisional_checkpoint_path
        if best_checkpoint_status == "none":
            best_checkpoint_status = "provisional"
    else:
        best_model_path = checkpoint_path
        best_checkpoint_status = "fallback"
        if ema_state is not None:
            fallback_backup = swap_in_ema_weights(model, ema_state)
            torch.save(model.state_dict(), best_model_path)
            restore_model_weights(model, fallback_backup)
        else:
            torch.save(model.state_dict(), best_model_path)

    selected_best_model_path = best_model_path
    canonical_best_model_path = checkpoint_path

    if os.path.exists(selected_best_model_path):
        try:
            checkpoint_state = torch.load(selected_best_model_path, map_location=device, weights_only=True)
        except TypeError:
            checkpoint_state = torch.load(selected_best_model_path, map_location=device)
        model.load_state_dict(checkpoint_state)

        if canonical_best_model_path != selected_best_model_path:
            torch.save(checkpoint_state, canonical_best_model_path)
    else:
        raise FileNotFoundError(f"Best checkpoint was not found after training fold {fold_id}: {selected_best_model_path}")

    best_model_path = canonical_best_model_path

    print(
        f"Best {best_checkpoint_status} model achieved val_loss={best_val_loss:.4f}, "
        f"f1_macro={best_val_f1_macro:.4f}, balanced_acc={best_balanced_accuracy:.4f}, "
        f"positive_acc={best_positive_acc:.4f}, selection={best_selection_score:.4f}, "
        f"class_accs={best_class_accuracies} at epoch {best_epoch}"
    )
    return {
        "best_val_loss": float(best_val_loss),
        "best_val_f1_macro": float(best_val_f1_macro),
        "best_balanced_accuracy": float(best_balanced_accuracy),
        "best_positive_acc": float(best_positive_acc),
        "best_selection_score": float(best_selection_score),
        "best_epoch": int(best_epoch),
        "best_class_accuracies": dict(best_class_accuracies),
        "best_model_path": best_model_path,
        "best_checkpoint_status": best_checkpoint_status
    }


