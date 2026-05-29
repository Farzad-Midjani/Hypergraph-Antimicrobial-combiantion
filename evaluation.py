from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import chi2_contingency, fisher_exact
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize

from config import config
from data_processing import construct_dynamic_adjacency_matrix
from utils import get_dynamic_non_interaction_selection_floor

def compute_pair_type_performance(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    pair_types: List[str]
) -> Dict[str, Dict[str, Any]]:
    """
    Compute held-out test metrics for each interaction pair type.
    """
    pair_types = np.array(pair_types)
    class_name_map = {
        0: "synergy",
        1: "antagonism",
        2: "non-interaction",
    }
    ordered_pair_types = ["AMP-Antibiotic", "AMP-AMP", "Antibiotic-Antibiotic"]

    results = {}
    for pair_type in ordered_pair_types:
        mask = pair_types == pair_type
        if not np.any(mask):
            continue

        subset_true = y_true[mask]
        subset_pred = y_pred[mask]
        subset_prob = y_prob[mask]
        subset_metrics = compute_metrics(subset_true, subset_pred, subset_prob)
        subset_per_class = compute_per_class_accuracies(subset_true, subset_pred)

        results[pair_type] = {
            "samples": int(np.sum(mask)),
            "accuracy": float(subset_metrics.get("accuracy", 0.0)),
            "f1_score": float(subset_metrics.get("f1_score", 0.0)),
            "f1_macro": float(subset_metrics.get("f1_macro", 0.0)),
            "precision": float(subset_metrics.get("precision", 0.0)),
            "recall": float(subset_metrics.get("recall", 0.0)),
            "roc_auc": float(subset_metrics.get("roc_auc", 0.0)),
            "confusion_matrix": subset_metrics.get("confusion_matrix", None),
            "class_report": subset_metrics.get("class_report", None),
            "per_class_accuracy": subset_per_class,
            "true_class_distribution": {
                class_name_map[cls_idx]: int(np.sum(subset_true == cls_idx))
                for cls_idx in range(3)
            },
            "predicted_class_distribution": {
                class_name_map[cls_idx]: int(np.sum(subset_pred == cls_idx))
                for cls_idx in range(3)
            },
        }

    return results


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray
) -> Dict[str, Any]:
                                                                  
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'f1_score': f1_score(y_true, y_pred, average='weighted', zero_division=0),
        'precision': precision_score(y_true, y_pred, average='weighted', zero_division=0),
        'recall': recall_score(y_true, y_pred, average='weighted', zero_division=0)
    }
    
                                                     
    metrics['f1_macro'] = f1_score(y_true, y_pred, average='macro', zero_division=0)
    
                                                      
    unique_classes = np.unique(y_true)
    if len(unique_classes) > 1:
        try:
                                                 
            y_true_binarized = label_binarize(y_true, classes=list(range(3)))
                                                               
            valid_classes = [i for i in range(3) if i in unique_classes]
            y_true_binarized = y_true_binarized[:, valid_classes]
            y_prob_valid = y_prob[:, valid_classes]
            
            if y_true_binarized.shape[1] > 1:
                metrics['roc_auc'] = roc_auc_score(y_true_binarized, y_prob_valid, average='macro')
            else:
                metrics['roc_auc'] = 0.5
        except ValueError:
            metrics['roc_auc'] = 0.5                              
    else:
                                                    
        metrics['roc_auc'] = 0.5                              
    
                                                                    
    try:
        conf_matrix = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
        metrics['confusion_matrix'] = conf_matrix
    except ValueError:
                                                                          
        metrics['confusion_matrix'] = None

                                                      
    try:
        class_report = classification_report(y_true, y_pred, labels=[0, 1, 2], output_dict=True, zero_division=0)
        metrics['class_report'] = class_report
    except ValueError:
        metrics['class_report'] = None
    
    return metrics


def compute_per_class_accuracies(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Optional[List[str]] = None
) -> Dict[str, float]:
    """
    Compute per-class accuracies for the three-class setup.
    """
    if class_names is None:
        class_names = ["synergy", "antagonism", "non-interaction"]

    accuracies = {}
    for cls_idx, cls_name in enumerate(class_names):
        cls_mask = (y_true == cls_idx)
        if np.sum(cls_mask) > 0:
            accuracies[cls_name] = float(np.mean(y_pred[cls_mask] == y_true[cls_mask]))
        else:
            accuracies[cls_name] = 0.0
    return accuracies


def compute_selection_score(
    metrics: Dict[str, Any],
    class_accuracies: Dict[str, float]
) -> float:

    synergy_acc = float(class_accuracies.get("synergy", 0.0))
    antagonism_acc = float(class_accuracies.get("antagonism", 0.0))
    non_interaction_acc = float(class_accuracies.get("non-interaction", 0.0))

    per_class_values = [synergy_acc, antagonism_acc, non_interaction_acc]
    min_class_acc = float(min(per_class_values)) if per_class_values else 0.0
    positive_acc = float((synergy_acc + antagonism_acc) / 2.0)

    score_weights = config.get("selection_score_weights", {})
    score = (
        float(score_weights.get("f1_macro", 0.28)) * float(metrics.get("f1_macro", 0.0))
        + float(score_weights.get("balanced_acc", 0.20)) * float(metrics.get("balanced_acc", 0.0))
        + float(score_weights.get("min_class_acc", 0.12)) * min_class_acc
        + float(score_weights.get("positive_acc", 0.20)) * positive_acc
        + float(score_weights.get("synergy_acc", 0.15)) * synergy_acc
        + float(score_weights.get("antagonism_acc", 0.05)) * antagonism_acc
        + float(score_weights.get("non_interaction_acc", 0.00)) * non_interaction_acc
    )                                                                              
                                                                                                                                
    allowed_gap = float(config.get("selection_max_non_interaction_minus_synergy", 0.10))
    if non_interaction_acc > synergy_acc + allowed_gap:
        score -= float(config.get("selection_gap_penalty_weight", 0.35)) * (non_interaction_acc - synergy_acc - allowed_gap)

    return float(score)


def search_optimal_class_logit_bias(
    logits: torch.Tensor,
    labels: torch.Tensor,
    epoch_idx: Optional[int] = None
) -> Tuple[np.ndarray, Dict[str, Any], Dict[str, float], np.ndarray, np.ndarray, float]:
    """
    Search a lightweight validation-time logit bias for all three classes.
    """
    logits_np = logits.detach().cpu().numpy()
    labels_np = labels.detach().cpu().numpy()

    class0_bias_values = config.get("calibration_class0_bias_values", [0.0])
    class1_bias_values = config.get("calibration_class1_bias_values", [0.0])
    class2_bias_values = config.get("calibration_class2_bias_values", [0.0])

    best_bias = np.zeros(3, dtype=np.float32)
    best_metrics = None
    best_class_accuracies = None
    best_preds = None
    best_probs = None
    best_score = -float("inf")

    for class0_bias in class0_bias_values:
        for class1_bias in class1_bias_values:
            for class2_bias in class2_bias_values:
                bias = np.array([class0_bias, class1_bias, class2_bias], dtype=np.float32)
                biased_logits = logits_np + bias.reshape(1, -1)

                exp_logits = np.exp(biased_logits - np.max(biased_logits, axis=1, keepdims=True))
                probs = exp_logits / np.clip(exp_logits.sum(axis=1, keepdims=True), 1e-8, None)
                preds = np.argmax(biased_logits, axis=1)

                metrics = compute_metrics(labels_np, preds, probs)
                class_accuracies = compute_per_class_accuracies(labels_np, preds)

                per_class_values = list(class_accuracies.values())
                metrics["balanced_acc"] = float(np.mean(per_class_values)) if per_class_values else 0.0
                metrics["geo_mean_acc"] = float(np.exp(np.mean(np.log(np.array(per_class_values) + 1e-5))) - 1e-5) if per_class_values else 0.0

                synergy_acc = float(class_accuracies.get("synergy", 0.0))
                antagonism_acc = float(class_accuracies.get("antagonism", 0.0))
                non_interaction_acc = float(class_accuracies.get("non-interaction", 0.0))

                dynamic_non_interaction_floor = get_dynamic_non_interaction_selection_floor(epoch_idx)

                if synergy_acc < float(config.get("selection_min_synergy_accuracy", 0.0)):
                    continue
                if antagonism_acc < float(config.get("selection_min_antagonism_accuracy", 0.0)):
                    continue
                if non_interaction_acc < dynamic_non_interaction_floor:
                    continue

                score = compute_selection_score(metrics, class_accuracies)

                if score > best_score + 1e-8:
                    best_score = score
                    best_bias = bias
                    best_metrics = metrics
                    best_class_accuracies = class_accuracies
                    best_preds = preds
                    best_probs = probs

    if best_metrics is None:
        bias = np.zeros(3, dtype=np.float32)
        exp_logits = np.exp(logits_np - np.max(logits_np, axis=1, keepdims=True))
        probs = exp_logits / np.clip(exp_logits.sum(axis=1, keepdims=True), 1e-8, None)
        preds = np.argmax(logits_np, axis=1)
        metrics = compute_metrics(labels_np, preds, probs)
        class_accuracies = compute_per_class_accuracies(labels_np, preds)
        per_class_values = list(class_accuracies.values())
        metrics["balanced_acc"] = float(np.mean(per_class_values)) if per_class_values else 0.0
        metrics["geo_mean_acc"] = float(np.exp(np.mean(np.log(np.array(per_class_values) + 1e-5))) - 1e-5) if per_class_values else 0.0
        best_score = compute_selection_score(metrics, class_accuracies)
        best_bias = bias
        best_metrics = metrics
        best_class_accuracies = class_accuracies
        best_preds = preds
        best_probs = probs

    return best_bias, best_metrics, best_class_accuracies, best_preds, best_probs, float(best_score)


def compute_combination_index(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    model-specific weighted error index.
    """
                                              
    correct_synergy = np.sum((y_true == 0) & (y_pred == 0))
    total_synergy = np.sum(y_true == 0)
    
    correct_antagonism = np.sum((y_true == 1) & (y_pred == 1))
    total_antagonism = np.sum(y_true == 1)
    
    correct_noninteraction = np.sum((y_true == 2) & (y_pred == 2))
    total_noninteraction = np.sum(y_true == 2)
    
                                                         
    weights = {0: 2.0, 1: 1.5, 2: 0.5}                                                        
    weighted_errors = 0
    total_weight = 0
    
    for cls, weight in weights.items():
        total_cls = np.sum(y_true == cls)
        if total_cls > 0:
            correct_cls = np.sum((y_true == cls) & (y_pred == cls))
            error_rate = 1 - (correct_cls / total_cls)
            weighted_errors += weight * error_rate * total_cls
            total_weight += weight * total_cls
    
                                   
    ci = weighted_errors / total_weight if total_weight > 0 else 1.0
    
    return ci


def perform_statistical_tests(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Perform statistical significance tests on predictions.
    
    Args:
        y_true (np.ndarray): True labels.
        y_pred (np.ndarray): Predicted labels.

    Returns:
        Dict[str, float]: Statistical test results.
    """
                                                 
    try:
        contingency_table = pd.crosstab(y_true, y_pred)
        
                                                
        if contingency_table.shape == (2, 2):
            odds_ratio, p_value = fisher_exact(contingency_table.values)
            return {
                'test_type': 'fisher_exact',
                'odds_ratio': odds_ratio,
                'p_value': p_value
            }
        else:
                                            
            chi2, p, dof, ex = chi2_contingency(contingency_table)
            
            return {
                'test_type': 'chi2',
                'chi2': chi2,
                'p_value': p,
                'degrees_of_freedom': dof
            }
    except ValueError as e:
                                                             
        print(f"Warning in statistical test: {e}")
        return {
            'test_type': 'error',
            'p_value': 1.0,
            'error': str(e)
        }


def evaluate_model_three_class(
    model: nn.Module,
    all_3node_edges: List[List[int]],
    base_labels: torch.Tensor,
    node_features: torch.Tensor,
    test_edge_indices: np.ndarray,
    support_edges: List[List[int]],
    class_weights: torch.Tensor
) -> Dict[str, Any]:
    """
    Evaluate the model on held-out test data across all three classes.
    """
    device = config["device"]
    class_weights = class_weights.to(device=device, dtype=torch.float32)
    node_features = node_features.to(device=device, dtype=torch.float32)
    base_labels = base_labels.to(device)

    classification_criterion = nn.CrossEntropyLoss(weight=class_weights)

    model.eval()
    with torch.no_grad():
        test_edges = [all_3node_edges[i] for i in test_edge_indices]
        test_labels = torch.tensor(
            [int(base_labels[i].item()) for i in test_edge_indices],
            dtype=torch.long,
            device=device,
        )

        eval_support_edges = support_edges if len(support_edges) > 0 else test_edges
        test_adjacency = construct_dynamic_adjacency_matrix(
            len(node_features), eval_support_edges, device
        ).to(device=device, dtype=torch.float32)

        test_class_out, _, _ = model(
            node_features, test_edges, test_adjacency, support_edges=eval_support_edges
        )
        uncertainty = torch.zeros(test_class_out.size(0), 1, device=device)

        test_batch_size = test_class_out.size(0)
        if test_labels.size(0) != test_batch_size:
            if test_labels.size(0) > test_batch_size:
                test_labels = test_labels[:test_batch_size]
            else:
                test_class_out = test_class_out[:test_labels.size(0)]
                uncertainty = uncertainty[:test_labels.size(0)]
                test_batch_size = test_labels.size(0)

        test_class_out = test_class_out.to(dtype=torch.float32)
        uncertainty = uncertainty.to(dtype=torch.float32)
        test_probs_3class = F.softmax(test_class_out, dim=1).cpu().numpy()
        test_preds = test_class_out.argmax(dim=1).cpu().numpy()
        test_true = test_labels.cpu().numpy()
        test_loss = classification_criterion(test_class_out, test_labels)
        uncertainty_np = uncertainty.cpu().numpy()

        test_metrics = compute_metrics(test_true, test_preds, test_probs_3class)
        test_ci = compute_combination_index(test_true, test_preds)
        test_stats = perform_statistical_tests(test_true, test_preds)

        class_name_map = {
            0: "synergy",
            1: "antagonism",
            2: "non-interaction",
        }
        per_class_metrics = {}
        for cls_idx, cls_name in class_name_map.items():
            cls_mask = (test_true == cls_idx)
            if np.any(cls_mask):
                per_class_metrics[cls_name] = {
                    "accuracy": float(np.mean(test_preds[cls_mask] == test_true[cls_mask])),
                    "samples": int(np.sum(cls_mask)),
                }

        results = {
            "test_loss": test_loss.item(),
            "accuracy": test_metrics.get('accuracy', 0.0),
            "f1_score": test_metrics.get('f1_score', 0.0),
            "f1_macro": test_metrics.get('f1_macro', 0.0),
            "precision": test_metrics.get('precision', 0.0),
            "recall": test_metrics.get('recall', 0.0),
            "roc_auc": test_metrics.get('roc_auc', 0.0),
            "combination_index": test_ci,
            "p_value": test_stats.get('p_value', np.nan),
            "confusion_matrix": test_metrics.get('confusion_matrix', None),
            "class_report": test_metrics.get('class_report', None),
            "predictions": test_preds,
            "true_labels": test_true,
            "probabilities": test_probs_3class,
            "uncertainty": uncertainty_np,
            "per_class_metrics": per_class_metrics,
        }

    return results
