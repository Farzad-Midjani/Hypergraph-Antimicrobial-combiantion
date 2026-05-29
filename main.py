from __future__ import annotations

import os
from collections import Counter

import numpy as np
import pandas as pd
import torch

from config import config
from data_processing import (
    classify_edge_pair_type,
    load_and_preprocess_data,
    load_peptide_smiles_set,
    show_graph_info,
    synergy_score_to_label,
)
from evaluation import compute_pair_type_performance, evaluate_model_three_class
from inference import predict_top_synergistic_for_all_bacteria
from model import DrugCombinationModel, instantiate_model
from sampling import (
    _resolve_observed_edge_groups,
    build_fold_dataset_with_negatives,
    build_heldout_test_dataset_with_negatives,
    iter_grouped_cv_splits,
    stratified_group_holdout_split,
)
from training import train_model
from utils import compute_class_weights, reset_weights, set_seed

def main():
    """
    Main script execution for training and evaluating the drug combination model.
    """
    print("\n" + "="*50)
    print("GCN-BASED DRUG COMBINATION SYNERGY PREDICTION MODEL")
    print("WITH HARD RELATION-PRESERVING NEGATIVE SAMPLING")
    print("(THREE-CLASS TRAINING, THREE-CLASS HELD-OUT TEST EVALUATION)")
    print("="*50 + "\n")
    
    print("Configuration Updates Applied:")
    print(f"- Training Classes: 3 (Synergy, Antagonism, Non-interaction = verified Indifferent + synthetic negatives)")
    print(f"- Evaluation Classes: 3 (Synergy, Antagonism, Non-interaction)")
    print(f"- Negative Sampling Strategy: {config['negative_sampling_strategy']}")
    print(f"- Negative Sampling Ratio: {config['negative_sampling_ratio']}")
    print(f"- Topology Distance Threshold (used only for topology_aware strategy): {config['topology_distance_threshold']}")
    print("\n")
    
    set_seed(config["seed"])
    
                                                                                 
    filepath = config["data_filepath"]
    (node_to_id,
     node_features,
     all_3node_edges_real,
     edge_scores_tensor_real,
     node_labels_tensor,
     bacteria_set,
     smiles_to_name,
     drug_indices,
     bacteria_indices,
     existing_edges_set) = load_and_preprocess_data(filepath, generate_negative_samples=False)

    peptide_smiles_set = load_peptide_smiles_set(config["peptide_smiles_filepath"])
    id_to_node = {idx: node for node, idx in node_to_id.items()}

                                                        
    print("\n===== Initial Data (Observed Samples Only) =====")
    show_graph_info(node_to_id, all_3node_edges_real, edge_scores_tensor_real, bacteria_set)

                                                      
    base_labels_real = [synergy_score_to_label(s.item()) for s in edge_scores_tensor_real]
    base_labels_real = torch.tensor(base_labels_real, dtype=torch.long, device=config["device"])

                                         
    observed_indices = np.arange(len(all_3node_edges_real))
    observed_labels = base_labels_real.cpu().numpy()
                                                                                 
    observed_groups = _resolve_observed_edge_groups(all_3node_edges_real)
    print(f"\nObserved split strategy: drug-pair grouped hold-out")
    print(f"Unique observed drug pairs: {len(np.unique(observed_groups))}")

    train_val_indices, test_indices, train_val_labels, test_labels = stratified_group_holdout_split(
        observed_indices,
        observed_labels,
        observed_groups,
        test_fraction=float(config.get("observed_test_fraction", 0.20)),
        random_state=config["seed"],
    )

    print(f"\nObserved samples split:")
    print(f"Train/Val set: {len(train_val_indices)} edges, Test set: {len(test_indices)} edges")
    print(
        f"Disjoint drug-pair groups -> Train/Val: {len(np.unique(observed_groups[train_val_indices]))}, "
        f"Test: {len(np.unique(observed_groups[test_indices]))}"
    )

                                                       
    print("\n===== Preparing Held-Out Test Set =====")

    test_negative_ratio = config.get("test_negative_sampling_ratio", None)
    if test_negative_ratio is None:
        test_negative_ratio = config["negative_sampling_ratio"]

    (
        all_3node_edges_with_negatives,
        base_labels_with_negatives,
        test_indices_with_negatives,
        test_labels_with_negatives,
        test_negative_edges,
    ) = build_heldout_test_dataset_with_negatives(
        positive_edges=all_3node_edges_real,
        positive_labels=base_labels_real,
        test_positive_indices=test_indices,
        node_features=node_features,
        drug_indices=drug_indices,
        bacteria_indices=bacteria_indices,
        occupied_positive_edges=existing_edges_set,
        negative_ratio=test_negative_ratio,
        negative_strategy=config["negative_sampling_strategy"],
    )

    num_test_synergy = int(np.sum(test_labels == 0))
    num_test_antagonism = int(np.sum(test_labels == 1))
    num_test_verified_non_interaction = int(np.sum(test_labels == 2))
    num_test_observed = int(len(test_indices))

    print(f"Held-out observed test samples: {num_test_observed}")
    print(f"- Synergy: {num_test_synergy}")
    print(f"- Antagonism: {num_test_antagonism}")
    print(f"- Verified Non-interaction: {num_test_verified_non_interaction}")
    print(f"- Synthetic Non-interaction: {len(test_negative_edges)}")

    observed_test_pair_types = [
        classify_edge_pair_type(all_3node_edges_real[idx], id_to_node, peptide_smiles_set)
        for idx in test_indices
    ]
    full_test_pair_types = [
        classify_edge_pair_type(all_3node_edges_with_negatives[idx], id_to_node, peptide_smiles_set)
        for idx in test_indices_with_negatives
    ]

    print("\nHeld-out test composition by pair type:")
    for pair_type, count in Counter(observed_test_pair_types).most_common():
        print(f"- Observed {pair_type}: {count}")
    for pair_type, count in Counter(full_test_pair_types).most_common():
        print(f"- Observed + synthetic negatives {pair_type}: {count}")

                                                          
    print("\nModel type: single GCN-HGNN model")

                                                                        
                                                               
    train_val_groups = observed_groups[train_val_indices]
    fold_splits = list(iter_grouped_cv_splits(
        train_val_indices,
        train_val_labels,
        train_val_groups,
        n_splits=config["k_folds"],
        random_state=config["seed"],
    ))
    if len(fold_splits) < 2:
        raise ValueError("Grouped cross-validation requires at least two folds")
    fold_metrics = []
    best_model_paths = []
    effective_fold_count = len(fold_splits)
    for fold_id, (sub_train_positive_indices, sub_val_positive_indices) in enumerate(fold_splits, 1):
        print(f"\n{'='*20} Fold {fold_id}/{effective_fold_count} {'='*20}")

        (
            fold_all_edges,
            fold_base_labels,
            sub_train_indices,
            sub_val_indices,
            fold_stats,
        ) = build_fold_dataset_with_negatives(
            positive_edges=all_3node_edges_real,
            positive_labels=base_labels_real,
            train_positive_indices=sub_train_positive_indices,
            val_positive_indices=sub_val_positive_indices,
            node_features=node_features,
            drug_indices=drug_indices,
            bacteria_indices=bacteria_indices,
            occupied_positive_edges=existing_edges_set,
            negative_ratio=config["negative_sampling_ratio"],
            negative_strategy=config["negative_sampling_strategy"],
        )

        fold_train_labels = fold_base_labels[sub_train_indices].detach().cpu().numpy()
        fold_class_weights = compute_class_weights(fold_train_labels, num_classes=3)

        print(f"Training samples: {len(sub_train_indices)}")
        print(
            f"  Real observed={fold_stats['train_real_observed']} | "
            f"Synthetic negatives={fold_stats['train_synthetic_negative']}"
        )
        print(f"Validation samples: {len(sub_val_indices)}")
        print(
            f"  Real observed={fold_stats['val_real_observed']} | "
            f"Synthetic negatives={fold_stats['val_synthetic_negative']}"
        )
        print(f"Fold class weights: {fold_class_weights.numpy()}")

        model, optimizer, scheduler = instantiate_model(
            node_features,
            model_variant=config.get("base_model_variant", "standard")
        )
        model.apply(reset_weights)

        fold_model_path = os.path.join(config["best_model_dir"], f"best_model_fold{fold_id}.pt")

        training_summary = train_model(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            all_3node_edges=fold_all_edges,
            base_labels=fold_base_labels,
            node_features=node_features,
            train_edge_indices=sub_train_indices,
            val_edge_indices=sub_val_indices,
            drug_indices=drug_indices,
            bacteria_indices=bacteria_indices,
            class_weights=fold_class_weights,
            fold_id=fold_id,
            checkpoint_path=fold_model_path
        )

        fold_metrics.append(float(training_summary.get("best_selection_score", training_summary.get("best_val_f1_macro", 0.0))))

        actual_model_path = training_summary.get("best_model_path", fold_model_path)
        if not os.path.exists(actual_model_path):
            raise FileNotFoundError(f"Expected trained checkpoint for fold {fold_id}, but it was not found: {actual_model_path}")
        best_model_paths.append(actual_model_path)
                                                                     
    best_fold = np.argmax(fold_metrics) + 1
    best_model_path = best_model_paths[best_fold - 1]
    print(f"\nBest model from fold {best_fold} (validation selection score: {fold_metrics[best_fold-1]:.4f})")

                     
    best_model = DrugCombinationModel(
        in_channels=node_features.size(1),
        hidden_channels=config["hidden_channels"],
        num_output_edge=3,                                 
        diffusion_steps=config["diffusion_steps"],
        dropout=config["dropout"],
        variant=config.get("base_model_variant", "standard")
    ).to(config["device"])

    if not os.path.exists(best_model_path):
        raise FileNotFoundError(f"Selected best model checkpoint does not exist: {best_model_path}")

    try:
        best_checkpoint_state = torch.load(best_model_path, map_location=config["device"], weights_only=True)
    except TypeError:
        best_checkpoint_state = torch.load(best_model_path, map_location=config["device"])
    best_model.load_state_dict(best_checkpoint_state)

                                  
    best_model.eval()
    
                                                               
    print("\n" + "="*20 + " FINAL EVALUATION ON TEST SET " + "="*20)
    print("Note: Evaluating on held-out Synergy, Antagonism, and Non-interaction samples")
    print("Note: Evaluation adjacency is built only from positive training edges to avoid test leakage")
    
    eval_class_weights = compute_class_weights(test_labels_with_negatives, num_classes=3)
    print("\nEvaluation Class Weights (3 classes):", eval_class_weights.numpy())

    eval_support_edges = [all_3node_edges_real[i] for i in train_val_indices]
    
    test_results = evaluate_model_three_class(
        model=best_model,
        all_3node_edges=all_3node_edges_with_negatives,
        base_labels=base_labels_with_negatives,
        node_features=node_features,
        test_edge_indices=test_indices_with_negatives,
        support_edges=eval_support_edges,
        class_weights=eval_class_weights
    )
    
                          
    print("\nTest Results (Held-Out Three-Class Evaluation):")
    for metric, value in test_results.items():
        if metric not in ["confusion_matrix", "predictions", "true_labels", "probabilities", "uncertainty", "per_class_metrics", "class_report", "pair_type_metrics"]:
            if metric == "p_value":
                print(f"  - {metric}: {value:.4e}")
            else:
                if hasattr(value, 'shape'):
                    print(f"  - {metric}: {value}")
                else:
                    print(f"  - {metric}: {value:.4f}")
    
                               
    print("\nPer-Class Performance:")
    per_class = test_results.get("per_class_metrics", {})
    for cls_name, metrics in per_class.items():
        print(f"  {cls_name.capitalize()} (n={metrics['samples']}): Accuracy = {metrics['accuracy']:.4f}")
    
    class_names = ["Synergy", "Antagonism", "Non-interaction"]

    if test_results.get("confusion_matrix") is not None:
        conf_matrix = test_results["confusion_matrix"]
        print("\nConfusion Matrix (Three Classes):")
        print(" " * 20 + "Predicted")
        print(" " * 14 + "  ".join(f"{name:>15}" for name in class_names))
        for row_name, row in zip(class_names, conf_matrix):
            print(f"True {row_name:<12}", end="")
            print("  ".join(f"{val:15d}" for val in row))

    pair_type_metrics = compute_pair_type_performance(
        y_true=test_results["true_labels"],
        y_pred=test_results["predictions"],
        y_prob=test_results["probabilities"],
        pair_types=full_test_pair_types
    )
    test_results["pair_type_metrics"] = pair_type_metrics

    if pair_type_metrics:
        print("\nHeld-Out Test Performance by Interaction Pair Type:")
        pair_type_rows = []
        for pair_type in ["AMP-Antibiotic", "AMP-AMP", "Antibiotic-Antibiotic"]:
            if pair_type not in pair_type_metrics:
                continue

            metrics = pair_type_metrics[pair_type]
            class_dist = metrics["true_class_distribution"]
            pair_type_rows.append({
                "pair_type": pair_type,
                "samples": metrics["samples"],
                "accuracy": round(metrics["accuracy"], 4),
                "f1_weighted": round(metrics["f1_score"], 4),
                "f1_macro": round(metrics["f1_macro"], 4),
                "precision": round(metrics["precision"], 4),
                "recall": round(metrics["recall"], 4),
                "roc_auc": round(metrics["roc_auc"], 4),
                "synergy_n": class_dist["synergy"],
                "antagonism_n": class_dist["antagonism"],
                "non_interaction_n": class_dist["non-interaction"],
            })

        pair_type_summary_df = pd.DataFrame(pair_type_rows)
        if not pair_type_summary_df.empty:
            print(pair_type_summary_df.to_string(index=False))

        for pair_type in ["AMP-Antibiotic", "AMP-AMP", "Antibiotic-Antibiotic"]:
            if pair_type not in pair_type_metrics:
                continue

            metrics = pair_type_metrics[pair_type]
            print(f"\n{pair_type} subset (n={metrics['samples']}):")
            print(
                "  True class counts -> "
                f"Synergy: {metrics['true_class_distribution']['synergy']}, "
                f"Antagonism: {metrics['true_class_distribution']['antagonism']}, "
                f"Non-interaction: {metrics['true_class_distribution']['non-interaction']}"
            )
            print(
                "  Per-class accuracy -> "
                f"Synergy: {metrics['per_class_accuracy']['synergy']:.4f}, "
                f"Antagonism: {metrics['per_class_accuracy']['antagonism']:.4f}, "
                f"Non-interaction: {metrics['per_class_accuracy']['non-interaction']:.4f}"
            )

            if metrics.get("confusion_matrix") is not None:
                print("  Confusion Matrix:")
                subset_conf = metrics["confusion_matrix"]
                print(" " * 22 + "Predicted")
                print(" " * 16 + "  ".join(f"{name:>15}" for name in class_names))
                for row_name, row in zip(class_names, subset_conf):
                    print(f"  True {row_name:<10}", end="")
                    print("  ".join(f"{val:15d}" for val in row))

                                                                     
    print("\n" + "="*50)
    print("GCN-BASED DRUG COMBINATION MODEL EXECUTION COMPLETE")
    print("Training: 3 classes (with negative sampling)")
    print("Evaluation: 3 classes (held-out positives + held-out negatives)")
    print("="*50 + "\n")
    
                                               
    print("\n" + "="*20 + " SYNERGY PREDICTIONS " + "="*20)
    
                                                                               
                                                         
    all_drug_smiles = sorted([node for node in node_to_id.keys() if node not in bacteria_set])
    prediction_support_edges = all_3node_edges_real.copy()

    print(f"Preparing bacteria-specific candidate pools from {len(all_drug_smiles)} drugs")
    print(f"Using {len(prediction_support_edges)} observed positive edges as the inference support graph")

                              
    predictions_file = os.path.join(os.path.dirname(config["data_filepath"]), 'predicted_synergies_GCN.xlsx')
    top_synergies = predict_top_synergistic_for_all_bacteria(
        model=best_model,
        bacteria_set=bacteria_set,
        candidate_drug_pairs=None,
        node_to_id=node_to_id,
        node_features=node_features,
        top_k=5,
        filename=predictions_file,
        all_drug_smiles=all_drug_smiles,
        support_edges=prediction_support_edges,
    )

    print(f"\nPredicted top synergistic combinations saved to: {predictions_file}")
    print(f"Total predictions: {len(top_synergies)}")
