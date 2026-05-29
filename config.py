from __future__ import annotations

"""Configuration for the antimicrobial combination GCN-HGNN project."""

import os

import numpy as np
import torch

config = {
    "in_channels": 128,                                                             
    "hidden_channels": 320,                             
    "num_output_edge": 3,                                                                   
    "diffusion_steps": 3,                                                      
    "diffusion_alpha": 0.2,                                        
    "diffusion_gate_init": -1.0,                                                                   
    "adjacency_drug_drug_weight": 0.3,                                            
    "adjacency_drug_bacteria_weight": 1.0,                                              
    "adjacency_taxonomy_weight": 0.8,                                                                
    "taxonomy_temperature": 2.0,                                                                    
    "taxonomy_top_k": 12,                                                                           
    "taxonomy_similarity_threshold": 0.15,                                        
    "hypergraph_steps": 1,                                                                   
    "hypergraph_gate_init": -0.5,                                                     
    "hypergraph_dropout": 0.1,                                              
    "dropout": 0.15,                                                                              
    "learning_rate": 2e-4,                                                      
    "weight_decay": 1e-5,                                                    
    "num_epochs": 100,
    "k_folds": 5,
    "observed_test_fraction": 0.20,                                                                      
    "patience": 10,                                                                     
    "device": torch.device('cuda' if torch.cuda.is_available() else 'cpu'),

                                            
    "gradient_accumulation_steps": 1,
    "gradient_clip_val": 1.0,
    "batch_size": 64,                                                             
    "min_samples_per_class": 4,                                                       
    
                                           
    "use_dynamic_weights": False,                                                                                 
    "weight_update_frequency": 5,                               
    "weight_smoothing_factor": 0.9,                                                    
    "max_weight_ratio": 2.0,                                           
    "protect_synergy_from_inverse_reweighting": True,                                                                 
    "synergy_weight_floor": 1.05,                                                                  
    "synergy_weight_cap": 1.20,                                                                       
    "antagonism_weight_floor": 1.15,                                                               
    "antagonism_weight_cap": 1.35,
    "non_interaction_weight_floor": 1.00,                                   
    "non_interaction_weight_cap": 1.00,

                   
    "focal_loss_gamma": 0.0,                                                        
    "focal_loss_alpha": None,                                     
    "initial_task_weights": [1.0, 0.1],                                         
    "classification_loss_type": "weighted_ce",
    "label_smoothing": 0.02,
    "antagonism_aux_weight": 0.06,
    "non_interaction_aux_weight": 0.05,
    "interaction_aux_weight": 0.12,
    "negative_confidence_min_weight": 1.00,
    "negative_confidence_pair_seen_penalty": 0.00,
    "negative_confidence_db_link_penalty": 0.00,
    "negative_confidence_count_penalty": 0.00,
    "ema_decay": 0.995,
    "use_ema_for_validation": True,
    "edge_repr_noise_std": 0.0,
    "margin_loss_weight": 0.03,                                                          
    "synergy_margin": 0.20,
    "antagonism_margin": 0.10,
    "non_interaction_margin": 0.08,
    "synergy_margin_weight": 1.10,
    "antagonism_margin_weight": 1.00,
    "non_interaction_margin_weight": 1.00,

                             
    "class_sampling_weights": {"Synergy": 1.0, "Antagonism": 1.0, "Non-interaction": 1.0},

                                      
    "synergy_class_boost": 1.02,
    "antagonism_detection_boost": 1.0,                                                            
    "non_interaction_class_boost": 1.00,

                                           
    "use_three_class_validation": True,
    "min_validation_class_accuracy": 0.05,
    "model_selection_warmup_epochs": 6,
    "positive_class_selection_tolerance": 0.18,                                                                     
    "selection_min_positive_accuracy": 0.66,                                                                                
    "synergy_selection_tolerance": 0.010,                                                             
    "antagonism_selection_tolerance": 0.050,                                                                                      
    "selection_min_synergy_accuracy": 0.80,                                               
    "selection_min_antagonism_accuracy": 0.62,
    "selection_min_non_interaction_accuracy": 0.35,
    "selection_score_weights": {
        "f1_macro": 0.28,
        "balanced_acc": 0.22,
        "min_class_acc": 0.10,
        "positive_acc": 0.16,
        "synergy_acc": 0.16,
        "antagonism_acc": 0.04,
        "non_interaction_acc": 0.04
    },
    "synergy_selection_tolerance": 0.010,
    "antagonism_selection_tolerance": 0.050,
    "non_interaction_selection_tolerance": 0.080,
    "early_stopping_min_epochs": 18,
    "early_stopping_min_delta": 0.0015,
    "early_stopping_score_smoothing": 0.70,
    "lr_plateau_factor": 0.5,
    "lr_plateau_patience": 4,
    "lr_plateau_threshold": 0.002,
    "enable_validation_logit_calibration": False,                                                               
    "calibration_class0_bias_values": np.linspace(0.10, 0.50, 9).tolist(),                                                                                        
    "calibration_class1_bias_values": np.linspace(-0.30, 0.02, 9).tolist(),                                                                                                   
    "calibration_class2_bias_values": np.linspace(-1.00, -0.10, 10).tolist(),                                           
    "single_model_uncertainty_method": "normalized_entropy",                                                    
    
                                   
    "use_class_specific_lr": False,
    "minority_lr_multiplier": 1.0,                                                      
    "backbone_lr_multiplier": 1.0,                                         
    
                                
    "negative_sampling_ratio": 0.25,                                                                        
    "test_negative_sampling_ratio": None,                                                               
    "topology_distance_threshold": 0.25,                                                                            
    "negative_sampling_strategy": "mixed_curriculum",                                                                            
    "negative_sampling_drug_top_k": 32,                                                        
    "negative_sampling_bacteria_top_k": 16,                                                          
    "negative_sampling_neighbor_prob": 1.0,                                                             
    "negative_sampling_max_attempt_multiplier": 50,                                       
    "hard_negative_drug_rank_min": 2,                                                                    
    "hard_negative_drug_rank_max": 14,                                               
    "hard_negative_bacteria_rank_min": 1,                                         
    "hard_negative_bacteria_rank_max": 8,                                     
    "hard_negative_min_support_count": 1,                                                             
    "hard_negative_max_support_count": 1,                                                                                    
    "hard_negative_max_observed_drug_bacteria_links": 0,                                                                                                    
    "mixed_negative_random_fraction": 0.55,
    "mixed_negative_topology_fraction": 0.15,
    "mixed_negative_hard_fraction": 0.30,
    "negative_curriculum_warmup_epochs": 4,                                                                           
    "negative_curriculum_ramp_epochs": 10,                                                                 
    "negative_curriculum_start_fraction": 0.30,                                                                
    "antagonism_upsample_target_fraction": 0.18,                                                                                   
    "non_interaction_upsample_target_fraction": 0.0,                                                                 
    "max_non_interaction_dynamic_weight": 1.00,                                                     
    "min_non_interaction_dynamic_weight": 1.00,                                                     
    "dynamic_weights_ignore_non_interaction": True,                                                              
    "fixed_non_interaction_dynamic_weight": 1.00,                                                              
    "use_relation_support_features": False,                                                                                  
    "relation_feature_dim": 8,                                                                               
    "relation_feature_dropout": 0.05,                                                     
    "relation_feature_gate_init": -1.50,                                                                        
    "relation_feature_max_scale": 0.25,                                                              
    "synergy_vs_noninteraction_penalty_weight": 0.04,                                                                           
    "selection_gap_penalty_weight": 0.35,                                                                          
    "selection_max_non_interaction_minus_synergy": 0.10,                                                                     
    "selection_min_non_interaction_accuracy_early": 0.05,                                                                           
    "selection_non_interaction_floor_ramp_start_epoch": 8,                                                                
    "selection_non_interaction_floor_ramp_epochs": 12,                                                                        
    "synergy_improvement_override": 0.01,                                                              
    "synergy_override_selection_slack": 0.02,                                                                                 
    "synergy_override_antagonism_tolerance": 0.08,                                                                                    
    "patience_ignore_if_synergy_or_selection_improves": False,                                                                           
    "synergy_vs_antagonism_penalty_weight": 0.10,                                                             
    "synergy_vs_antagonism_margin": 0.25,                                                                   
    "synergy_vs_noninteraction_margin": 0.15,                                                                   
    
                 
    "seed": 40,
    
           
    "best_model_dir": "outputs/best_models",
    "molecule_encoder_pretrained": False,
    "molecule_encoder_path": "outputs/molecule_encoder.pth",
    "taxonomy_matrix_path": "data/Taxonomy_Distance_Matrix.xlsx",
    "data_filepath": "data/all_data.xlsx",
    "peptide_smiles_filepath": "data/peptides_with_smiles.xlsx",
    
                            
    "max_edges_to_visualize": None,  
    "visualization_figsize": (18, 18),
    "visualization_node_size": 100,
    "visualization_edge_width": 0.7,
    
                                                                                         
    "base_model_variant": "standard",                                           
    
                               
    "hidden_size_alignment": 8,                                                               
    "molecule_encoder_dropout": 0.05,                                            

                                         
    "prediction_max_candidate_drugs_per_bacterium": 48,                                                                                 
    "prediction_max_candidate_pairs_per_bacterium": 4000,                                                                    
    "prediction_taxonomy_neighbor_count": 8,                                                                        
    "prediction_min_direct_support_drugs": 6,                                                               
    "prediction_drug_reuse_limit_per_bacterium": 2,                                                                            
    "prediction_drug_reuse_penalty": 0.08,                                                           
}


os.makedirs(config["best_model_dir"], exist_ok=True)
