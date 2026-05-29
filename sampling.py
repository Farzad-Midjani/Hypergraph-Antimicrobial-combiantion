from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.distance import cosine, euclidean

from config import config

def compute_negative_sample_confidence_weights(
    candidate_edges: List[List[int]],
    labels: torch.Tensor,
    relation_index: Optional[Dict[str, Any]],
    device: torch.device,
    dtype: torch.dtype = torch.float32
) -> torch.Tensor:

    if len(candidate_edges) == 0:
        return torch.empty(0, device=device, dtype=dtype)

    if isinstance(labels, torch.Tensor):
        label_tensor = labels.to(device=device)
    else:
        label_tensor = torch.tensor(labels, dtype=torch.long, device=device)

    weights = torch.ones(label_tensor.size(0), device=device, dtype=dtype)

    if (not bool(config.get("use_relation_support_features", False))) or relation_index is None or label_tensor.numel() == 0:
        return weights

    observed_real_edge_tuples = config.get("_real_observed_edge_tuples", set())
    synthetic_negative_flags = [
        int(label) == 2 and tuple(edge) not in observed_real_edge_tuples
        for edge, label in zip(candidate_edges, label_tensor.detach().cpu().tolist())
    ]
    synthetic_negative_mask = torch.tensor(
        synthetic_negative_flags,
        dtype=torch.bool,
        device=device
    )

    if not synthetic_negative_mask.any():
        return weights

    rel_features = build_relation_feature_tensor(
        candidate_edges,
        relation_index,
        device=device,
        dtype=dtype
    )

    neg_features = rel_features[synthetic_negative_mask]
    pair_seen = neg_features[:, 0]
    support_count_norm = neg_features[:, 3]
    observed_db_links_norm = neg_features[:, 4]

    penalty = (
        float(config.get("negative_confidence_pair_seen_penalty", 0.20)) * pair_seen
        + float(config.get("negative_confidence_count_penalty", 0.15)) * support_count_norm
        + float(config.get("negative_confidence_db_link_penalty", 0.30)) * observed_db_links_norm
    )
    min_weight = float(config.get("negative_confidence_min_weight", 0.35))
    neg_weights = (1.0 - penalty).clamp(min=min_weight, max=1.0)
    weights[synthetic_negative_mask] = neg_weights
    return weights


def compute_topological_distance(node_features: torch.Tensor, edge1: List[int], 
                                 edge2: List[int], distance_metric: str = 'cosine') -> float:
    """
    Compute topological distance between two hyperedges based on node features.
    """
                                
    edge1_features = node_features[edge1].cpu().numpy()
    edge2_features = node_features[edge2].cpu().numpy()
    
                                            
    edge1_avg = np.mean(edge1_features, axis=0)
    edge2_avg = np.mean(edge2_features, axis=0)
    
                      
    if distance_metric == 'cosine':
                                                 
        distance = cosine(edge1_avg, edge2_avg)
    else:
                            
        distance = euclidean(edge1_avg, edge2_avg)
                                   
        distance = distance / (np.linalg.norm(edge1_avg) + np.linalg.norm(edge2_avg))
    
    return distance


def _build_similarity_neighbor_map(node_features: torch.Tensor,
                                   node_indices: List[int],
                                   top_k: int) -> Dict[int, List[int]]:
    """
    Build a nearest-neighbor map within a node type using cosine similarity.

    This is used for hard negative sampling: replacements are chosen from nodes
    that are similar to the original entity, which makes negatives more plausible
    and more informative than random far-away samples.
    """
    if len(node_indices) <= 1:
        return {idx: [] for idx in node_indices}

    feats = node_features[node_indices].detach().float()
    feats = F.normalize(feats, p=2, dim=1)
    sim = torch.matmul(feats, feats.t())
    sim.fill_diagonal_(-1.0)

    k = min(max(1, top_k), max(1, sim.size(1) - 1))
    topk_idx = sim.topk(k=k, dim=1).indices.cpu().tolist()

    neighbor_map = {}
    for row_idx, nbr_rows in enumerate(topk_idx):
        node_id = node_indices[row_idx]
        neighbor_map[node_id] = [node_indices[j] for j in nbr_rows if node_indices[j] != node_id]
    return neighbor_map


def _build_positive_relation_index(all_3node_edges: List[List[int]]) -> Dict[str, Any]:
    """
    Build partial-relation indices from observed positive triplets.
    """
    pair_to_bacteria = defaultdict(set)
    drug_bacteria_to_partners = defaultdict(set)

    for edge in all_3node_edges:
        if len(edge) != 3:
            continue
        d1, d2, bact = edge
        pair = tuple(sorted((d1, d2)))
        pair_to_bacteria[pair].add(bact)
        drug_bacteria_to_partners[(d1, bact)].add(d2)
        drug_bacteria_to_partners[(d2, bact)].add(d1)

    return {
        "pair_to_bacteria": pair_to_bacteria,
        "drug_bacteria_to_partners": drug_bacteria_to_partners,
    }


def _candidate_support_summary(candidate_edge: List[int], relation_index: Dict[str, Any]) -> Dict[str, int]:
    """Summarize how strongly a candidate triplet is supported by positive sub-relations."""
    d1, d2, bact = candidate_edge
    pair = tuple(sorted((d1, d2)))

    pair_seen = int(len(relation_index["pair_to_bacteria"].get(pair, set())) > 0)
    d1_b_seen = int(len(relation_index["drug_bacteria_to_partners"].get((d1, bact), set())) > 0)
    d2_b_seen = int(len(relation_index["drug_bacteria_to_partners"].get((d2, bact), set())) > 0)

    return {
        "support_count": pair_seen + d1_b_seen + d2_b_seen,
        "observed_drug_bacteria_links": d1_b_seen + d2_b_seen,
        "pair_seen": pair_seen,
        "d1_b_seen": d1_b_seen,
        "d2_b_seen": d2_b_seen,
    }


def build_relation_feature_tensor(candidate_edges: List[List[int]],
                                  relation_index: Optional[Dict[str, Any]],
                                  device: torch.device,
                                  dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """
    Build explicit partial-relation support features for query triplets.
    """
    if relation_index is None or len(candidate_edges) == 0:
        feat_dim = int(config.get("relation_feature_dim", 8))
        return torch.zeros((len(candidate_edges), feat_dim), device=device, dtype=dtype)

    pair_to_bacteria = relation_index["pair_to_bacteria"]
    drug_bacteria_to_partners = relation_index["drug_bacteria_to_partners"]

    features = []
    for edge in candidate_edges:
        d1, d2, bact = edge
        pair = tuple(sorted((d1, d2)))

        pair_bacteria_count = len(pair_to_bacteria.get(pair, set()))
        d1_partner_count = len(drug_bacteria_to_partners.get((d1, bact), set()))
        d2_partner_count = len(drug_bacteria_to_partners.get((d2, bact), set()))

        pair_seen = 1.0 if pair_bacteria_count > 0 else 0.0
        d1_b_seen = 1.0 if d1_partner_count > 0 else 0.0
        d2_b_seen = 1.0 if d2_partner_count > 0 else 0.0
        support_count = pair_seen + d1_b_seen + d2_b_seen
        observed_db_links = d1_b_seen + d2_b_seen

        feat = [
            pair_seen,
            d1_b_seen,
            d2_b_seen,
            support_count / 3.0,
            observed_db_links / 2.0,
            math.log1p(pair_bacteria_count),
            math.log1p(d1_partner_count),
            math.log1p(d2_partner_count),
        ]
        features.append(feat)

    return torch.tensor(features, device=device, dtype=dtype)


def _passes_calibrated_hard_filter(candidate_edge: List[int], relation_index: Dict[str, Any]) -> bool:

    summary = _candidate_support_summary(candidate_edge, relation_index)
    min_support = int(config.get("hard_negative_min_support_count", 1))
    max_support = int(config.get("hard_negative_max_support_count", 2))
    max_db_links = int(config.get("hard_negative_max_observed_drug_bacteria_links", 1))

    if summary["support_count"] < min_support:
        return False
    if summary["support_count"] > max_support:
        return False
    if summary["observed_drug_bacteria_links"] > max_db_links:
        return False
    return True


def _choose_ranked_replacement(anchor_idx: int,
                               neighbor_map: Dict[int, List[int]],
                               candidate_pool: List[int],
                               exclude: set,
                               min_rank: int = 0,
                               max_rank: Optional[int] = None,
                               prefer_neighbors_prob: float = 0.8) -> Optional[int]:
    """
    Choose a replacement from a calibrated similarity band.

    This avoids both extremes:
    - very distant random replacements that are too easy
    - the single closest neighbors that are more likely to be unlabeled positives
    """
    ranked_neighbors = neighbor_map.get(anchor_idx, [])
    if max_rank is None:
        max_rank = len(ranked_neighbors)

    band = ranked_neighbors[max(0, min_rank):max(0, max_rank)]
    band_valid = [cand for cand in band if cand not in exclude]
    if band_valid and random.random() < prefer_neighbors_prob:
        return random.choice(band_valid)

    fallback_ranked = [cand for cand in ranked_neighbors if cand not in exclude]
    if fallback_ranked and random.random() < prefer_neighbors_prob:
        return random.choice(fallback_ranked)

    fallback_pool = [cand for cand in candidate_pool if cand not in exclude]
    if fallback_pool:
        return random.choice(fallback_pool)
    return None


def _choose_replacement(anchor_idx: int,
                        neighbor_map: Dict[int, List[int]],
                        candidate_pool: List[int],
                        exclude: set,
                        prefer_neighbors_prob: float = 0.8) -> Optional[int]:

    use_neighbors_first = (random.random() < prefer_neighbors_prob)
    candidate_sequences = []

    if use_neighbors_first:
        candidate_sequences.append(neighbor_map.get(anchor_idx, []))
        candidate_sequences.append(candidate_pool)
    else:
        candidate_sequences.append(candidate_pool)
        candidate_sequences.append(neighbor_map.get(anchor_idx, []))

    for candidates in candidate_sequences:
        valid = [cand for cand in candidates if cand not in exclude]
        if valid:
            return random.choice(valid)
    return None


def generate_negative_samples(all_3node_edges: List[List[int]], 
                              node_features: torch.Tensor,
                              drug_indices: List[int],
                              bacteria_indices: List[int],
                              num_negative_samples: int,
                              existing_edges_set: set,
                              strategy: str = 'calibrated_relation_hard') -> List[List[int]]:
    """
    Generate negative samples (non-interacting drug-drug-bacteria triplets).
    """
    negative_samples = []
    attempts = 0
    max_attempts = max(num_negative_samples * config.get("negative_sampling_max_attempt_multiplier", 50), 100)

    if num_negative_samples <= 0:
        return negative_samples

    if strategy == 'mixed_curriculum':
        mixed_samples = []
        working_existing = set(existing_edges_set)
        plan = [
            ('random', float(config.get('mixed_negative_random_fraction', 0.55))),
            ('topology_aware', float(config.get('mixed_negative_topology_fraction', 0.15))),
            ('calibrated_relation_hard', float(config.get('mixed_negative_hard_fraction', 0.30))),
        ]
        raw_counts = [ratio * num_negative_samples for _, ratio in plan]
        counts = [int(math.floor(x)) for x in raw_counts]
        remainder = max(0, num_negative_samples - sum(counts))
        fractional_order = np.argsort([x - math.floor(x) for x in raw_counts])[::-1]
        for idx_frac in fractional_order[:remainder]:
            counts[int(idx_frac)] += 1

        for (sub_strategy, _), sub_count in zip(plan, counts):
            if sub_count <= 0:
                continue
            generated = generate_negative_samples(
                all_3node_edges=all_3node_edges,
                node_features=node_features,
                drug_indices=drug_indices,
                bacteria_indices=bacteria_indices,
                num_negative_samples=sub_count,
                existing_edges_set=working_existing,
                strategy=sub_strategy
            )
            for edge in generated:
                edge_tuple = tuple(edge)
                if edge_tuple not in working_existing:
                    mixed_samples.append(edge)
                    working_existing.add(edge_tuple)

        if len(mixed_samples) < num_negative_samples:
            fill_needed = num_negative_samples - len(mixed_samples)
            filler = generate_negative_samples(
                all_3node_edges=all_3node_edges,
                node_features=node_features,
                drug_indices=drug_indices,
                bacteria_indices=bacteria_indices,
                num_negative_samples=fill_needed,
                existing_edges_set=working_existing,
                strategy='random'
            )
            mixed_samples.extend(filler)

        return mixed_samples[:num_negative_samples]

                                                                   
    if strategy == 'topology_aware':
        positive_distances = []
        sample_size = min(100, len(all_3node_edges))
        sampled_edges = random.sample(all_3node_edges, sample_size) if sample_size > 0 else []

        for i in range(len(sampled_edges)):
            for j in range(i + 1, len(sampled_edges)):
                dist = compute_topological_distance(node_features, sampled_edges[i], sampled_edges[j])
                positive_distances.append(dist)

        threshold_scale = config.get("topology_distance_threshold", 0.25)
        if threshold_scale is None:
            threshold_scale = 0.25
        threshold_scale = max(float(threshold_scale), 0.0)

        if positive_distances:
            avg_positive_distance = np.mean(positive_distances)
            distance_threshold = threshold_scale * avg_positive_distance
        else:
            distance_threshold = threshold_scale
    else:
        distance_threshold = None

                                                                   
    if strategy in {'relation_preserving_hard', 'calibrated_relation_hard'}:
        drug_neighbor_map = _build_similarity_neighbor_map(
            node_features, drug_indices, config.get("negative_sampling_drug_top_k", 32)
        )
        bacteria_neighbor_map = _build_similarity_neighbor_map(
            node_features, bacteria_indices, config.get("negative_sampling_bacteria_top_k", 16)
        )
        relation_index = _build_positive_relation_index(all_3node_edges)
        prefer_neighbors_prob = config.get("negative_sampling_neighbor_prob", 0.8)
        positive_triplets = [tuple(edge) for edge in all_3node_edges]
    else:
        drug_neighbor_map = {}
        bacteria_neighbor_map = {}
        relation_index = None
        prefer_neighbors_prob = 0.0
        positive_triplets = []

    while len(negative_samples) < num_negative_samples and attempts < max_attempts:
        attempts += 1

        if strategy in {'relation_preserving_hard', 'calibrated_relation_hard'} and positive_triplets:
            d1, d2, b = random.choice(positive_triplets)
            corruption_mode = random.choices(
                ['swap_bacteria', 'swap_drug1', 'swap_drug2'],
                weights=[0.45, 0.275, 0.275],
                k=1
            )[0]

            if strategy == 'calibrated_relation_hard':
                drug_rank_min = int(config.get('hard_negative_drug_rank_min', 2))
                drug_rank_max = int(config.get('hard_negative_drug_rank_max', 14))
                bact_rank_min = int(config.get('hard_negative_bacteria_rank_min', 1))
                bact_rank_max = int(config.get('hard_negative_bacteria_rank_max', 8))
            else:
                drug_rank_min = 0
                drug_rank_max = None
                bact_rank_min = 0
                bact_rank_max = None

            if corruption_mode == 'swap_bacteria':
                replacement = _choose_ranked_replacement(
                    b,
                    bacteria_neighbor_map,
                    bacteria_indices,
                    exclude={b},
                    min_rank=bact_rank_min,
                    max_rank=bact_rank_max,
                    prefer_neighbors_prob=prefer_neighbors_prob
                )
                if replacement is None:
                    continue
                candidate_edge = [d1, d2, replacement]
            elif corruption_mode == 'swap_drug1':
                replacement = _choose_ranked_replacement(
                    d1,
                    drug_neighbor_map,
                    drug_indices,
                    exclude={d1, d2},
                    min_rank=drug_rank_min,
                    max_rank=drug_rank_max,
                    prefer_neighbors_prob=prefer_neighbors_prob
                )
                if replacement is None:
                    continue
                candidate_edge = sorted([replacement, d2]) + [b]
            else:
                replacement = _choose_ranked_replacement(
                    d2,
                    drug_neighbor_map,
                    drug_indices,
                    exclude={d1, d2},
                    min_rank=drug_rank_min,
                    max_rank=drug_rank_max,
                    prefer_neighbors_prob=prefer_neighbors_prob
                )
                if replacement is None:
                    continue
                candidate_edge = sorted([d1, replacement]) + [b]
        else:
                                                         
            drug1_idx = random.choice(drug_indices)
            drug2_idx = random.choice(drug_indices)

            if drug1_idx == drug2_idx:
                continue

            bacteria_idx = random.choice(bacteria_indices)
            candidate_edge = sorted([drug1_idx, drug2_idx]) + [bacteria_idx]

        edge_tuple = tuple(candidate_edge)

        if edge_tuple in existing_edges_set:
            continue

        if strategy == 'topology_aware':
            is_far_enough = True
            sample_size = min(50, len(all_3node_edges))
            sampled_positive_edges = random.sample(all_3node_edges, sample_size) if sample_size > 0 else []

            for pos_edge in sampled_positive_edges:
                dist = compute_topological_distance(node_features, candidate_edge, pos_edge)
                if dist < distance_threshold:
                    is_far_enough = False
                    break

            if not is_far_enough:
                continue

        if strategy == 'calibrated_relation_hard' and relation_index is not None:
            if not _passes_calibrated_hard_filter(candidate_edge, relation_index):
                continue

        negative_samples.append(candidate_edge)
        existing_edges_set.add(edge_tuple)

                                                                                          
    if len(negative_samples) < num_negative_samples and strategy != 'random':
        remaining_needed = num_negative_samples - len(negative_samples)
        print(f"Backfilling {remaining_needed} negatives with random sampling...")
        random_fill = generate_negative_samples(
            all_3node_edges=all_3node_edges,
            node_features=node_features,
            drug_indices=drug_indices,
            bacteria_indices=bacteria_indices,
            num_negative_samples=remaining_needed,
            existing_edges_set=existing_edges_set,
            strategy='random'
        )
        negative_samples.extend(random_fill)

    if len(negative_samples) < num_negative_samples:
        print(f"Warning: Could only generate {len(negative_samples)} negative samples out of {num_negative_samples} requested.")

    return negative_samples


def stratified_edge_mini_batches(
    edges: List[List[int]],
    labels: torch.Tensor,
    batch_size: int,
    min_samples_per_class: int = 8
) -> Tuple[List[List[int]], torch.Tensor]:
                          
    class_bins = {}
    for i, label in enumerate(labels.cpu().numpy()):
        if label not in class_bins:
            class_bins[label] = []
        class_bins[label].append(i)
    
                               
    for cls in class_bins:
        random.shuffle(class_bins[cls])
    
                                                
    num_classes = len(class_bins)
    
                                      
    min_batch_size = num_classes * min_samples_per_class
    actual_batch_size = max(batch_size, min_batch_size)
    
                                                      
    base_per_class = min_samples_per_class
    remaining_slots = actual_batch_size - (num_classes * base_per_class)
    
                                                                  
    class_frequencies = {c: len(class_bins[c]) for c in class_bins}
    total_samples = sum(class_frequencies.values())
    
    per_class_slots = {}
    for c in class_bins:
                                                              
        extra_slots = int(remaining_slots * class_frequencies[c] / total_samples)
        per_class_slots[c] = base_per_class + extra_slots
    
                                
    while sum(per_class_slots.values()) < actual_batch_size:
                                            
        max_class = max(class_bins.keys(), key=lambda c: len(class_bins[c]))
        per_class_slots[max_class] += 1
    
                             
    all_batches = []
    
                                                   
    while all(len(class_bins[c]) >= min_samples_per_class for c in class_bins):
        batch_indices = []
        
        for c in class_bins:
                                                 
            num_to_take = min(per_class_slots[c], len(class_bins[c]))
            if num_to_take > 0:
                batch_indices.extend(class_bins[c][:num_to_take])
                class_bins[c] = class_bins[c][num_to_take:]
        
        if len(batch_indices) >= batch_size // 2:                                      
                                                  
            random.shuffle(batch_indices)
            all_batches.append(batch_indices)
    
                              
    remaining_indices = []
    for c in class_bins:
        remaining_indices.extend(class_bins[c])
    
                                                  
    if len(remaining_indices) >= batch_size // 2:
        random.shuffle(remaining_indices)
        all_batches.append(remaining_indices)
    
                                  
    random.shuffle(all_batches)
    
                      
    for batch_indices in all_batches:
        batch_edges = [edges[i] for i in batch_indices]
        batch_labels = labels[batch_indices]
        
        yield batch_edges, batch_labels


def _canonicalize_drug_pair_group(edge: List[int]) -> Tuple[int, int]:

    if len(edge) < 2:
        raise ValueError(f"Expected at least two drug nodes, got edge={edge}")
    d1, d2 = int(edge[0]), int(edge[1])
    return tuple(sorted((d1, d2)))


def _resolve_observed_edge_groups(edges: List[List[int]]) -> np.ndarray:

    return np.asarray([
        f"{pair[0]}__{pair[1]}" for pair in (_canonicalize_drug_pair_group(edge) for edge in edges)
    ], dtype=object)


def _normalize_group_labels(groups: np.ndarray) -> np.ndarray:

    normalized = []
    for group in np.asarray(groups, dtype=object).reshape(-1):
        if isinstance(group, np.ndarray):
            flat = group.reshape(-1).tolist()
            normalized.append("__".join(map(str, flat)))
        elif isinstance(group, (list, tuple)):
            normalized.append("__".join(map(str, group)))
        else:
            normalized.append(str(group))
    return np.asarray(normalized, dtype=object)


def _label_distribution_gap(reference_labels: np.ndarray, subset_labels: np.ndarray) -> float:

    if reference_labels.size == 0 or subset_labels.size == 0:
        return float("inf")

    reference_dist = np.bincount(reference_labels, minlength=3).astype(np.float64)
    subset_dist = np.bincount(subset_labels, minlength=3).astype(np.float64)
    reference_dist /= np.clip(reference_dist.sum(), 1.0, None)
    subset_dist /= np.clip(subset_dist.sum(), 1.0, None)
    return float(np.abs(reference_dist - subset_dist).mean())


def stratified_group_holdout_split(indices: np.ndarray,
                                  labels: np.ndarray,
                                  groups: np.ndarray,
                                  test_fraction: float = 0.20,
                                  random_state: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:

    indices = np.asarray(indices, dtype=int)
    labels = np.asarray(labels, dtype=np.int64)
    groups = _normalize_group_labels(groups)

    if not (len(indices) == len(labels) == len(groups)):
        raise ValueError("indices, labels, and groups must have identical lengths")
    if len(indices) == 0:
        raise ValueError("Cannot split an empty observed dataset")

    unique_group_count = len(np.unique(groups))
    if unique_group_count < 2:
        raise ValueError("Need at least two unique drug-pair groups for a grouped hold-out split")

    requested_splits = int(round(1.0 / max(float(test_fraction), 1e-6)))
    n_splits = max(2, min(requested_splits, unique_group_count))
    target_size = len(indices) * float(test_fraction)

    splitter = None
    try:
        from sklearn.model_selection import StratifiedGroupKFold
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    except Exception:
        splitter = None

    if splitter is None:
        from sklearn.model_selection import GroupKFold
        splitter = GroupKFold(n_splits=n_splits)

    best_candidate = None
    for train_pos, test_pos in splitter.split(indices, labels, groups):
        subset_labels = labels[test_pos]
        size_gap = abs(len(test_pos) - target_size) / max(float(target_size), 1.0)
        label_gap = _label_distribution_gap(labels, subset_labels)
        score = (size_gap, label_gap)
        if best_candidate is None or score < best_candidate[0]:
            best_candidate = (score, train_pos.copy(), test_pos.copy())

    if best_candidate is None:
        raise RuntimeError("Failed to build a grouped hold-out split")

    _, train_pos, test_pos = best_candidate
    return indices[train_pos], indices[test_pos], labels[train_pos], labels[test_pos]


def iter_grouped_cv_splits(indices: np.ndarray,
                           labels: np.ndarray,
                           groups: np.ndarray,
                           n_splits: int,
                           random_state: int = 42):

    indices = np.asarray(indices, dtype=int)
    labels = np.asarray(labels, dtype=np.int64)
    groups = _normalize_group_labels(groups)

    unique_group_count = len(np.unique(groups))
    effective_splits = max(2, min(int(n_splits), unique_group_count))
    if effective_splits < 2:
        raise ValueError("Need at least two unique drug-pair groups for grouped cross-validation")

    splitter = None
    try:
        from sklearn.model_selection import StratifiedGroupKFold
        splitter = StratifiedGroupKFold(n_splits=effective_splits, shuffle=True, random_state=random_state)
    except Exception:
        splitter = None

    if splitter is None:
        from sklearn.model_selection import GroupKFold
        splitter = GroupKFold(n_splits=effective_splits)

    for train_pos, val_pos in splitter.split(indices, labels, groups):
        yield indices[train_pos], indices[val_pos]


def build_fold_dataset_with_negatives(
    positive_edges: List[List[int]],
    positive_labels: torch.Tensor,
    train_positive_indices: np.ndarray,
    val_positive_indices: np.ndarray,
    node_features: torch.Tensor,
    drug_indices: List[int],
    bacteria_indices: List[int],
    occupied_positive_edges: set,
    negative_ratio: float,
    negative_strategy: str
) -> Tuple[List[List[int]], torch.Tensor, np.ndarray, np.ndarray, Dict[str, int]]:

    train_positive_edges = [positive_edges[i] for i in train_positive_indices]
    val_positive_edges = [positive_edges[i] for i in val_positive_indices]

    local_existing_edges = set(occupied_positive_edges)

    num_train_negatives = int(len(train_positive_edges) * negative_ratio)
    num_val_negatives = int(len(val_positive_edges) * negative_ratio)

    train_negative_edges = generate_negative_samples(
        all_3node_edges=train_positive_edges,
        node_features=node_features,
        drug_indices=drug_indices,
        bacteria_indices=bacteria_indices,
        num_negative_samples=num_train_negatives,
        existing_edges_set=local_existing_edges,
        strategy=negative_strategy
    )

                                                                       
                                                        
    local_existing_edges.update({tuple(edge) for edge in train_negative_edges})

    val_negative_edges = generate_negative_samples(
        all_3node_edges=val_positive_edges,
        node_features=node_features,
        drug_indices=drug_indices,
        bacteria_indices=bacteria_indices,
        num_negative_samples=num_val_negatives,
        existing_edges_set=local_existing_edges,
        strategy=negative_strategy
    )

    fold_edges = positive_edges.copy()
    fold_edges.extend(train_negative_edges)
    fold_edges.extend(val_negative_edges)

    if isinstance(positive_labels, torch.Tensor):
        positive_label_values = [int(x) for x in positive_labels.detach().cpu().tolist()]
    else:
        positive_label_values = [int(x) for x in positive_labels]

    fold_label_values = (
        positive_label_values
        + [2] * len(train_negative_edges)
        + [2] * len(val_negative_edges)
    )
    fold_labels = torch.tensor(fold_label_values, dtype=torch.long, device=config["device"])

    train_negative_start_idx = len(positive_edges)
    val_negative_start_idx = train_negative_start_idx + len(train_negative_edges)

    train_negative_indices = np.arange(
        train_negative_start_idx,
        train_negative_start_idx + len(train_negative_edges),
        dtype=int
    )
    val_negative_indices = np.arange(
        val_negative_start_idx,
        val_negative_start_idx + len(val_negative_edges),
        dtype=int
    )

    train_indices_with_negatives = np.concatenate(
        [train_positive_indices.astype(int), train_negative_indices]
    )
    val_indices_with_negatives = np.concatenate(
        [val_positive_indices.astype(int), val_negative_indices]
    )

    stats = {
        "train_real_observed": int(len(train_positive_indices)),
        "val_real_observed": int(len(val_positive_indices)),
        "train_synthetic_negative": int(len(train_negative_edges)),
        "val_synthetic_negative": int(len(val_negative_edges)),
    }

    return (
        fold_edges,
        fold_labels,
        train_indices_with_negatives,
        val_indices_with_negatives,
        stats,
    )


def build_heldout_test_dataset_with_negatives(
    positive_edges: List[List[int]],
    positive_labels: torch.Tensor,
    test_positive_indices: np.ndarray,
    node_features: torch.Tensor,
    drug_indices: List[int],
    bacteria_indices: List[int],
    occupied_positive_edges: set,
    negative_ratio: float,
    negative_strategy: str
) -> Tuple[List[List[int]], torch.Tensor, np.ndarray, np.ndarray, List[List[int]]]:

    test_positive_edges = [positive_edges[i] for i in test_positive_indices]
    local_existing_edges = set(occupied_positive_edges)

    num_test_negatives = int(len(test_positive_edges) * negative_ratio)
    test_negative_edges = generate_negative_samples(
        all_3node_edges=test_positive_edges,
        node_features=node_features,
        drug_indices=drug_indices,
        bacteria_indices=bacteria_indices,
        num_negative_samples=num_test_negatives,
        existing_edges_set=local_existing_edges,
        strategy=negative_strategy
    )

    eval_edges = positive_edges.copy()
    eval_edges.extend(test_negative_edges)

    if isinstance(positive_labels, torch.Tensor):
        positive_label_values = [int(x) for x in positive_labels.detach().cpu().tolist()]
    else:
        positive_label_values = [int(x) for x in positive_labels]

    eval_label_values = positive_label_values + [2] * len(test_negative_edges)
    eval_labels = torch.tensor(eval_label_values, dtype=torch.long, device=config["device"])

    test_negative_start_idx = len(positive_edges)
    test_negative_indices = np.arange(
        test_negative_start_idx,
        test_negative_start_idx + len(test_negative_edges),
        dtype=int
    )
    test_indices_with_negatives = np.concatenate(
        [test_positive_indices.astype(int), test_negative_indices]
    )
    test_labels_with_negatives = np.concatenate(
        [positive_labels.detach().cpu().numpy()[test_positive_indices], np.full(len(test_negative_edges), 2)]
    )

    return (
        eval_edges,
        eval_labels,
        test_indices_with_negatives,
        test_labels_with_negatives,
        test_negative_edges,
    )
