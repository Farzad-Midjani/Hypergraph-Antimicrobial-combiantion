from __future__ import annotations

import math
import os
from collections import Counter, defaultdict
from typing import List, Tuple

import pandas as pd
import torch
import torch.nn.functional as F

from config import config
from data_processing import construct_dynamic_adjacency_matrix
from sampling import _build_positive_relation_index

def build_bacteria_specific_candidate_pairs(
    bacterial_name: str,
    all_drug_smiles: List[str],
    node_to_id: Dict[str, int],
    support_edges: Optional[List[List[int]]] = None,
    max_candidate_drugs: Optional[int] = None,
    max_candidate_pairs: Optional[int] = None,
) -> List[Tuple[str, str]]:
    """
    Build a bacterium-specific candidate pool.
    """
    if bacterial_name not in node_to_id:
        return []

    if max_candidate_drugs is None:
        max_candidate_drugs = int(config.get("prediction_max_candidate_drugs_per_bacterium", 48))
    if max_candidate_pairs is None:
        max_candidate_pairs = int(config.get("prediction_max_candidate_pairs_per_bacterium", 4000))

    all_drug_smiles = sorted([drug for drug in all_drug_smiles if drug in node_to_id])
    if len(all_drug_smiles) < 2:
        return []

    relation_index = _build_positive_relation_index(support_edges or [])
    pair_to_bacteria = relation_index["pair_to_bacteria"]
    drug_bacteria_to_partners = relation_index["drug_bacteria_to_partners"]

    bact_id = node_to_id[bacterial_name]
    drug_ids = [node_to_id[drug] for drug in all_drug_smiles]
    id_to_smiles = {node_to_id[drug]: drug for drug in all_drug_smiles}

    global_drug_frequency = Counter()
    for edge in support_edges or []:
        if len(edge) != 3:
            continue
        d1, d2, _ = edge
        global_drug_frequency[d1] += 1
        global_drug_frequency[d2] += 1

    drug_scores = defaultdict(float)

    for drug_id in drug_ids:
        direct_partner_count = len(drug_bacteria_to_partners.get((drug_id, bact_id), set()))
        if direct_partner_count > 0:
            drug_scores[drug_id] += 6.0 + 0.75 * math.log1p(direct_partner_count)

    for pair, supported_bacteria in pair_to_bacteria.items():
        if bact_id in supported_bacteria:
            d1, d2 = pair
            drug_scores[d1] += 3.0
            drug_scores[d2] += 3.0

    taxonomy_similarity = config.get("_taxonomy_similarity_matrix", None)
    taxonomy_bacteria_node_ids = config.get("_taxonomy_bacteria_node_ids", None)
    if (
        taxonomy_similarity is not None
        and taxonomy_bacteria_node_ids is not None
        and bact_id in taxonomy_bacteria_node_ids
    ):
        tax_row_idx = taxonomy_bacteria_node_ids.index(bact_id)
        similarities = taxonomy_similarity[tax_row_idx].detach().cpu().numpy()
        ranked_neighbors = []
        for idx, neighbor_bact_id in enumerate(taxonomy_bacteria_node_ids):
            if neighbor_bact_id == bact_id:
                continue
            sim = float(similarities[idx])
            if sim <= 0:
                continue
            ranked_neighbors.append((neighbor_bact_id, sim))
        ranked_neighbors.sort(key=lambda x: x[1], reverse=True)
        ranked_neighbors = ranked_neighbors[: int(config.get("prediction_taxonomy_neighbor_count", 8))]

        for neighbor_bact_id, sim in ranked_neighbors:
            neighbor_weight = 2.0 * sim
            for drug_id in drug_ids:
                neighbor_partner_count = len(drug_bacteria_to_partners.get((drug_id, neighbor_bact_id), set()))
                if neighbor_partner_count > 0:
                    drug_scores[drug_id] += neighbor_weight * (1.0 + 0.35 * math.log1p(neighbor_partner_count))

    for drug_id in drug_ids:
        drug_scores[drug_id] += 0.25 * math.log1p(global_drug_frequency.get(drug_id, 0))

    ranked_drug_ids = sorted(
        drug_ids,
        key=lambda d: (
            drug_scores.get(d, 0.0),
            global_drug_frequency.get(d, 0),
            id_to_smiles[d],
        ),
        reverse=True,
    )

    min_direct_support_drugs = int(config.get("prediction_min_direct_support_drugs", 6))
    direct_supported_drug_ids = [
        drug_id
        for drug_id in ranked_drug_ids
        if len(drug_bacteria_to_partners.get((drug_id, bact_id), set())) > 0
    ]

    shortlisted_drug_ids = []
    for drug_id in direct_supported_drug_ids[:min_direct_support_drugs]:
        if drug_id not in shortlisted_drug_ids:
            shortlisted_drug_ids.append(drug_id)
    for drug_id in ranked_drug_ids:
        if drug_id not in shortlisted_drug_ids:
            shortlisted_drug_ids.append(drug_id)
        if len(shortlisted_drug_ids) >= max_candidate_drugs:
            break

    if len(shortlisted_drug_ids) < 2:
        shortlisted_drug_ids = ranked_drug_ids[: max(2, min(max_candidate_drugs, len(ranked_drug_ids)))]
    if len(shortlisted_drug_ids) < 2:
        return []

    scored_pairs = []
    for i in range(len(shortlisted_drug_ids)):
        for j in range(i + 1, len(shortlisted_drug_ids)):
            d1 = shortlisted_drug_ids[i]
            d2 = shortlisted_drug_ids[j]
            pair = tuple(sorted((d1, d2)))

            direct_support = float(len(drug_bacteria_to_partners.get((d1, bact_id), set())) > 0) + float(
                len(drug_bacteria_to_partners.get((d2, bact_id), set())) > 0
            )
            pair_bacteria_count = len(pair_to_bacteria.get(pair, set()))
            pair_seen_anywhere = float(pair_bacteria_count > 0)

            prior_score = (
                drug_scores.get(d1, 0.0)
                + drug_scores.get(d2, 0.0)
                + 1.5 * direct_support
                + 0.75 * pair_seen_anywhere
                + 0.35 * math.log1p(pair_bacteria_count)
            )
            scored_pairs.append((prior_score, id_to_smiles[d1], id_to_smiles[d2]))

    scored_pairs.sort(key=lambda x: x[0], reverse=True)
    return [(d1, d2) for _, d1, d2 in scored_pairs[:max_candidate_pairs]]


def compute_single_model_prediction_uncertainty(
    probs: torch.Tensor,
    method: str = "normalized_entropy",
    eps: float = 1e-12,
) -> torch.Tensor:
    """
    Compute uncertainty from the final predictive distribution.
    """
    if probs.dim() != 2:
        raise ValueError(f"Expected probs to have shape [N, C], got {tuple(probs.shape)}")

    probs = probs.clamp(min=eps, max=1.0)

    if method == "normalized_entropy":
        entropy = -(probs * probs.log()).sum(dim=1)
        normalizer = math.log(float(probs.size(1))) if probs.size(1) > 1 else 1.0
        uncertainty = entropy / max(normalizer, eps)
    elif method == "one_minus_max_prob":
        uncertainty = 1.0 - probs.max(dim=1).values
    else:
        raise ValueError(f"Unsupported single-model uncertainty method: {method}")

    return uncertainty.clamp(min=0.0, max=1.0)


def select_diverse_top_predictions(
    predictions: List[Tuple[str, str, float, float]],
    top_k: int,
    max_usage_per_drug: Optional[int] = None,
    reuse_penalty: Optional[float] = None,
) -> List[Tuple[str, str, float, float]]:
    """
    Greedy diversity re-ranking so the exported top-k list is not monopolized by a
    tiny set of compounds.
    """
    if top_k <= 0 or len(predictions) == 0:
        return []

    if max_usage_per_drug is None:
        max_usage_per_drug = int(config.get("prediction_drug_reuse_limit_per_bacterium", 2))
    if reuse_penalty is None:
        reuse_penalty = float(config.get("prediction_drug_reuse_penalty", 0.08))

    remaining = sorted(predictions, key=lambda x: (x[2] * (1.0 - x[3]), -x[3]), reverse=True)
    selected = []
    usage_counter = defaultdict(int)

    while remaining and len(selected) < top_k:
        best_idx = None
        best_score = -float("inf")

        for idx, (drug1, drug2, prob, uncert) in enumerate(remaining):
            base_score = float(prob) * (1.0 - float(uncert))
            diversity_penalty = reuse_penalty * (usage_counter[drug1] + usage_counter[drug2])
            candidate_score = base_score - diversity_penalty

            if usage_counter[drug1] >= max_usage_per_drug or usage_counter[drug2] >= max_usage_per_drug:
                candidate_score -= 10.0

            if candidate_score > best_score:
                best_score = candidate_score
                best_idx = idx

        if best_idx is None:
            break

        chosen = remaining.pop(best_idx)
        drug1, drug2, _, _ = chosen

        if usage_counter[drug1] >= max_usage_per_drug or usage_counter[drug2] >= max_usage_per_drug:
            if len(remaining) == 0 and len(selected) < top_k:
                selected.append(chosen)
            continue

        selected.append(chosen)
        usage_counter[drug1] += 1
        usage_counter[drug2] += 1

    if len(selected) < top_k:
        already_selected = set(selected)
        for candidate in predictions:
            if candidate not in already_selected:
                selected.append(candidate)
            if len(selected) >= top_k:
                break

    return selected[:top_k]


def predict_top_synergistic_combinations(
    model: nn.Module,
    bacterial_name: str,
    candidate_drug_pairs: List[Tuple[str, str]],
    node_to_id: Dict[str, int],
    node_features: torch.Tensor,
    filename: Optional[str] = None,
    top_k: int = 5,
    support_edges: Optional[List[List[int]]] = None,
) -> List[Tuple[str, str, float, float]]:
    """
    Predict top-k drug combinations with synergistic effects for a given bacterium.
    """
    model.eval()
    bact_id = node_to_id.get(bacterial_name, None)
    if bact_id is None:
        raise ValueError(f"Bacterial species '{bacterial_name}' not found in node mappings.")

    predictions = []

    with torch.no_grad():
        new_3node_edges = []
        pair_map = {}
        idx_counter = 0

        for (drug1, drug2) in candidate_drug_pairs:
            d1_id = node_to_id.get(drug1, None)
            d2_id = node_to_id.get(drug2, None)

            if d1_id is None or d2_id is None:
                print(f"Warning: Drug pair ({drug1}, {drug2}) has unknown drug(s). Skipped.")
                continue

            hedge = [d1_id, d2_id, bact_id]
            new_3node_edges.append(hedge)
            pair_map[idx_counter] = (drug1, drug2)
            idx_counter += 1

        if not new_3node_edges:
            print(f"No valid drug pairs found for {bacterial_name}")
            return []

        inference_support_edges = support_edges if support_edges is not None and len(support_edges) > 0 else new_3node_edges
        pred_adjacency = construct_dynamic_adjacency_matrix(
            len(node_features), inference_support_edges, config["device"]
        )

        class_out, _, _ = model(
            node_features,
            new_3node_edges,
            pred_adjacency,
            support_edges=inference_support_edges,
        )

        probs = F.softmax(class_out, dim=1)
        uncertainty = compute_single_model_prediction_uncertainty(
            probs,
            method=str(config.get("single_model_uncertainty_method", "normalized_entropy")),
        )
        synergy_probs = probs[:, 0]
        antagonism_probs = probs[:, 1]
        non_interaction_probs = probs[:, 2] if probs.size(1) > 2 else torch.zeros_like(synergy_probs)

        for i, (prob_val, uncert) in enumerate(zip(synergy_probs, uncertainty)):
            drug1, drug2 = pair_map[i]
            ant_prob = antagonism_probs[i].item()
            non_int_prob = non_interaction_probs[i].item()

            if ant_prob > 0.5 or non_int_prob > 0.5:
                uncert = max(float(uncert.item()), 0.8)
            else:
                uncert = float(uncert.item())

            predictions.append((drug1, drug2, float(prob_val.item()), uncert))

    predictions.sort(key=lambda x: (x[2] * (1 - x[3]), -x[3]), reverse=True)
    top_predictions = select_diverse_top_predictions(predictions, top_k=top_k)

    if filename and len(top_predictions) > 0:
        df_out = pd.DataFrame(
            [(bacterial_name, d1, d2, prob, uncert) for d1, d2, prob, uncert in top_predictions],
            columns=['Bacterial Species', 'Drug 1 SMILES', 'Drug 2 SMILES', 'Synergy Probability', 'Uncertainty']
        )

        if os.path.exists(filename):
            with pd.ExcelWriter(filename, mode='a', if_sheet_exists='overlay') as writer:
                try:
                    existing_df = pd.read_excel(filename, sheet_name='Top_Synergies')
                    startrow = len(existing_df) + 1
                except Exception:
                    startrow = 0
                df_out.to_excel(writer, sheet_name='Top_Synergies', index=False, header=False, startrow=startrow)
        else:
            with pd.ExcelWriter(filename) as writer:
                df_out.to_excel(writer, sheet_name='Top_Synergies', index=False)

    return [(d1, d2, prob, uncert) for d1, d2, prob, uncert in top_predictions]


def predict_top_synergistic_for_all_bacteria(
    model: nn.Module,
    bacteria_set: set,
    candidate_drug_pairs: Optional[List[Tuple[str, str]]],
    node_to_id: Dict[str, int],
    node_features: torch.Tensor,
    top_k: int = 5,
    filename: str = 'top_synergistic_all_GCN.xlsx',
    all_drug_smiles: Optional[List[str]] = None,
    support_edges: Optional[List[List[int]]] = None,
) -> List[Tuple[str, str, str, float, float]]:
    """
    Predict top-k synergistic combinations for all bacteria.
    """
    all_predictions = []
    all_results = []

    for i, bacterial_name in enumerate(sorted(bacteria_set)):
        print(f"Predicting for bacterium {i+1}/{len(bacteria_set)}: {bacterial_name}")
        try:
            if candidate_drug_pairs is None:
                if all_drug_smiles is None:
                    raise ValueError("all_drug_smiles must be provided when candidate_drug_pairs is None")
                bacterium_candidate_pairs = build_bacteria_specific_candidate_pairs(
                    bacterial_name=bacterial_name,
                    all_drug_smiles=all_drug_smiles,
                    node_to_id=node_to_id,
                    support_edges=support_edges,
                )
            else:
                bacterium_candidate_pairs = candidate_drug_pairs

            if len(bacterium_candidate_pairs) == 0:
                print(f"Skipping {bacterial_name}: no candidate pairs available")
                continue

            print(f"  Candidate pairs scored for {bacterial_name}: {len(bacterium_candidate_pairs)}")
            top_synergies = predict_top_synergistic_combinations(
                model,
                bacterial_name,
                bacterium_candidate_pairs,
                node_to_id,
                node_features,
                filename=None,
                top_k=top_k,
                support_edges=support_edges,
            )

            for drug1, drug2, prob, uncert in top_synergies:
                all_predictions.append((bacterial_name, drug1, drug2, prob, uncert))
                all_results.append((bacterial_name, drug1, drug2, prob, uncert))

        except ValueError as e:
            print(f"Error: {e}")

    if filename and all_results:
        df_out = pd.DataFrame(
            all_results,
            columns=['Bacterial Species', 'Drug 1 SMILES', 'Drug 2 SMILES', 'Synergy Probability', 'Uncertainty']
        )
        try:
            if os.path.exists(filename):
                os.remove(filename)

            with pd.ExcelWriter(filename, engine='openpyxl') as writer:
                df_out.to_excel(writer, sheet_name='Top_Synergies', index=False)
            print(f"Successfully wrote {len(all_results)} predictions to {filename}")
        except Exception as e:
            print(f"Error writing predictions to Excel file {filename}: {e}")

    return all_predictions
