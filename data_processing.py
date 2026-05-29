from __future__ import annotations

import os
import random
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from matplotlib.patches import Ellipse, Patch
from rdkit import Chem
from torch_geometric.data import Data

from config import config
from model import MoleculeEncoder
from sampling import generate_negative_samples

def smiles_to_graph(smiles: str) -> Data:
    """
    Convert a SMILES string to a molecular graph with features.

    Args:
        smiles (str): SMILES representation of a molecule.

    Returns:
        Data: PyTorch Geometric Data with node features, edge indices and attributes.

    Raises:
        ValueError: If the SMILES string is invalid.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")

                                                                        
    atom_features = []
    for atom in mol.GetAtoms():
        features = [
            atom.GetAtomicNum() / 118.0,                            
            atom.GetDegree() / 10.0,                         
            atom.GetFormalCharge() / 8.0,                     
            atom.GetExplicitValence() / 8.0,                      
            int(atom.GetIsAromatic()),                      
            int(atom.IsInRing()),                    
            atom.GetTotalNumHs() / 8.0,                               
            int(atom.GetChiralTag()) / 4.0,                        
            int(atom.GetHybridization()) / 7.0,                            
            int(atom.GetImplicitValence()) / 8.0                               
        ]
        atom_features.append(features)

                       
    if not atom_features:
                                    
        return Data(
            x=torch.zeros((1, 10), dtype=torch.float),
            edge_index=torch.zeros((2, 0), dtype=torch.long)
        )

    x = torch.tensor(atom_features, dtype=torch.float)

                                     
    edge_indices = [[], []]
    edge_features = []
    
    for bond in mol.GetBonds():
        start_idx = bond.GetBeginAtomIdx()
        end_idx = bond.GetEndAtomIdx()
        
        edge_indices[0].extend([start_idx, end_idx])
        edge_indices[1].extend([end_idx, start_idx])
        
                                           
        bond_type = float(bond.GetBondTypeAsDouble()) / 3.0
        is_in_ring = int(bond.IsInRing())
        is_aromatic = int(bond.GetIsAromatic())
        
        edge_feat = [bond_type, is_in_ring, is_aromatic]
        edge_features.extend([edge_feat, edge_feat])                           

    edge_index = torch.tensor(edge_indices, dtype=torch.long)
    
    if edge_features:
        edge_attr = torch.tensor(edge_features, dtype=torch.float)
        return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
    else:
        return Data(x=x, edge_index=edge_index)


def show_graph_info(
    node_to_id: Dict[str, int],
    hyperedges: List[List[int]],
    edge_scores_tensor: torch.Tensor,
    bacteria_set: set
):
    """
    Display statistics about the hypergraph structure and interaction types.

    Args:
        node_to_id (Dict[str, int]): Mapping from node identifier to node index.
        hyperedges (List[List[int]]): List of hyperedges.
        edge_scores_tensor (torch.Tensor): Tensor with synergy scores.
        bacteria_set (set): Set of node names identified as bacteria.
    """
    num_drugs = sum(1 for node in node_to_id if node not in bacteria_set)
    num_bacteria = len(bacteria_set)
    num_nodes = len(node_to_id)
    num_hyperedges = len(hyperedges)

    print("===== Graph Information =====")
    print(f"Total Nodes: {num_nodes}")
    print(f" - Drugs: {num_drugs}")
    print(f" - Bacteria: {num_bacteria}")
    print(f"Total 3-Node Hyperedges: {num_hyperedges}")

                                       
    interaction_types = edge_scores_tensor.cpu().numpy()
    unique, counts = np.unique(interaction_types, return_counts=True)
    interaction_distribution = dict(zip(unique, counts))

                                                            
    interaction_labels = {
        1.0: 'Synergy',
        -1.0: 'Antagonism',
        0.0: 'Non-interaction'
    }
    
    print("\nInteraction Type Distribution:")
    for score, count in interaction_distribution.items():
        label = interaction_labels.get(score, 'Unknown')
        print(f" - {label}: {count}")
    
                                   
    total_edges = sum(counts)
    max_count = max(counts)
    min_count = min(counts)
    imbalance_ratio = max_count / min_count if min_count > 0 else float('inf')
    
    print(f"\nClass Imbalance Statistics:")
    print(f" - Max/Min Ratio: {imbalance_ratio:.2f}")
    print(f" - Majority Class: {interaction_labels.get(unique[np.argmax(counts)], 'Unknown')} ({max_count/total_edges*100:.1f}%)")
    print(f" - Minority Class: {interaction_labels.get(unique[np.argmin(counts)], 'Unknown')} ({min_count/total_edges*100:.1f}%)")


def visualize_hypergraph(
    node_to_id: Dict[str, int],
    hyperedges: List[List[int]],
    bacteria_set: set = None,
    figsize: Tuple[int, int] = None,
    max_edges: int = None
):
    """
    Visualize the hypergraph using NetworkX.

    Args:
        node_to_id (Dict[str, int]): Mapping from node identifier to node index.
        hyperedges (List[List[int]]): List of hyperedges.
        bacteria_set (set): Set of node names identified as bacteria.
        figsize (Tuple[int, int]): Figure size (defaults to config setting).
        max_edges (int): Maximum number of edges to visualize (defaults to all).
    """
    G = nx.Graph()
    id_to_node = {idx: node for node, idx in node_to_id.items()}

                                              
    if figsize is None:
        figsize = config.get("visualization_figsize", (15, 15))
    
                                                
    if max_edges is None:
        max_edges = config.get("max_edges_to_visualize", None)

                                                            
    drug_counter = 1
    bact_counter = 1
    labels_map = {}
    node_type_map = {}

    for idx, node in id_to_node.items():
        if bacteria_set and node in bacteria_set:
            labels_map[idx] = f"B{bact_counter}"
            bact_counter += 1
            node_type_map[idx] = 'Bacteria'
        else:
            labels_map[idx] = f"D{drug_counter}"
            drug_counter += 1
            node_type_map[idx] = 'Drug'
        G.add_node(idx)

                                                                            
    drug_drug_edges = []
    drug_bacteria_edges = []
    
                                                          
    edge_sample = hyperedges
    if max_edges is not None and len(hyperedges) > max_edges:
        edge_sample = random.sample(hyperedges, max_edges)
        print(f"Note: Visualizing a random sample of {max_edges} edges out of {len(hyperedges)}")
    else:
        print(f"Visualizing all {len(hyperedges)} edges")
    
    for hedge in edge_sample:
        for i in range(len(hedge)):
            for j in range(i + 1, len(hedge)):
                n1 = hedge[i]
                n2 = hedge[j]
                G.add_edge(n1, n2)
                if node_type_map[n1] == 'Drug' and node_type_map[n2] == 'Drug':
                    drug_drug_edges.append((n1, n2))
                else:
                    drug_bacteria_edges.append((n1, n2))

                                                     
    if len(G) > 100:
        pos = nx.kamada_kawai_layout(G)
    else:
        pos = nx.spring_layout(G, k=1.0, iterations=50, seed=config["seed"])
        
    plt.figure(figsize=figsize)
    plt.title("Drug-Bacteria Hypergraph (Induced Pairwise View)")

                                                                                  
    edge_alpha = min(1.0, 10.0 / (len(G.edges) ** 0.5)) if G.edges else 0.5
    edge_width = config.get("visualization_edge_width", 0.7)
    
    nx.draw_networkx_edges(G, pos, edgelist=drug_drug_edges, edge_color='blue', 
                          alpha=edge_alpha, width=edge_width)
    nx.draw_networkx_edges(G, pos, edgelist=drug_bacteria_edges, edge_color='green', 
                          alpha=edge_alpha, width=edge_width)

                                         
    node_size = config.get("visualization_node_size", 100)
    ax = plt.gca()
    for node, (x, y) in pos.items():
        node_color = 'orange' if node_type_map[node] == 'Drug' else 'red'
        ellipse = Ellipse((x, y), width=0.05, height=0.03, edgecolor='black',
                         facecolor=node_color, alpha=0.6)
        ax.add_patch(ellipse)
        plt.text(x, y, labels_map[node], ha='center', va='center',
                fontsize=8, fontweight='bold')

                   
    legend_elements = [
        Patch(facecolor='orange', edgecolor='black', label='Drug Node'),
        Patch(facecolor='red', edgecolor='black', label='Bacteria Node'),
        Patch(facecolor='blue', edgecolor='blue', label='Drug-Drug Edge'),
        Patch(facecolor='green', edgecolor='green', label='Drug-Bacteria Edge'),
    ]
    plt.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(1, 1))
    plt.axis('off')
    plt.tight_layout()
    plt.show()


def normalize_node_name(name: Any) -> str:
    if pd.isna(name):
        return ""
    return " ".join(str(name).split())


def load_peptide_smiles_set(filepath: str) -> set:
    
    print(f"Loading peptide SMILES reference from {filepath}...")
    peptide_df = pd.read_excel(filepath)

    smiles_col = None
    for candidate in ["SMILES", "smiles", "Peptide_SMILES", "Peptide SMILES"]:
        if candidate in peptide_df.columns:
            smiles_col = candidate
            break

    if smiles_col is None:
        raise ValueError(
            "Could not find a SMILES column in the peptide reference file. "
            f"Available columns: {list(peptide_df.columns)}"
        )

    peptide_smiles = {
        str(smiles).strip()
        for smiles in peptide_df[smiles_col].dropna().tolist()
        if str(smiles).strip()
    }

    print(f"Loaded {len(peptide_smiles)} peptide SMILES entries for pair-type stratification")
    return peptide_smiles


def classify_interaction_pair_type(
    drug_1_smiles: Any,
    drug_2_smiles: Any,
    peptide_smiles_set: set
) -> str:
    """
    Classify a drug pair as AMP-AMP, AMP- Conv Antibiotic, or Conv Antibiotic-Conv Antibiotic
    using the peptide SMILES reference list.
    """
    drug_1_smiles = str(drug_1_smiles).strip() if pd.notna(drug_1_smiles) else ""
    drug_2_smiles = str(drug_2_smiles).strip() if pd.notna(drug_2_smiles) else ""

    drug_1_is_peptide = drug_1_smiles in peptide_smiles_set
    drug_2_is_peptide = drug_2_smiles in peptide_smiles_set

    if drug_1_is_peptide and drug_2_is_peptide:
        return "AMP-AMP"
    if drug_1_is_peptide or drug_2_is_peptide:
        return "AMP-Antibiotic"
    return "Antibiotic-Antibiotic"


def classify_edge_pair_type(
    edge: List[int],
    id_to_node: Dict[int, str],
    peptide_smiles_set: set
) -> str:
    """
    Determine the interaction pair type for a 3-node edge using the first two
    nodes (the drug SMILES nodes).
    """
    drug_1_smiles = id_to_node[edge[0]]
    drug_2_smiles = id_to_node[edge[1]]
    return classify_interaction_pair_type(drug_1_smiles, drug_2_smiles, peptide_smiles_set)


def sanitize_taxonomy_matrix(tax_matrix: pd.DataFrame, bacteria_list: List[str]) -> pd.DataFrame:
        
    tax_matrix = tax_matrix.copy()
    tax_matrix.index = tax_matrix.index.map(normalize_node_name)
    tax_matrix.columns = tax_matrix.columns.map(normalize_node_name)

    duplicate_rows = tax_matrix.index[tax_matrix.index.duplicated()].tolist()
    duplicate_cols = tax_matrix.columns[tax_matrix.columns.duplicated()].tolist()
    if duplicate_rows or duplicate_cols:
        raise ValueError(
            f"Duplicate taxonomy labels detected. "
            f"Duplicate rows: {duplicate_rows[:10]}, duplicate cols: {duplicate_cols[:10]}"
        )

    missing_rows = sorted(set(bacteria_list) - set(tax_matrix.index))
    missing_cols = sorted(set(bacteria_list) - set(tax_matrix.columns))
    if missing_rows or missing_cols:
        raise ValueError(
            "Bacteria missing from taxonomy matrix. "
            f"Missing rows (first 20): {missing_rows[:20]} | "
            f"Missing cols (first 20): {missing_cols[:20]}"
        )

    tax_distance_submatrix = tax_matrix.loc[bacteria_list, bacteria_list].apply(
        pd.to_numeric, errors="coerce"
    )

    if tax_distance_submatrix.isna().any().any():
        nan_locations = np.argwhere(tax_distance_submatrix.isna().values)
        first_nan = nan_locations[0].tolist() if len(nan_locations) else None
        raise ValueError(
            f"NaN values found in taxonomy matrix after alignment. First NaN position: {first_nan}"
        )

    values = tax_distance_submatrix.values.astype(np.float32)
    if not np.allclose(values, values.T, atol=1e-6):
        raise ValueError("Taxonomy matrix is not symmetric after alignment.")

    np.fill_diagonal(values, 0.0)
    tax_distance_submatrix.iloc[:, :] = values
    return tax_distance_submatrix


def build_taxonomy_similarity_tensor(tax_distance_submatrix: pd.DataFrame) -> torch.Tensor:
    """
    Convert distances into a sparse similarity matrix used to create bacteria-bacteria
    message-passing edges.
    """
    distances = tax_distance_submatrix.values.astype(np.float32)
    temperature = max(float(config.get("taxonomy_temperature", 2.0)), 1e-6)

    similarity = np.exp(-distances / temperature).astype(np.float32)
    np.fill_diagonal(similarity, 0.0)

    threshold = float(config.get("taxonomy_similarity_threshold", 0.0))
    if threshold > 0:
        similarity[similarity < threshold] = 0.0

    top_k = int(config.get("taxonomy_top_k", 0) or 0)
    if top_k > 0 and similarity.shape[0] > top_k:
        pruned = np.zeros_like(similarity, dtype=np.float32)
        for i in range(similarity.shape[0]):
            row = similarity[i].copy()
            row[i] = 0.0
            positive_idx = np.flatnonzero(row > 0)
            if len(positive_idx) == 0:
                continue
            if len(positive_idx) > top_k:
                top_idx = positive_idx[np.argpartition(row[positive_idx], -top_k)[-top_k:]]
            else:
                top_idx = positive_idx
            pruned[i, top_idx] = row[top_idx]
        similarity = np.maximum(pruned, pruned.T)

    return torch.tensor(similarity, dtype=torch.float32)


def load_and_preprocess_data(filepath: str, generate_negative_samples: bool = False, 
                             existing_edges_set: set = None) -> Tuple:

    print(f"Loading data from {filepath}...")
    df = pd.read_excel(filepath)
    required_columns = {'Drug_1_SMILES', 'Drug_2_SMILES', 'Drug_1', 'Drug_2', 'Target Species', 'Interaction Type'}
    if not required_columns.issubset(df.columns):
        missing = required_columns - set(df.columns)
        raise ValueError(f"Missing required columns in data: {missing}")

                                                                            
    for col in ['Drug_1_SMILES', 'Drug_2_SMILES', 'Drug_1', 'Drug_2', 'Interaction Type']:
        df[col] = df[col].apply(lambda x: x.strip() if isinstance(x, str) else x)
    df['Interaction Type'] = df['Interaction Type'].replace({
        'Indifference': 'Indifferent',
        'Non-interaction': 'Indifferent',
        'Non-Interaction': 'Indifferent',
    })
    df['Target Species'] = df['Target Species'].apply(
        lambda x: normalize_node_name(x) if isinstance(x, str) or pd.notna(x) else x
    )

                                   
    tax_matrix = pd.read_excel(config["taxonomy_matrix_path"], index_col=0)
    print(f"Loaded taxonomy matrix with shape {tax_matrix.shape}")

                                
    smiles_to_name = {}
    if 'Drug_1_SMILES' in df.columns and 'Drug_1' in df.columns:
        for _, row in df.iterrows():
            smiles = row['Drug_1_SMILES']
            name = row['Drug_1']
            smiles_to_name[smiles] = name
    if 'Drug_2_SMILES' in df.columns and 'Drug_2' in df.columns:
        for _, row in df.iterrows():
            smiles = row['Drug_2_SMILES']
            name = row['Drug_2']
            smiles_to_name[smiles] = name

                                                                                                    
    before_filter = len(df)
    kept_interactions = ['Synergy', 'Antagonism', 'Indifferent']
    df = df[df['Interaction Type'].isin(kept_interactions)].copy()
    after_filter = len(df)
    print(
        f"Filtered out {before_filter - after_filter} rows outside "
        f"{kept_interactions}, {after_filter} remaining"
    )

                                       
    drugs_smiles = set(df['Drug_1_SMILES'].dropna().unique()).union(set(df['Drug_2_SMILES'].dropna().unique()))
    bacteria_set = set(df['Target Species'].dropna().map(normalize_node_name).unique())
    bacteria_list = sorted(list(bacteria_set))

                                                                            
    tax_distance_submatrix = sanitize_taxonomy_matrix(tax_matrix, bacteria_list)
    taxonomy_similarity = build_taxonomy_similarity_tensor(tax_distance_submatrix)
    bacteria_node_ids_sorted = []                                      

    print(
        f"Taxonomy aligned for {len(bacteria_list)} bacteria. "
        f"Similarity edges retained: {(taxonomy_similarity > 0).sum().item()}"
    )

                                                          
    all_nodes = sorted(list(drugs_smiles)) + bacteria_list
    node_to_id = {node: idx for idx, node in enumerate(all_nodes)}

                                      
    molecule_encoder = MoleculeEncoder(
        in_features=10, 
        hidden_dim=64, 
        out_dim=config["in_channels"], 
        num_layers=3,
        dropout=config.get("molecule_encoder_dropout", 0.1)
    ).to(config["device"])
    molecule_encoder.eval()

    if config["molecule_encoder_pretrained"]:
        if os.path.exists(config["molecule_encoder_path"]):
            molecule_encoder.load_state_dict(
                torch.load(config["molecule_encoder_path"], map_location=config["device"])
            )
            print("Loaded pre-trained MoleculeEncoder.")
        else:
            print(f"Pre-trained MoleculeEncoder not found at {config['molecule_encoder_path']}. Using random weights.")

                            
    print("Creating molecular embeddings for drugs...")
    node_initial_features = []
    successful_conversions = 0
    total_drugs = len(drugs_smiles)

    with torch.no_grad():
        for node in all_nodes:
            if node in drugs_smiles:
                try:
                    data_graph = smiles_to_graph(node)
                    data_graph = data_graph.to(config["device"])
                    feat = molecule_encoder(data_graph).squeeze(0)
                    successful_conversions += 1
                except Exception as e:
                    print(f"Error processing {node}: {e}")
                    feat = torch.randn(config["in_channels"], device=config["device"])
            else:
                                                                            
                feat = torch.zeros(config["in_channels"], device=config["device"])
            node_initial_features.append(feat)

    print(f"Successfully converted {successful_conversions} / {total_drugs} drug SMILES to embeddings.")
    node_features = torch.stack(node_initial_features).to(config["device"])

                                                                    
    node_types = torch.zeros(node_features.size(0), dtype=torch.long, device=config["device"])
    node_types[len(drugs_smiles):] = 1
    node_type_one_hot = F.one_hot(node_types, num_classes=2).float().to(config["device"])

                                         
    print("Adding taxonomic features for bacteria nodes...")
    tax_dim = len(bacteria_list)
    tax_features = torch.zeros((len(all_nodes), tax_dim), device=config["device"])
    bacteria_node_ids_sorted = [node_to_id[node] for node in bacteria_list]

    for node_id, bact_name in zip(bacteria_node_ids_sorted, bacteria_list):
        vals = tax_distance_submatrix.loc[bact_name].values
        tax_features[node_id] = torch.tensor(vals, dtype=torch.float32, device=config["device"])

                                                                                  
    bacteria_index_tensor = torch.tensor(bacteria_node_ids_sorted, dtype=torch.long, device=config["device"])
    bact_tax = tax_features[bacteria_index_tensor]
    tax_mean = bact_tax.mean(dim=0, keepdim=True)
    tax_std = bact_tax.std(dim=0, keepdim=True) + 1e-6
    tax_features[bacteria_index_tensor] = (bact_tax - tax_mean) / tax_std

                                                                               
                                                                               
    config["_taxonomy_similarity_matrix"] = taxonomy_similarity.clone().detach().cpu()
    config["_taxonomy_bacteria_node_ids"] = bacteria_node_ids_sorted
    print("Successfully loaded taxonomic features for all bacteria nodes.")

                                                                                          
    node_features = torch.cat([node_features, node_type_one_hot, tax_features], dim=1)
    config["in_channels"] = node_features.size(1)
    print(f"Final node feature dimension: {config['in_channels']}")

                                                                       
    interaction_encoding = {
        'Synergy': 1.0,
        'Antagonism': -1.0,
        'Indifferent': 0.0,
        'Non-interaction': 0.0,
    }

                                                              
    all_3node_edges = []
    edge_scores = []
    
    if existing_edges_set is None:
        existing_edges_set = set()
    
    print("Building hyperedges...")
    for _, row in df.iterrows():
        interaction = row['Interaction Type']
        if interaction not in interaction_encoding:
            continue                          
            
        d1_smiles = row['Drug_1_SMILES']
        d2_smiles = row['Drug_2_SMILES']
        bact_species = row['Target Species']

        d1 = node_to_id.get(d1_smiles, None)
        d2 = node_to_id.get(d2_smiles, None)
        bact = node_to_id.get(bact_species, None)
        
        if d1 is None or d2 is None or bact is None:
            continue

        edge = sorted([d1, d2]) + [bact]
        edge_tuple = tuple(edge)
        existing_edges_set.add(edge_tuple)
        
        all_3node_edges.append(edge)
        edge_scores.append(interaction_encoding[interaction])

                                                                        
    real_observed_edges_set = set(existing_edges_set)
    config["_real_observed_edge_tuples"] = set(real_observed_edges_set)

                            
    num_real_samples = len(all_3node_edges)
    num_synergy = sum(1 for score in edge_scores if score == 1.0)
    num_antagonism = sum(1 for score in edge_scores if score == -1.0)
    num_indifferent = sum(1 for score in edge_scores if score == 0.0)

    print(
        f"Observed samples: {num_real_samples} "
        f"(Synergy: {num_synergy}, Antagonism: {num_antagonism}, Indifferent: {num_indifferent})"
    )

                                                     
                                                                               
                                                    
    if generate_negative_samples:
        drug_indices = [node_to_id[node] for node in drugs_smiles]
        bacteria_indices = [node_to_id[node] for node in bacteria_set]

        num_negative_samples = int(num_real_samples * config["negative_sampling_ratio"])

        print(
            f"Generating {num_negative_samples} synthetic negative samples using "
            f"{config['negative_sampling_strategy']} strategy..."
        )

        negative_edges = generate_negative_samples(
            all_3node_edges=all_3node_edges,
            node_features=node_features,
            drug_indices=drug_indices,
            bacteria_indices=bacteria_indices,
            num_negative_samples=num_negative_samples,
            existing_edges_set=existing_edges_set,
            strategy=config["negative_sampling_strategy"]
        )

        for neg_edge in negative_edges:
            all_3node_edges.append(neg_edge)
            edge_scores.append(0.0)                         

        print(f"Total edges after negative sampling: {len(all_3node_edges)}")
        print(
            "Class distribution after adding synthetic negatives: "
            f"Synergy={num_synergy}, Antagonism={num_antagonism}, "
            f"Verified Non-interaction={num_indifferent}, Synthetic Non-interaction={len(negative_edges)}"
        )
    else:
        drug_indices = [node_to_id[node] for node in drugs_smiles]
        bacteria_indices = [node_to_id[node] for node in bacteria_set]

    edge_scores_tensor = torch.tensor(edge_scores, dtype=torch.float, device=config["device"])

                                                                      
    node_labels = [-1 for _ in all_nodes]               
    node_labels_tensor = torch.tensor(node_labels, dtype=torch.long, device=config["device"])

    return (
        node_to_id,
        node_features,
        all_3node_edges,
        edge_scores_tensor,
        node_labels_tensor,
        bacteria_set,
        smiles_to_name,
        drug_indices,
        bacteria_indices,
        existing_edges_set
    )


def construct_dynamic_adjacency_matrix(
    num_nodes: int,
    hyperedges: List[List[int]],
    device: torch.device
) -> torch.Tensor:
    """
    Construct a weighted adjacency matrix from triplet hyperedges.
    """
    adjacency = torch.zeros((num_nodes, num_nodes), device=device, dtype=torch.float32)

    drug_drug_weight = float(config.get("adjacency_drug_drug_weight", 0.3))
    drug_bacteria_weight = float(config.get("adjacency_drug_bacteria_weight", 1.0))
    taxonomy_weight = float(config.get("adjacency_taxonomy_weight", 0.8))

    for hedge in hyperedges:
        if len(hedge) != 3:
            continue

        d1, d2, bact = hedge

                                 
        adjacency[d1, d2] += drug_drug_weight
        adjacency[d2, d1] += drug_drug_weight

                                     
        adjacency[d1, bact] += drug_bacteria_weight
        adjacency[bact, d1] += drug_bacteria_weight
        adjacency[d2, bact] += drug_bacteria_weight
        adjacency[bact, d2] += drug_bacteria_weight

                                                                                 
                                                                 
    taxonomy_similarity = config.get("_taxonomy_similarity_matrix", None)
    taxonomy_bacteria_node_ids = config.get("_taxonomy_bacteria_node_ids", None)

    if (
        taxonomy_similarity is not None
        and taxonomy_bacteria_node_ids is not None
        and len(taxonomy_bacteria_node_ids) > 0
        and taxonomy_weight > 0
    ):
        tax_block = taxonomy_similarity.to(device=device, dtype=torch.float32)
        bact_idx = torch.tensor(taxonomy_bacteria_node_ids, dtype=torch.long, device=device)
        adjacency[bact_idx[:, None], bact_idx[None, :]] += taxonomy_weight * tax_block

                    
    adjacency = adjacency + torch.eye(num_nodes, device=device, dtype=torch.float32)

                                                  
    degree = adjacency.sum(dim=1)
    degree_inv_sqrt = degree.pow(-0.5)
    degree_inv_sqrt[torch.isinf(degree_inv_sqrt)] = 0.0

    adjacency = degree_inv_sqrt.unsqueeze(1) * adjacency * degree_inv_sqrt.unsqueeze(0)

    return adjacency


def synergy_score_to_label(score_val: float) -> int:

    if score_val == 1.0:
        return 0           
    elif score_val == -1.0:
        return 1              
    elif score_val == 0.0:
        return 2                   
    else:
        return -1
