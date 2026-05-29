from __future__ import annotations

from typing import Any, Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch_geometric.nn import GCNConv, global_add_pool

from config import config
from sampling import _build_positive_relation_index, build_relation_feature_tensor
from utils import reset_weights

class MoleculeEncoder(nn.Module):
    """
    GCN-based encoder for molecule features.
    """
    def __init__(self, in_features: int, hidden_dim: int, out_dim: int, num_layers: int = 3,
                 dropout: float = 0.2):

        super(MoleculeEncoder, self).__init__()
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.num_layers = num_layers
        self.dropout = dropout

                                                          
        self.input_proj = nn.Linear(in_features, hidden_dim)

                             
        self.convs.append(GCNConv(hidden_dim, hidden_dim))
        self.norms.append(nn.LayerNorm(hidden_dim))

                                   
        for _ in range(num_layers - 1):
            self.convs.append(GCNConv(hidden_dim, hidden_dim))
            self.norms.append(nn.LayerNorm(hidden_dim))

                           
        self.lin = nn.Linear(hidden_dim, out_dim)
        self.global_pool = global_add_pool

    def forward(self, data: Data) -> torch.Tensor:

        x, edge_index = data.x, data.edge_index
        
                                
        x = self.input_proj(x)
        
                                                              
        for i, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            identity = x

                                                                           
            x = conv(x, edge_index)

            x = norm(x)
            x = F.gelu(x)

                                                       
            if i > 0:
                x = x + identity
                
            x = F.dropout(x, p=self.dropout, training=self.training)
        
                                             
        batch = data.batch if hasattr(data, 'batch') else torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        x = self.global_pool(x, batch)
        return self.lin(x)


class TripletHyperedgeAttention(nn.Module):
    """
    Specialized attention mechanism for 3-node hyperedges (drug-drug-bacteria).
    """
    def __init__(self, in_channels: int, hidden_channels: int, dropout: float = 0.1):
        """
        Initialize the TripletHyperedgeAttention module.

        Args:
            in_channels (int): Number of input node features.
            hidden_channels (int): Size of hidden representation.
            dropout (float): Dropout rate.
        """
        super(TripletHyperedgeAttention, self).__init__()
        
                                     
        self.triplet_mlp = nn.Sequential(
            nn.Linear(in_channels * 3, hidden_channels * 2),
            nn.LayerNorm(hidden_channels * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels * 2, hidden_channels)
        )
        
                                                
        self.node_attn = nn.Sequential(
            nn.Linear(in_channels, hidden_channels // 2),
            nn.LayerNorm(hidden_channels // 2),
            nn.GELU(),
            nn.Linear(hidden_channels // 2, 1)
        )
        
                                     
        self.pairwise_drug_mlp = nn.Sequential(
            nn.Linear(in_channels * 2, hidden_channels),
            nn.LayerNorm(hidden_channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, hidden_channels // 2)
        )
        
        self.drug_bacteria_mlp = nn.Sequential(
            nn.Linear(in_channels * 2, hidden_channels),
            nn.LayerNorm(hidden_channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, hidden_channels // 2)
        )
        
                                 
        self.integration_layer = nn.Linear(hidden_channels * 2, hidden_channels)
        
        self.norm = nn.LayerNorm(hidden_channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, nodes: torch.Tensor) -> torch.Tensor:
        """
        Process a 3-node hyperedge with attention.

        Args:
            nodes (torch.Tensor): Node features tensor of shape (3, in_channels).

        Returns:
            torch.Tensor: Hyperedge embedding of shape (hidden_channels,).
        """
                                                                
        device = nodes.device
        
                                            
        attn_scores = self.node_attn(nodes)                 
        
                                                              
        attn_weights = F.softmax(attn_scores / 0.5, dim=0)
        
                                
        weighted_nodes = nodes * attn_weights
        
                                                                
        triplet_features = nodes.flatten().unsqueeze(0)
        triplet_embedding = self.triplet_mlp(triplet_features)
        
                                       
                                                                  
        drug_pair = torch.cat([nodes[0], nodes[1]]).unsqueeze(0)
        drug_pair_embedding = self.pairwise_drug_mlp(drug_pair)
        
                                                                  
        drug1_bact = torch.cat([nodes[0], nodes[2]]).unsqueeze(0)
        drug2_bact = torch.cat([nodes[1], nodes[2]]).unsqueeze(0)
        
        drug1_bact_embedding = self.drug_bacteria_mlp(drug1_bact)
        drug2_bact_embedding = self.drug_bacteria_mlp(drug2_bact)
        
                                              
        drug_bact_embedding = (drug1_bact_embedding + drug2_bact_embedding) / 2
        
                                                     
        combined_embedding = torch.cat([
            triplet_embedding.squeeze(0),
            drug_pair_embedding.squeeze(0),
            drug_bact_embedding.squeeze(0)
        ])
        
                                  
        hedge_embedding = self.integration_layer(combined_embedding)
        
                                                             
        hedge_embedding = hedge_embedding + weighted_nodes.sum(dim=0)
        
        hedge_embedding = self.norm(hedge_embedding)
        hedge_embedding = self.dropout(hedge_embedding)
        
        return hedge_embedding


class HypergraphBlock(nn.Module):
    """
    True node-hyperedge-node message passing for 3-uniform hyperedges.

    Why this block exists:
    - The previous model mainly used hyperedges as local 3-node readout units
    - The diffusion path still relied on pairwise clique expansion
    - That makes the model behave very similarly to an ordinary pairwise graph model

    This block makes hyperedges first-class objects:
    1. Build a learned hyperedge representation from all three members jointly
    2. Send that hyperedge context back to its incident nodes
    3. Return both contextualized node features and explicit hyperedge embeddings

    It is intentionally lightweight because the dataset is not large.
    """
    def __init__(self, channels: int, steps: int = 1, dropout: float = 0.1):
        super(HypergraphBlock, self).__init__()
        self.channels = channels
        self.steps = steps

        self.edge_encoder = nn.Sequential(
            nn.Linear(channels * 2, channels),
            nn.LayerNorm(channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(channels, channels)
        )

        self.node_update = nn.Sequential(
            nn.Linear(channels, channels),
            nn.LayerNorm(channels),
            nn.GELU(),
            nn.Dropout(dropout)
        )

    def forward(self, x: torch.Tensor, hyperedges: List[List[int]]) -> Tuple[torch.Tensor, torch.Tensor]:
        if len(hyperedges) == 0:
            empty_edges = torch.empty((0, self.channels), device=x.device, dtype=x.dtype)
            return x, empty_edges

        device = x.device
        edge_index = torch.tensor(hyperedges, dtype=torch.long, device=device)

        h = x
        latest_edge_repr = None

        for _ in range(self.steps):
            triplet_nodes = h[edge_index]             
            edge_mean = triplet_nodes.mean(dim=1)
            pair_mean = (
                triplet_nodes[:, 0, :] * triplet_nodes[:, 1, :] +
                triplet_nodes[:, 0, :] * triplet_nodes[:, 2, :] +
                triplet_nodes[:, 1, :] * triplet_nodes[:, 2, :]
            ) / 3.0
            triplet_product = triplet_nodes[:, 0, :] * triplet_nodes[:, 1, :] * triplet_nodes[:, 2, :]

            edge_input = torch.cat([edge_mean, pair_mean + triplet_product], dim=-1)
            edge_repr = self.edge_encoder(edge_input)
            latest_edge_repr = edge_repr

            node_messages = torch.zeros_like(h)
            node_counts = torch.zeros((h.size(0), 1), device=device, dtype=h.dtype)
            ones = torch.ones((edge_repr.size(0), 1), device=device, dtype=h.dtype)

            for pos in range(edge_index.size(1)):
                idx = edge_index[:, pos]
                node_messages.index_add_(0, idx, edge_repr)
                node_counts.index_add_(0, idx, ones)

            node_messages = node_messages / node_counts.clamp_min(1.0)
            h = x + self.node_update(node_messages)

        return h, latest_edge_repr


class GraphDiffusion(nn.Module):
    """
    APPNP-style graph diffusion.
    """
    def __init__(self, channels: int, diffusion_steps: int, alpha: float = 0.2):

        super(GraphDiffusion, self).__init__()
        self.channels = channels
        self.diffusion_steps = diffusion_steps

                                                            
        self.alpha = nn.Parameter(torch.tensor(float(alpha), dtype=torch.float32))

    def forward(self, x: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:

        h0 = x
        h = x

                                       
        alpha = torch.clamp(self.alpha, min=0.05, max=0.50)

        for _ in range(self.diffusion_steps):
            h = (1.0 - alpha) * torch.matmul(adjacency, h) + alpha * h0

        return h


class EdgeReadout(nn.Module):

    def __init__(self, in_channels: int, hidden_channels: int,
                 num_classes: int, dropout: float = 0.3):
        super().__init__()

                               
        self.shared = nn.Sequential(
            nn.Linear(in_channels, hidden_channels),
            nn.LayerNorm(hidden_channels),
            nn.GELU(),
            nn.Dropout(dropout)
        )

                           
        self.cls_head = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.LayerNorm(hidden_channels // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels // 2, num_classes)
        )

                                                             
        self.antagonism_detector = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.LayerNorm(hidden_channels // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels // 2, 1)
        )

                                                                                        
        self.interaction_detector = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.LayerNorm(hidden_channels // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels // 2, 1)
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        noise_std = float(config.get("edge_repr_noise_std", 0.0))
        if self.training and noise_std > 0.0:
            x = x + torch.randn_like(x) * noise_std
        if x.dim() == 1:
            x = x.unsqueeze(0)

        shared_repr    = self.shared(x)
        cls_logits     = self.cls_head(shared_repr)            

        ant_score = self.antagonism_detector(shared_repr)                  
        interaction_score = self.interaction_detector(shared_repr)        
        minority_score = ant_score                                        

        return cls_logits, minority_score, interaction_score


class DrugCombinationModel(nn.Module):
    """
    GCN-based hypergraph neural network.

    This model:
    1. Processes node features with GCN-based graph encoding
    2. Propagates information via graph diffusion
    3. Uses a triplet hyperedge processor
    4. Outputs classification and minority detection predictions
    """
    def __init__(self, in_channels: int, hidden_channels: int, num_output_edge: int,
                 diffusion_steps: int, dropout: float = 0.3, 
                 variant: str = 'standard'):

        super(DrugCombinationModel, self).__init__()
        
                                                 
        self.variant = variant
        model_config = self._configure_variant(hidden_channels, diffusion_steps, dropout)
        
                                                
        hidden_channels = model_config['hidden_channels']
        triplet_hidden = model_config['triplet_hidden']
        diffusion_steps = model_config['diffusion_steps']
        dropout = model_config['dropout']
        
                                        
        self.feature_transform = nn.Sequential(
            nn.Linear(in_channels, hidden_channels),
            nn.LayerNorm(hidden_channels),
            nn.GELU(),
            nn.Dropout(dropout)
        )
                                                                  
        self.graph_conv_layers = nn.ModuleList()
        self.graph_conv_norms = nn.ModuleList()

        for _ in range(diffusion_steps):
            self.graph_conv_layers.append(GCNConv(hidden_channels, hidden_channels))
            self.graph_conv_norms.append(nn.LayerNorm(hidden_channels))
            
                                    
        self.diffusion = GraphDiffusion(
            hidden_channels,
            diffusion_steps,
            alpha=config.get("diffusion_alpha", 0.2)
        )
        self.diff_gate = nn.Parameter(
            torch.tensor(float(config.get("diffusion_gate_init", -1.0)), dtype=torch.float32)
        )

                                                            
        self.hypergraph_block = HypergraphBlock(
            hidden_channels,
            steps=config.get("hypergraph_steps", 1),
            dropout=config.get("hypergraph_dropout", 0.1)
        )
        self.hypergraph_gate = nn.Parameter(
            torch.tensor(float(config.get("hypergraph_gate_init", -0.5)), dtype=torch.float32)
        )
        self.hyperedge_context_proj = nn.Linear(hidden_channels, triplet_hidden)
                                                                                                                                                                                                                                              
        relation_feature_dim = int(config.get("relation_feature_dim", 8))
        self.relation_feature_proj = nn.Sequential(
            nn.Linear(relation_feature_dim, triplet_hidden),
            nn.LayerNorm(triplet_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.relation_feature_gate = nn.Parameter(
            torch.tensor(float(config.get("relation_feature_gate_init", -1.25)), dtype=torch.float32)
        )

        self.fusion_norm = nn.LayerNorm(hidden_channels)
        self.fusion_dropout = nn.Dropout(dropout)
        
                                              
        self.triplet_processor = TripletHyperedgeAttention(
            hidden_channels, triplet_hidden, dropout=dropout
        )
        
                                                     
        self.edge_readout = EdgeReadout(
            triplet_hidden, triplet_hidden, num_output_edge, dropout=dropout
        )
        self.register_buffer("class_logit_bias", torch.zeros(num_output_edge, dtype=torch.float32))
        
                                               
        if variant == 'deeper':
            self.additional_layers = nn.ModuleList()
            for _ in range(2):                                         
                self.additional_layers.append(
                    nn.Sequential(
                        nn.Linear(triplet_hidden, triplet_hidden),
                        nn.LayerNorm(triplet_hidden),
                        nn.GELU(),
                        nn.Dropout(dropout),
                    )
                )

        
                                         
        self.apply(reset_weights)

    def _configure_variant(self, base_hidden: int, base_diffusion: int, 
                           base_dropout: float) -> Dict[str, Any]:

                                                                            
        alignment = int(config.get("hidden_size_alignment", 4))
        adjusted_hidden = (base_hidden // alignment) * alignment
        
        if self.variant == 'wider':
                                              
            wider_hidden = 2 * adjusted_hidden
            return {
                'hidden_channels': wider_hidden,
                'triplet_hidden': wider_hidden,
                'diffusion_steps': base_diffusion,
                'dropout': base_dropout
            }
        elif self.variant == 'deeper':
                                             
            return {
                'hidden_channels': adjusted_hidden,
                'triplet_hidden': adjusted_hidden,
                'diffusion_steps': base_diffusion + 1,
                'dropout': base_dropout
            }
        else:              
                                   
            return {
                'hidden_channels': adjusted_hidden,
                'triplet_hidden': adjusted_hidden,
                'diffusion_steps': base_diffusion,
                'dropout': base_dropout
            }

    def forward(self,
                x: torch.Tensor,
                hyperedges: List[List[int]],
                adjacency: torch.Tensor,
                support_edges: Optional[List[List[int]]] = None
               ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                                                     
        device = x.device
        support_relation_index = None
        if config.get("use_relation_support_features", True):
            effective_support_edges = support_edges if support_edges is not None else hyperedges
            if effective_support_edges:
                support_relation_index = _build_positive_relation_index(effective_support_edges)
        
                                 
        x = self.feature_transform(x)
        
                                                                       
        edge_index = adjacency.nonzero().t().contiguous()                         

                                                    
        x_gcn = x
        for i, (graph_conv, norm) in enumerate(zip(self.graph_conv_layers, self.graph_conv_norms)):
                                                        
            identity = x_gcn

                                     
            x_gcn = graph_conv(x_gcn, edge_index)
            x_gcn = norm(x_gcn)
            x_gcn = F.gelu(x_gcn)

                                     
            if i > 0:                                  
                x_gcn = x_gcn + identity

                                    
        x_diffused = self.diffusion(x, adjacency)

                                 
        x_hypergraph, hyperedge_contexts = self.hypergraph_block(x, hyperedges)

                                                                               
        diff_gate = torch.sigmoid(self.diff_gate)
        hyper_gate = torch.sigmoid(self.hypergraph_gate)
        x = x_gcn + diff_gate * x_diffused + hyper_gate * x_hypergraph
        x = self.fusion_norm(x)
        x = self.fusion_dropout(x)
        
        edge_class_outputs = []
        edge_minority_outputs = []
        edge_interaction_outputs = []
        
                                          
        for edge_idx, hedge in enumerate(hyperedges):
                                                                                        
            nodes = torch.tensor(hedge, dtype=torch.long, device=device)
            node_features = x[nodes]                               
            
                                      
            hedge_embedding = self.triplet_processor(node_features)

                                                                                    
            if hyperedge_contexts is not None and edge_idx < hyperedge_contexts.size(0):
                hedge_embedding = hedge_embedding + self.hyperedge_context_proj(hyperedge_contexts[edge_idx])
            
                                                             
            if hasattr(self, 'additional_layers'):
                for layer in self.additional_layers:
                    residual = hedge_embedding
                    hedge_embedding = layer(hedge_embedding) + residual
            
                                                                                
            if config.get("use_relation_support_features", True):
                rel_feat = build_relation_feature_tensor(
                    [hedge],
                    support_relation_index,
                    device=device,
                    dtype=hedge_embedding.dtype
                ).squeeze(0)
                rel_gate = torch.sigmoid(self.relation_feature_gate) * float(config.get("relation_feature_max_scale", 0.35))
                hedge_embedding = hedge_embedding + rel_gate * self.relation_feature_proj(rel_feat)

                                           
            try:
                cls_out, minority_out, interaction_out = self.edge_readout(hedge_embedding)

                edge_class_outputs.append(cls_out)

                edge_minority_outputs.append(minority_out)

                edge_interaction_outputs.append(interaction_out)
            except Exception as e:
                                   
                print(f"Error processing hedge: {e}")
                print(f"Hedge embedding shape: {hedge_embedding.shape}")
                                                     
                continue

                                            
        if edge_class_outputs:
            try:
                edge_class_outputs = torch.cat(edge_class_outputs, dim=0)
                edge_minority_outputs = torch.cat(edge_minority_outputs, dim=0)
                edge_interaction_outputs = torch.cat(edge_interaction_outputs, dim=0)
            except RuntimeError as e:
                                                              
                print(f"Warning: {e}. Attempting dimension alignment...")
                
                                                                 
                batch_size = len(edge_class_outputs)
                if batch_size > 0:
                                                                  
                    num_classes = edge_class_outputs[0].size(-1)
                    
                                                           
                    aligned_class_outputs = torch.zeros(batch_size, num_classes, device=device)
                    aligned_minority_outputs = torch.zeros(batch_size, 1, device=device)
                    aligned_interaction_outputs = torch.zeros(batch_size, 1, device=device)

                                                       
                    for i, (cls_out, min_out, int_out) in enumerate(zip(edge_class_outputs, edge_minority_outputs, edge_interaction_outputs)):
                                                                   
                        if cls_out.dim() == 1:
                            cls_out = cls_out.unsqueeze(0)
                        if min_out.dim() == 1:
                            min_out = min_out.unsqueeze(0)
                        if int_out.dim() == 1:
                            int_out = int_out.unsqueeze(0)

                                                 
                        aligned_class_outputs[i] = cls_out
                        aligned_minority_outputs[i] = min_out
                        aligned_interaction_outputs[i] = int_out

                    edge_class_outputs = aligned_class_outputs
                    edge_minority_outputs = aligned_minority_outputs
                    edge_interaction_outputs = aligned_interaction_outputs
        else:
                                              
            edge_class_outputs = torch.empty(0, self.edge_readout.cls_head[-1].out_features, device=device)
            edge_minority_outputs = torch.empty(0, 1, device=device)
            edge_interaction_outputs = torch.empty(0, 1, device=device)

        if edge_class_outputs.numel() > 0:
            edge_class_outputs = edge_class_outputs + self.class_logit_bias.to(
                device=edge_class_outputs.device,
                dtype=edge_class_outputs.dtype
            ).view(1, -1)

        return edge_class_outputs, edge_minority_outputs, edge_interaction_outputs


def instantiate_model(node_features: torch.Tensor, model_variant: str = 'standard') -> Tuple[nn.Module, optim.Optimizer, Any]:
    """
    Instantiate the model, optimizer, and learning rate scheduler with class-specific learning rates.
    """
    model = DrugCombinationModel(
        in_channels=node_features.size(1),
        hidden_channels=config["hidden_channels"],
        num_output_edge=config["num_output_edge"],
        diffusion_steps=config["diffusion_steps"],
        dropout=config["dropout"],
        variant=model_variant
    ).to(config["device"])
    
                                                     
    if config.get("use_class_specific_lr", True):
                                       
        param_groups = [
                                                                 
            {
                'params': list(model.feature_transform.parameters()) + 
                          list(model.graph_conv_layers.parameters()) +
                          list(model.graph_conv_norms.parameters()) +
                          list(model.diffusion.parameters()) +
                          list(model.hypergraph_block.parameters()) +
                          list(model.hyperedge_context_proj.parameters()) +
                          list(model.fusion_norm.parameters()) +
                          [model.diff_gate, model.hypergraph_gate],
                'lr': config["learning_rate"] * config.get("backbone_lr_multiplier", 0.5),
                'name': 'backbone'
            },
                                                        
            {
                'params': model.triplet_processor.parameters(),
                'lr': config["learning_rate"],
                'name': 'triplet_processor'
            },
                                                                       
            {
                'params': model.edge_readout.cls_head.parameters(),
                'lr': config["learning_rate"],
                'name': 'classification_head'
            },
                                                                        
            {
                'params': model.edge_readout.antagonism_detector.parameters(),
                'lr': config["learning_rate"] * config.get("minority_lr_multiplier", 2.0),
                'name': 'minority_detector'
            },
                                                            
            {
                'params': model.edge_readout.shared.parameters(),
                'lr': config["learning_rate"],
                'name': 'shared_representation'
            }
        ]
        
                                             
        if hasattr(model, 'additional_layers'):
            param_groups.append({
                'params': model.additional_layers.parameters(),
                'lr': config["learning_rate"],
                'name': 'additional_layers'
            })

        
                                         
        optimizer = AdamW(
            param_groups,
            weight_decay=config["weight_decay"],
            amsgrad=True                                                    
        )
    else:
                                                                  
        optimizer = AdamW(
            model.parameters(), 
            lr=config["learning_rate"], 
            weight_decay=config["weight_decay"],
            amsgrad=True
        )
    
                                                                               
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode='max',
        factor=float(config.get("lr_plateau_factor", 0.5)),
        patience=int(config.get("lr_plateau_patience", 4)),
        threshold=float(config.get("lr_plateau_threshold", 0.002)),
        min_lr=config["learning_rate"] * 0.05
    )
    
    return model, optimizer, scheduler


