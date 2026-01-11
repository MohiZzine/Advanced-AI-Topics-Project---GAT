# Location: src/models/gcn_layer.py
"""
Graph Convolutional Layer

Implements the GCN layer from:
"Semi-Supervised Classification with Graph Convolutional Networks" 
(Kipf & Welling, ICLR 2017)

GCN uses FIXED aggregation (normalized sum of neighbors) - no learned attention.
Formula: H' = σ(D^(-1/2) A D^(-1/2) H W)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class GraphConvolution(nn.Module):
    """
    Single Graph Convolutional Layer.
    
    Unlike GAT, GCN uses FIXED weights for aggregation based on node degrees.
    All neighbors contribute equally (normalized by degree).
    
    Args:
        in_features: Number of input features
        out_features: Number of output features
        use_bias: Whether to add bias
    """
    
    def __init__(
        self,
        in_features: int,
        out_features: int,
        use_bias: bool = True
    ):
        super().__init__()
        
        self.in_features = in_features
        self.out_features = out_features
        
        # Learnable weight matrix
        self.weight = nn.Parameter(torch.empty(in_features, out_features))
        
        if use_bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter('bias', None)
        
        self._init_parameters()
    
    def _init_parameters(self):
        """Initialize with Xavier uniform."""
        nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)
    
    def forward(
        self, 
        node_features: torch.Tensor, 
        edge_index: torch.Tensor,
        edge_weight: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass with fixed aggregation.
        
        Args:
            node_features: (N, in_features) node feature matrix
            edge_index: (2, E) edge indices
            edge_weight: Optional (E,) edge weights (for normalized adjacency)
            
        Returns:
            (N, out_features) output features
        """
        num_nodes = node_features.shape[0]
        src_indices = edge_index[0]
        dst_indices = edge_index[1]
        
        # Step 1: Linear transformation
        transformed = node_features @ self.weight  # (N, out_features)
        
        # Step 2: Compute normalization (fixed, not learned!)
        if edge_weight is None:
            edge_weight = self._compute_gcn_norm(edge_index, num_nodes, node_features.device)
        
        # Step 3: Aggregate with fixed weights
        # Gather source node features
        src_features = transformed.index_select(0, src_indices)  # (E, out_features)
        
        # Weight by normalization factor
        weighted_features = src_features * edge_weight.unsqueeze(-1)  # (E, out_features)
        
        # Scatter-add to target nodes
        output = torch.zeros(
            num_nodes, self.out_features,
            device=node_features.device, dtype=node_features.dtype
        )
        
        dst_indices_expanded = dst_indices.unsqueeze(-1).expand_as(weighted_features)
        output.scatter_add_(0, dst_indices_expanded, weighted_features)
        
        # Step 4: Add bias
        if self.bias is not None:
            output = output + self.bias
        
        return output
    
    def _compute_gcn_norm(
        self, 
        edge_index: torch.Tensor, 
        num_nodes: int,
        device: torch.device
    ) -> torch.Tensor:
        """
        Compute GCN normalization: 1 / sqrt(deg_src * deg_dst)
        
        This is the FIXED aggregation scheme - no learning involved!
        """
        src_indices = edge_index[0]
        dst_indices = edge_index[1]
        
        # Compute degrees
        degree = torch.zeros(num_nodes, device=device)
        degree.scatter_add_(0, dst_indices, torch.ones_like(dst_indices, dtype=torch.float))
        
        # Inverse square root of degrees
        deg_inv_sqrt = degree.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0
        
        # Normalization for each edge: 1/sqrt(d_i) * 1/sqrt(d_j)
        norm = deg_inv_sqrt[src_indices] * deg_inv_sqrt[dst_indices]
        
        return norm


class GraphConvolutionSimple(nn.Module):
    """
    Simplified GCN layer using mean aggregation.
    
    Even simpler fixed aggregation: just average neighbor features.
    """
    
    def __init__(
        self,
        in_features: int,
        out_features: int,
        use_bias: bool = True
    ):
        super().__init__()
        
        self.in_features = in_features
        self.out_features = out_features
        
        self.weight = nn.Parameter(torch.empty(in_features, out_features))
        
        if use_bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter('bias', None)
        
        self._init_parameters()
    
    def _init_parameters(self):
        nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)
    
    def forward(self, node_features: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Forward pass with mean aggregation."""
        num_nodes = node_features.shape[0]
        src_indices = edge_index[0]
        dst_indices = edge_index[1]
        
        # Linear transformation
        transformed = node_features @ self.weight
        
        # Gather and aggregate (sum)
        src_features = transformed.index_select(0, src_indices)
        
        output = torch.zeros(
            num_nodes, self.out_features,
            device=node_features.device, dtype=node_features.dtype
        )
        
        dst_indices_expanded = dst_indices.unsqueeze(-1).expand_as(src_features)
        output.scatter_add_(0, dst_indices_expanded, src_features)
        
        # Compute degree for mean
        degree = torch.zeros(num_nodes, device=node_features.device)
        degree.scatter_add_(0, dst_indices, torch.ones_like(dst_indices, dtype=torch.float))
        degree = degree.clamp(min=1)  # Avoid division by zero
        
        # Mean aggregation (fixed weights = 1/degree)
        output = output / degree.unsqueeze(-1)
        
        if self.bias is not None:
            output = output + self.bias
        
        return output 