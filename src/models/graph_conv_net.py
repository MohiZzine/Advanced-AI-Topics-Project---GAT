# Location: src/models/graph_conv_net.py
"""
Graph Convolutional Network (GCN) Model

Full GCN model for node classification.
Uses FIXED aggregation (no attention) for comparison with GAT.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional

from .gcn_layer import GraphConvolution


class GraphConvNetwork(nn.Module):
    """
    Graph Convolutional Network for node classification.
    
    Architecture matches GAT for fair comparison:
    - 2 layers
    - Same hidden dimensions
    - Same dropout
    
    Key difference: FIXED aggregation vs GAT's LEARNED attention
    
    Args:
        num_node_features: Number of input features
        num_classes: Number of output classes
        hidden_dim: Hidden layer dimension
        dropout: Dropout probability
    """
    
    def __init__(
        self,
        num_node_features: int,
        num_classes: int,
        hidden_dim: int = 64,
        dropout: float = 0.6
    ):
        super().__init__()
        
        self.dropout = dropout
        
        # Two GCN layers (like GAT has 2 attention layers)
        self.conv1 = GraphConvolution(num_node_features, hidden_dim)
        self.conv2 = GraphConvolution(hidden_dim, num_classes)
        
        self._architecture_str = (
            f"Input({num_node_features}) -> "
            f"GCN({num_node_features}->{hidden_dim}) -> ReLU -> "
            f"GCN({hidden_dim}->{num_classes})"
        )
    
    def forward(
        self, 
        node_features: torch.Tensor, 
        edge_index: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass through GCN layers.
        
        Args:
            node_features: (N, num_node_features) input features
            edge_index: (2, E) edge indices
            
        Returns:
            (N, num_classes) output logits
        """
        # Input dropout
        x = F.dropout(node_features, p=self.dropout, training=self.training)
        
        # First GCN layer + activation
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        
        # Second GCN layer (no activation - raw logits)
        x = self.conv2(x, edge_index)
        
        return x
    
    def count_parameters(self) -> int:
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def __repr__(self) -> str:
        param_count = self.count_parameters()
        return (
            f"GraphConvNetwork(\n"
            f"  architecture: {self._architecture_str}\n"
            f"  parameters: {param_count:,}\n"
            f"  aggregation: FIXED (normalized mean)\n"
            f")"
        )


def create_gcn_for_cora(hidden_dim: int = 64, dropout: float = 0.6) -> GraphConvNetwork:
    """
    Create GCN model for Cora dataset.
    
    Args:
        hidden_dim: Hidden layer size (default 64 to match GAT's 8×8 heads)
        dropout: Dropout probability
        
    Returns:
        Configured GCN model
    """
    return GraphConvNetwork(
        num_node_features=1433,
        num_classes=7,
        hidden_dim=hidden_dim,
        dropout=dropout
    )