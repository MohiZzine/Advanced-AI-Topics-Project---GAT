"""
GAT and GCN Models - Paper-faithful implementations
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention_layer import GATLayer


class GraphAttentionNetwork(nn.Module):
    """
    GAT exactly as in the paper (Veličković et al., ICLR 2018)
    
    Architecture for transductive tasks (Cora, CiteSeer, PubMed):
    - Layer 1: 8 heads, 8 features each, concatenated → 64 features, ELU
    - Layer 2: 1 head, C features (num_classes), averaged
    - Dropout 0.6 on inputs and attention
    - L2 regularization 0.0005 (applied via weight_decay in optimizer)
    """
    def __init__(
        self,
        num_features: int,
        num_classes: int,
        hidden_dim: int = 8,
        num_heads_l1: int = 8,
        num_heads_l2: int = 1,
        dropout: float = 0.6
    ):
        super().__init__()
        
        self.dropout = dropout
        
        # Layer 1: 8 heads × 8 features = 64 (concatenated)
        self.gat1 = GATLayer(
            in_features=num_features,
            out_features=hidden_dim,
            num_heads=num_heads_l1,
            concat=True,
            dropout=dropout
        )
        
        # Layer 2: 1 head × num_classes (averaged)
        self.gat2 = GATLayer(
            in_features=hidden_dim * num_heads_l1,
            out_features=num_classes,
            num_heads=num_heads_l2,
            concat=False,
            dropout=dropout
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        # Layer 1 + ELU
        x = self.gat1(x, edge_index)
        x = F.elu(x)
        
        # Layer 2
        x = self.gat2(x, edge_index)
        
        return F.log_softmax(x, dim=1)


class GraphConvNetwork(nn.Module):
    """
    GCN (Kipf & Welling, ICLR 2017)
    """
    def __init__(
        self,
        num_features: int,
        num_classes: int,
        hidden_dim: int = 16,
        dropout: float = 0.5
    ):
        super().__init__()
        
        self.dropout = dropout
        
        self.W1 = nn.Parameter(torch.zeros(num_features, hidden_dim))
        self.W2 = nn.Parameter(torch.zeros(hidden_dim, num_classes))
        
        nn.init.xavier_uniform_(self.W1)
        nn.init.xavier_uniform_(self.W2)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        num_nodes = x.shape[0]
        src, dst = edge_index[0], edge_index[1]
        
        # Compute normalized adjacency
        deg = torch.zeros(num_nodes, device=x.device)
        deg.scatter_add_(0, dst, torch.ones(src.shape[0], device=x.device))
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0
        norm = deg_inv_sqrt[src] * deg_inv_sqrt[dst]
        
        # Layer 1
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = x @ self.W1
        out = torch.zeros_like(x)
        out.scatter_add_(0, dst.view(-1,1).expand_as(x[src]), x[src] * norm.view(-1,1))
        x = F.relu(out)
        
        # Layer 2
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = x @ self.W2
        out = torch.zeros_like(x)
        out.scatter_add_(0, dst.view(-1,1).expand_as(x[src]), x[src] * norm.view(-1,1))
        
        return F.log_softmax(out, dim=1)