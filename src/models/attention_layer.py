"""
Original GAT Layer - EXACT PAPER IMPLEMENTATION
Veličković et al., ICLR 2018
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class GATLayer(nn.Module):
    """
    GAT Layer exactly as described in the paper.
    
    Key details from paper:
    - Attention: e_ij = LeakyReLU(a^T [Wh_i || Wh_j])
    - Dropout applied to BOTH input features AND attention coefficients
    - Same dropout rate for both (0.6)
    """
    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_heads: int = 1,
        concat: bool = True,
        dropout: float = 0.6,
        leaky_slope: float = 0.2,
        bias: bool = True
    ):
        super().__init__()
        
        self.in_features = in_features
        self.out_features = out_features
        self.num_heads = num_heads
        self.concat = concat
        self.dropout = dropout
        self.leaky_slope = leaky_slope
        
        # Learnable weight matrix W for each head
        self.W = nn.Parameter(torch.zeros(num_heads, in_features, out_features))
        
        # Attention mechanism parameters [a_l || a_r]
        self.a_l = nn.Parameter(torch.zeros(num_heads, out_features, 1))
        self.a_r = nn.Parameter(torch.zeros(num_heads, out_features, 1))
        
        # Bias
        if bias:
            if concat:
                self.bias = nn.Parameter(torch.zeros(num_heads * out_features))
            else:
                self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter('bias', None)

        self._init_parameters()

    def _init_parameters(self):
        """Xavier uniform initialization as commonly used."""
        for param in [self.W, self.a_l, self.a_r]:
            nn.init.xavier_uniform_(param.data, gain=1.414)

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        num_nodes = h.shape[0]
        src, dst = edge_index[0], edge_index[1]
        
        # Dropout on input (paper: "dropout with p=0.6 is applied to the input")
        h = F.dropout(h, p=self.dropout, training=self.training)

        # Linear transformation: [N, F] -> [N, H, F']
        Wh = torch.einsum('nf,hfo->nho', h, self.W)
        
        # Compute attention scores
        # e_ij = LeakyReLU(a_l^T @ Wh_i + a_r^T @ Wh_j)
        e_l = torch.einsum('nho,hok->nh', Wh, self.a_l)  # [N, H]
        e_r = torch.einsum('nho,hok->nh', Wh, self.a_r)  # [N, H]
        
        # For each edge, compute attention score
        e = e_l[src] + e_r[dst]  # [E, H]
        e = F.leaky_relu(e, negative_slope=self.leaky_slope)
        
        # Softmax over neighbors
        alpha = self._sparse_softmax(e, dst, num_nodes)
        
        # Dropout on attention (paper: "dropout is applied to the normalized attention coefficients")
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)
        
        # Aggregate: h'_i = sum_j(alpha_ij * Wh_j)
        Wh_j = Wh[src]  # [E, H, F']
        weighted = Wh_j * alpha.unsqueeze(-1)  # [E, H, F']
        
        out = torch.zeros(num_nodes, self.num_heads, self.out_features, 
                         device=h.device, dtype=h.dtype)
        out.scatter_add_(0, dst.view(-1,1,1).expand_as(weighted), weighted)

        # Concatenate or average heads
        if self.concat:
            out = out.view(num_nodes, -1)
        else:
            out = out.mean(dim=1)

        if self.bias is not None:
            out = out + self.bias

        return out

    def _sparse_softmax(self, e: torch.Tensor, idx: torch.Tensor, num_nodes: int) -> torch.Tensor:
        """Stable sparse softmax."""
        e_max = torch.zeros(num_nodes, e.shape[1], device=e.device, dtype=e.dtype)
        e_max.fill_(float('-inf'))
        e_max.scatter_reduce_(0, idx.view(-1,1).expand_as(e), e, reduce='amax', include_self=False)
        
        e_exp = torch.exp(e - e_max[idx])
        
        e_sum = torch.zeros(num_nodes, e.shape[1], device=e.device, dtype=e.dtype)
        e_sum.scatter_add_(0, idx.view(-1,1).expand_as(e_exp), e_exp)
        
        return e_exp / (e_sum[idx] + 1e-16)