import torch
import torch.nn as nn
import torch.nn.functional as F

class GATv2Layer(nn.Module):
    """
    GATv2 Layer (Dynamic Graph Attention Variant)
    Fixes the static attention problem of the original GAT.
    """
    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_heads: int = 1,
        concat: bool = True,
        dropout: float = 0.6,
        attention_dropout: float = 0.6,
        leaky_slope: float = 0.2,
        share_weights: bool = True,
        residual: bool = True 
    ):
        super().__init__()
        
        self.in_features = in_features
        self.out_features = out_features
        self.num_heads = num_heads
        self.concat = concat
        self.dropout = dropout
        self.attention_dropout = attention_dropout
        self.leaky_slope = leaky_slope
        self.residual = residual
        
        # Linear Projection
        self.W = nn.Parameter(torch.empty(num_heads, in_features, out_features))
        
        # Attention Vector 'a'
        self.a = nn.Parameter(torch.empty(num_heads, out_features, 1))
        
        # Bias
        if concat:
            self.bias = nn.Parameter(torch.empty(num_heads * out_features))
        else:
            self.bias = nn.Parameter(torch.empty(out_features))
            
        # Optional Residual connection
        if residual:
            if in_features == (num_heads * out_features if concat else out_features):
                self.res_fc = nn.Identity()
            else:
                self.res_fc = nn.Linear(in_features, num_heads * out_features if concat else out_features, bias=False)
        else:
            self.register_parameter('res_fc', None)

        self._init_parameters()
        self._attention_weights = None

    def _init_parameters(self):
        # Xavier Initialization
        nn.init.xavier_uniform_(self.W)
        nn.init.xavier_uniform_(self.a)
        if self.bias is not None:
            nn.init.zeros_(self.bias)
        if isinstance(self.res_fc, nn.Linear):
            nn.init.xavier_uniform_(self.res_fc.weight)

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        num_nodes = h.shape[0]
        src_indices, dst_indices = edge_index[0], edge_index[1]

        # 1. Linear Projection
        # h: [N, in] -> h_prime: [N, heads, out]
        h_prime = torch.einsum('ni,hio->nho', h, self.W)
        
        # 2. Prepare Source and Target Features for Edge Attention
        h_src = h_prime.index_select(0, src_indices)
        h_dst = h_prime.index_select(0, dst_indices)
        
        # 3. GATv2 Attention Mechanism
        # LeakyReLU( W*h_i + W*h_j )
        score_input = h_src + h_dst # [Edges, heads, out]
        scores = F.leaky_relu(score_input, self.leaky_slope)
        
        # Dot product with 'a'
        # FIX: Changed 'ho1' to 'hol' (l for last dimension) to satisfy einsum syntax
        attention_scores = torch.einsum('eho,hol->eh', scores, self.a)
        
        # 4. Softmax (Sparse)
        attention_probs = self._sparse_softmax(attention_scores, dst_indices, num_nodes)
        
        # 5. Dropout on Attention Weights
        attention_probs = F.dropout(attention_probs, p=self.attention_dropout, training=self.training)
        
        # Save for visualization
        self._attention_weights = attention_probs.detach()

        # 6. Aggregation
        h_weighted = h_src * attention_probs.unsqueeze(-1)
        
        out = torch.zeros_like(h_prime)
        out.scatter_add_(0, dst_indices.view(-1, 1, 1).expand_as(h_weighted), h_weighted)

        # 7. Multi-head Combination
        if self.concat:
            out = out.view(num_nodes, -1)
        else:
            out = out.mean(dim=1)

        if self.bias is not None:
            out = out + self.bias
            
        # 8. Residual Connection
        if self.residual:
            out = out + self.res_fc(h)

        return out

    def _sparse_softmax(self, src: torch.Tensor, index: torch.Tensor, num_nodes: int) -> torch.Tensor:
        # Numerically stable sparse softmax
        
        # 1. Find max for each target node
        index_expanded = index.view(-1, 1).expand_as(src)
        src_max = torch.zeros((num_nodes, src.shape[1]), device=src.device, dtype=src.dtype)
        src_max.fill_(float('-inf'))
        src_max.scatter_reduce_(0, index_expanded, src, reduce='amax', include_self=False)
        
        # 2. Subtract max
        src_centered = src - src_max.index_select(0, index)
        
        # 3. Exponentiate
        src_exp = torch.exp(src_centered)
        
        # 4. Sum exponentials
        src_sum = torch.zeros((num_nodes, src.shape[1]), device=src.device, dtype=src.dtype)
        src_sum.scatter_add_(0, index_expanded, src_exp)
        
        # 5. Divide (add epsilon)
        return src_exp / (src_sum.index_select(0, index) + 1e-16)

    def get_attention_weights(self):
        return self._attention_weights