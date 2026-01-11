import torch
import torch.nn as nn
import torch.nn.functional as F
from .attention_layer import GATv2Layer

class GraphAttentionNetwork(nn.Module):
    def __init__(
        self,
        num_node_features: int,
        num_classes: int,
        hidden_dims: list = [8], 
        num_heads: list = [8, 1], # Note: Output layer usually has 1 head for classification
        dropout: float = 0.6,
        attention_dropout: float = 0.6
    ):
        super().__init__()
        
        self.layers = nn.ModuleList()
        self.dropout_p = dropout
        
        # Input Layer -> Hidden
        self.layers.append(GATv2Layer(
            in_features=num_node_features,
            out_features=hidden_dims[0],
            num_heads=num_heads[0],
            concat=True,
            dropout=dropout,
            attention_dropout=attention_dropout,
            residual=True
        ))
        
        # Hidden -> Output
        # Input features for this layer = prev_hidden * prev_heads
        self.layers.append(GATv2Layer(
            in_features=hidden_dims[0] * num_heads[0],
            out_features=num_classes,
            num_heads=num_heads[1],
            concat=False, # Averaging for the final layer
            dropout=dropout,
            attention_dropout=attention_dropout,
            residual=False # No residual on logic projection usually
        ))

    def forward(self, x, edge_index):
        # Dropout on input features
        x = F.dropout(x, p=self.dropout_p, training=self.training)
        
        # Layer 1
        x = self.layers[0](x, edge_index)
        x = F.elu(x)
        x = F.dropout(x, p=self.dropout_p, training=self.training)
        
        # Layer 2 (Output)
        x = self.layers[1](x, edge_index)
        
        return F.log_softmax(x, dim=1)
    
    def get_attention_weights(self, layer_idx=0):
        return self.layers[layer_idx].get_attention_weights()