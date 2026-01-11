# Location: src/models/__init__.py
"""
Graph Neural Network model implementations.

Contains:
- GAT: Graph Attention Network (GATv2 - Dynamic/Learned attention)
- GCN: Graph Convolutional Network (FIXED aggregation)
"""

# Updated import: We now use GATv2Layer instead of MultiHeadGraphAttention
from .attention_layer import GATv2Layer
from .graph_attention_net import GraphAttentionNetwork
from .gcn_layer import GraphConvolution, GraphConvolutionSimple
from .graph_conv_net import GraphConvNetwork, create_gcn_for_cora

__all__ = [
    'GATv2Layer',           # Exposing the new layer
    'GraphAttentionNetwork',
    'GraphConvolution',
    'GraphConvolutionSimple', 
    'GraphConvNetwork',
    'create_gcn_for_cora'
]