"""
Cora Citation Network Dataset Loader

The Cora dataset consists of 2708 scientific publications classified into 7 classes.
Each publication is described by a bag-of-words representation (1433 binary features).
The citation network has 5429 edges.

This module handles downloading, processing, and preparing the Cora dataset
for graph neural network training.
"""

import os
import pickle
import urllib.request
from typing import Tuple, Dict, Optional, NamedTuple
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import torch


# =============================================================================
# DATA STRUCTURES
# =============================================================================

@dataclass
class GraphData:
    """
    Container for graph data used in GNN training.
    
    Attributes:
        node_features: (num_nodes, num_features) tensor of node attributes
        edge_index: (2, num_edges) tensor where edge_index[0] = source, edge_index[1] = target
        labels: (num_nodes,) tensor of node class labels
        train_mask: Boolean mask for training nodes
        val_mask: Boolean mask for validation nodes  
        test_mask: Boolean mask for test nodes
        num_classes: Number of unique classes
    """
    node_features: torch.Tensor
    edge_index: torch.Tensor
    labels: torch.Tensor
    train_mask: torch.Tensor
    val_mask: torch.Tensor
    test_mask: torch.Tensor
    num_classes: int
    
    def to(self, device: torch.device) -> 'GraphData':
        """Move all tensors to specified device."""
        return GraphData(
            node_features=self.node_features.to(device),
            edge_index=self.edge_index.to(device),
            labels=self.labels.to(device),
            train_mask=self.train_mask.to(device),
            val_mask=self.val_mask.to(device),
            test_mask=self.test_mask.to(device),
            num_classes=self.num_classes
        )
    
    @property
    def num_nodes(self) -> int:
        return self.node_features.shape[0]
    
    @property
    def num_features(self) -> int:
        return self.node_features.shape[1]
    
    @property
    def num_edges(self) -> int:
        return self.edge_index.shape[1]


# =============================================================================
# CORA DATASET CLASS
# =============================================================================

class CoraDataset:
    """
    Cora citation network dataset loader.
    
    Downloads and processes the Cora dataset following the standard Planetoid split:
    - 20 nodes per class for training (140 total)
    - 500 nodes for validation
    - 1000 nodes for testing
    
    Example:
        >>> dataset = CoraDataset(root='./data')
        >>> graph = dataset.load()
        >>> print(f"Nodes: {graph.num_nodes}, Features: {graph.num_features}")
    """
    
    # URLs for downloading Cora from Planetoid
    BASE_URL = "https://github.com/kimiyoung/planetoid/raw/master/data/"
    
    FILE_NAMES = [
        "ind.cora.x",      # Training node features (sparse)
        "ind.cora.y",      # Training node labels (one-hot)
        "ind.cora.tx",     # Test node features (sparse)
        "ind.cora.ty",     # Test node labels (one-hot)
        "ind.cora.allx",   # All node features except test (sparse)
        "ind.cora.ally",   # All node labels except test (one-hot)
        "ind.cora.graph",  # Adjacency list dictionary
        "ind.cora.test.index",  # Test node indices
    ]
    
    # Class label mapping for Cora
    CLASS_NAMES = [
        "Case_Based",
        "Genetic_Algorithms", 
        "Neural_Networks",
        "Probabilistic_Methods",
        "Reinforcement_Learning",
        "Rule_Learning",
        "Theory"
    ]
    
    def __init__(self, root: str = "./data/cora"):
        """
        Initialize Cora dataset.
        
        Args:
            root: Directory to store/load the dataset
        """
        self.root = root
        self._ensure_data_exists()
    
    def _ensure_data_exists(self) -> None:
        """Download dataset files if they don't exist."""
        os.makedirs(self.root, exist_ok=True)
        
        for filename in self.FILE_NAMES:
            filepath = os.path.join(self.root, filename)
            if not os.path.exists(filepath):
                self._download_file(filename)
    
    def _download_file(self, filename: str) -> None:
        """Download a single file from Planetoid repository."""
        url = self.BASE_URL + filename
        filepath = os.path.join(self.root, filename)
        
        print(f"Downloading {filename}...")
        try:
            urllib.request.urlretrieve(url, filepath)
        except Exception as e:
            raise RuntimeError(f"Failed to download {filename}: {e}")
    
    def _load_pickle(self, filename: str):
        """Load a pickled file (handles Python 2/3 compatibility)."""
        filepath = os.path.join(self.root, filename)
        with open(filepath, 'rb') as f:
            try:
                return pickle.load(f, encoding='latin1')
            except:
                return pickle.load(f)
    
    def _load_test_indices(self) -> np.ndarray:
        """Load and sort test node indices."""
        filepath = os.path.join(self.root, "ind.cora.test.index")
        indices = []
        with open(filepath, 'r') as f:
            for line in f:
                indices.append(int(line.strip()))
        return np.array(indices)
    
    def _build_adjacency_from_dict(self, graph_dict: Dict, num_nodes: int) -> sp.csr_matrix:
        """
        Convert adjacency dictionary to sparse matrix.
        
        Args:
            graph_dict: Dictionary mapping node_id -> list of neighbor ids
            num_nodes: Total number of nodes
            
        Returns:
            Sparse adjacency matrix
        """
        rows, cols = [], []
        
        for src_node, neighbors in graph_dict.items():
            for dst_node in neighbors:
                rows.append(src_node)
                cols.append(dst_node)
        
        # Create symmetric adjacency (undirected graph)
        adj = sp.csr_matrix(
            (np.ones(len(rows)), (rows, cols)),
            shape=(num_nodes, num_nodes)
        )
        
        # Ensure symmetry and add self-loops
        adj = adj + adj.T
        adj[adj > 1] = 1  # Remove duplicate edges
        adj = adj + sp.eye(num_nodes)  # Add self-loops
        
        return adj
    
    def _sparse_to_edge_index(self, adj: sp.csr_matrix) -> torch.Tensor:
        """
        Convert sparse adjacency matrix to edge index format.
        
        Args:
            adj: Sparse adjacency matrix
            
        Returns:
            (2, num_edges) tensor with [source_nodes, target_nodes]
        """
        adj_coo = adj.tocoo()
        edge_index = torch.tensor(
            np.vstack([adj_coo.row, adj_coo.col]),
            dtype=torch.long
        )
        return edge_index
    
    def _normalize_features(self, features: np.ndarray) -> torch.Tensor:
        """
        Row-normalize feature matrix.
        
        Args:
            features: (num_nodes, num_features) feature matrix
            
        Returns:
            Normalized feature tensor
        """
        # Compute row sums
        row_sums = np.array(features.sum(axis=1)).flatten()
        row_sums[row_sums == 0] = 1  # Avoid division by zero
        
        # Normalize
        inv_row_sums = 1.0 / row_sums
        features_normalized = features.multiply(inv_row_sums[:, np.newaxis])
        
        return torch.tensor(features_normalized.toarray(), dtype=torch.float32)
    
    def load(self) -> GraphData:
        """
        Load and preprocess the Cora dataset.
        
        Returns:
            GraphData object containing all graph information
        """
        print("Loading Cora dataset...")
        
        # Load raw data files
        x = self._load_pickle("ind.cora.x")  # Train features
        y = self._load_pickle("ind.cora.y")  # Train labels
        tx = self._load_pickle("ind.cora.tx")  # Test features
        ty = self._load_pickle("ind.cora.ty")  # Test labels
        allx = self._load_pickle("ind.cora.allx")  # All features (train + unlabeled)
        ally = self._load_pickle("ind.cora.ally")  # All labels
        graph = self._load_pickle("ind.cora.graph")  # Adjacency dict
        test_idx = self._load_test_indices()
        
        # Sort test indices (they might be shuffled in the file)
        test_idx_sorted = np.sort(test_idx)
        
        # Cora has isolated test nodes with indices [1708, 2707]
        # We need to handle the gap in indices
        num_nodes = max(test_idx) + 1
        
        # Stack features: [allx, tx] with proper index alignment
        features = sp.vstack([allx, tx]).tolil()
        features[test_idx, :] = features[test_idx_sorted, :]
        features = sp.csr_matrix(features)
        
        # Stack labels similarly
        labels = np.vstack([ally, ty])
        labels[test_idx, :] = labels[test_idx_sorted, :]
        labels = np.argmax(labels, axis=1)  # Convert one-hot to class indices
        
        # Build adjacency matrix
        adj = self._build_adjacency_from_dict(graph, num_nodes)
        
        # Create masks for train/val/test splits (Planetoid standard split)
        train_mask = np.zeros(num_nodes, dtype=bool)
        val_mask = np.zeros(num_nodes, dtype=bool)
        test_mask = np.zeros(num_nodes, dtype=bool)
        
        # Training: first 140 nodes (20 per class × 7 classes)
        train_mask[:140] = True
        
        # Validation: next 500 nodes
        val_mask[140:640] = True
        
        # Test: specified test indices
        test_mask[test_idx] = True
        
        # Prepare tensors
        node_features = self._normalize_features(features)
        edge_index = self._sparse_to_edge_index(adj)
        labels_tensor = torch.tensor(labels, dtype=torch.long)
        
        graph_data = GraphData(
            node_features=node_features,
            edge_index=edge_index,
            labels=labels_tensor,
            train_mask=torch.tensor(train_mask),
            val_mask=torch.tensor(val_mask),
            test_mask=torch.tensor(test_mask),
            num_classes=len(self.CLASS_NAMES)
        )
        
        print(f"Dataset loaded successfully!")
        print(f"  - Nodes: {graph_data.num_nodes}")
        print(f"  - Edges: {graph_data.num_edges}")
        print(f"  - Features: {graph_data.num_features}")
        print(f"  - Classes: {graph_data.num_classes}")
        print(f"  - Train/Val/Test: {train_mask.sum()}/{val_mask.sum()}/{test_mask.sum()}")
        
        return graph_data


# =============================================================================
# CONVENIENCE FUNCTION
# =============================================================================

def load_cora_data(data_dir: str = "./data/cora", device: str = "cpu") -> GraphData:
    """
    Convenience function to load Cora dataset.
    
    Args:
        data_dir: Directory for dataset storage
        device: Device to place tensors on ('cpu' or 'cuda')
        
    Returns:
        GraphData object on specified device
    """
    dataset = CoraDataset(root=data_dir)
    graph = dataset.load()
    return graph.to(torch.device(device))


# =============================================================================
# TESTING
# =============================================================================

if __name__ == "__main__":
    # Test the data loader
    graph = load_cora_data()
    
    print("\n--- Verification ---")
    print(f"Feature tensor shape: {graph.node_features.shape}")
    print(f"Edge index shape: {graph.edge_index.shape}")
    print(f"Labels shape: {graph.labels.shape}")
    print(f"Label distribution: {torch.bincount(graph.labels)}")