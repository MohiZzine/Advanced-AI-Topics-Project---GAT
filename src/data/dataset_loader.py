"""
Universal Dataset Loader for Citation Networks

Supports: Cora, CiteSeer, PubMed
All datasets follow the same format from the Planetoid benchmark.

File structure expected:
    data/{dataset}/
        ind.{dataset}.x        - Training node features (scipy sparse)
        ind.{dataset}.tx       - Test node features (scipy sparse)
        ind.{dataset}.allx     - All node features for semi-supervised (scipy sparse)
        ind.{dataset}.y        - Training node labels (numpy)
        ind.{dataset}.ty       - Test node labels (numpy)
        ind.{dataset}.ally     - All labels for semi-supervised (numpy)
        ind.{dataset}.graph    - Adjacency list (dict)
        ind.{dataset}.test.index - Test node indices
"""

import os
import pickle
import numpy as np
import scipy.sparse as sp
import torch
from dataclasses import dataclass
from typing import Tuple, Optional
from urllib.request import urlretrieve
import tarfile
import ssl
import certifi


@dataclass
class GraphData:
    """Container for graph data."""
    node_features: torch.Tensor
    edge_index: torch.Tensor
    labels: torch.Tensor
    train_mask: torch.Tensor
    val_mask: torch.Tensor
    test_mask: torch.Tensor
    num_classes: int
    dataset_name: str = "unknown"
    
    @property
    def num_nodes(self) -> int:
        return self.node_features.shape[0]
    
    @property
    def num_edges(self) -> int:
        return self.edge_index.shape[1]
    
    @property
    def num_features(self) -> int:
        return self.node_features.shape[1]
    
    def to(self, device: torch.device) -> 'GraphData':
        """Move all tensors to specified device."""
        return GraphData(
            node_features=self.node_features.to(device),
            edge_index=self.edge_index.to(device),
            labels=self.labels.to(device),
            train_mask=self.train_mask.to(device),
            val_mask=self.val_mask.to(device),
            test_mask=self.test_mask.to(device),
            num_classes=self.num_classes,
            dataset_name=self.dataset_name
        )
    
    def summary(self) -> str:
        """Return a summary string."""
        return (
            f"Dataset: {self.dataset_name}\n"
            f"  Nodes: {self.num_nodes:,}\n"
            f"  Edges: {self.num_edges:,}\n"
            f"  Features: {self.num_features:,}\n"
            f"  Classes: {self.num_classes}\n"
            f"  Train/Val/Test: {self.train_mask.sum()}/{self.val_mask.sum()}/{self.test_mask.sum()}"
        )


def _download_dataset(dataset_name: str, data_dir: str) -> None:
    """Download dataset if not present."""
    dataset_dir = os.path.join(data_dir, dataset_name.lower())
    
    if os.path.exists(dataset_dir) and len(os.listdir(dataset_dir)) > 0:
        return
    
    os.makedirs(dataset_dir, exist_ok=True)
    
    # URLs for Planetoid datasets
    url = f"https://github.com/kimiyoung/planetoid/raw/master/data/ind.{dataset_name.lower()}"
    
    files = ['x', 'tx', 'allx', 'y', 'ty', 'ally', 'graph', 'test.index']
    
    print(f"Downloading {dataset_name} dataset...")
    
    # Create SSL context
    ssl_context = ssl.create_default_context(cafile=certifi.where())
    
    for file in files:
        filename = f"ind.{dataset_name.lower()}.{file}"
        filepath = os.path.join(dataset_dir, filename)
        
        if not os.path.exists(filepath):
            file_url = f"{url}.{file}"
            try:
                import urllib.request
                with urllib.request.urlopen(file_url, context=ssl_context) as response:
                    with open(filepath, 'wb') as out_file:
                        out_file.write(response.read())
                print(f"  Downloaded: {filename}")
            except Exception as e:
                print(f"  Warning: Could not download {filename}: {e}")


def _parse_index_file(filename: str) -> list:
    """Parse an index file."""
    indices = []
    with open(filename, 'r') as f:
        for line in f:
            indices.append(int(line.strip()))
    return indices


def _load_pickle(filename: str):
    """Load a pickle file with multiple encoding attempts."""
    with open(filename, 'rb') as f:
        try:
            return pickle.load(f, encoding='latin1')
        except:
            return pickle.load(f)


def _normalize_features(features: np.ndarray) -> np.ndarray:
    """Row-normalize feature matrix."""
    row_sum = np.array(features.sum(1)).flatten()
    row_sum[row_sum == 0] = 1  # Avoid division by zero
    r_inv = 1.0 / row_sum
    r_mat_inv = sp.diags(r_inv)
    features = r_mat_inv.dot(features)
    return features


def _build_edge_index(adj_dict: dict, num_nodes: int) -> torch.Tensor:
    """Build edge index from adjacency dictionary."""
    edges_src = []
    edges_dst = []
    
    for src, neighbors in adj_dict.items():
        for dst in neighbors:
            if src < num_nodes and dst < num_nodes:
                edges_src.append(src)
                edges_dst.append(dst)
    
    # Add self-loops
    for i in range(num_nodes):
        edges_src.append(i)
        edges_dst.append(i)
    
    edge_index = torch.tensor([edges_src, edges_dst], dtype=torch.long)
    return edge_index


def load_dataset(dataset_name: str, data_dir: str = "./data", 
                 normalize: bool = True) -> GraphData:
    """
    Load a citation network dataset.
    
    Args:
        dataset_name: One of 'cora', 'citeseer', 'pubmed'
        data_dir: Root directory for datasets
        normalize: Whether to row-normalize features
    
    Returns:
        GraphData object containing the dataset
    """
    dataset_name_lower = dataset_name.lower()
    assert dataset_name_lower in ['cora', 'citeseer', 'pubmed'], \
        f"Dataset must be one of: cora, citeseer, pubmed. Got: {dataset_name}"
    
    # Try to download if not present
    try:
        _download_dataset(dataset_name_lower, data_dir)
    except Exception as e:
        print(f"Warning: Could not download dataset: {e}")
    
    dataset_dir = os.path.join(data_dir, dataset_name_lower)
    prefix = f"ind.{dataset_name_lower}"
    
    # Load all files
    x = _load_pickle(os.path.join(dataset_dir, f"{prefix}.x"))
    tx = _load_pickle(os.path.join(dataset_dir, f"{prefix}.tx"))
    allx = _load_pickle(os.path.join(dataset_dir, f"{prefix}.allx"))
    
    y = _load_pickle(os.path.join(dataset_dir, f"{prefix}.y"))
    ty = _load_pickle(os.path.join(dataset_dir, f"{prefix}.ty"))
    ally = _load_pickle(os.path.join(dataset_dir, f"{prefix}.ally"))
    
    graph = _load_pickle(os.path.join(dataset_dir, f"{prefix}.graph"))
    test_idx = _parse_index_file(os.path.join(dataset_dir, f"{prefix}.test.index"))
    
    # Handle CiteSeer's isolated nodes issue
    if dataset_name_lower == 'citeseer':
        # CiteSeer has some isolated test nodes that are not in order
        test_idx_sorted = sorted(test_idx)
        test_idx_range = range(min(test_idx), max(test_idx) + 1)
        
        # Find missing indices
        missing_idx = set(test_idx_range) - set(test_idx_sorted)
        
        if missing_idx:
            # Extend tx and ty with zeros for missing indices
            tx_extended = sp.lil_matrix((max(test_idx) - min(test_idx) + 1, tx.shape[1]))
            ty_extended = np.zeros((max(test_idx) - min(test_idx) + 1, ty.shape[1]))
            
            for i, idx in enumerate(test_idx_sorted):
                tx_extended[idx - min(test_idx)] = tx[test_idx.index(idx)]
                ty_extended[idx - min(test_idx)] = ty[test_idx.index(idx)]
            
            tx = tx_extended.tocsr()
            ty = ty_extended
            test_idx = test_idx_range
    
    # Combine features
    features = sp.vstack([allx, tx]).tolil()
    
    # Reorder test features
    test_idx_reorder = test_idx
    features[test_idx_reorder, :] = features[sorted(test_idx_reorder), :]
    
    if normalize:
        features = _normalize_features(features)
    
    features = torch.tensor(features.toarray(), dtype=torch.float32)
    
    # Combine labels
    labels = np.vstack([ally, ty])
    labels[test_idx_reorder, :] = labels[sorted(test_idx_reorder), :]
    labels = torch.tensor(labels.argmax(axis=1), dtype=torch.long)
    
    num_nodes = features.shape[0]
    num_classes = int(labels.max().item() + 1)
    
    # Build edge index
    edge_index = _build_edge_index(graph, num_nodes)
    
    # Create masks (standard Planetoid split)
    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    val_mask = torch.zeros(num_nodes, dtype=torch.bool)
    test_mask = torch.zeros(num_nodes, dtype=torch.bool)
    
    # Standard splits
    if dataset_name_lower == 'cora':
        train_mask[:140] = True
        val_mask[140:640] = True
    elif dataset_name_lower == 'citeseer':
        train_mask[:120] = True
        val_mask[120:620] = True
    elif dataset_name_lower == 'pubmed':
        train_mask[:60] = True
        val_mask[60:560] = True
    
    test_mask[list(test_idx_reorder)] = True
    
    print(f"\n{dataset_name.upper()} dataset loaded:")
    print(f"  Nodes: {num_nodes:,}")
    print(f"  Edges: {edge_index.shape[1]:,}")
    print(f"  Features: {features.shape[1]:,}")
    print(f"  Classes: {num_classes}")
    print(f"  Train/Val/Test: {train_mask.sum()}/{val_mask.sum()}/{test_mask.sum()}")
    
    return GraphData(
        node_features=features,
        edge_index=edge_index,
        labels=labels,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
        num_classes=num_classes,
        dataset_name=dataset_name_lower
    )


def load_cora(data_dir: str = "./data") -> GraphData:
    """Load Cora dataset."""
    return load_dataset("cora", data_dir)


def load_citeseer(data_dir: str = "./data") -> GraphData:
    """Load CiteSeer dataset."""
    return load_dataset("citeseer", data_dir)


def load_pubmed(data_dir: str = "./data") -> GraphData:
    """Load PubMed dataset."""
    return load_dataset("pubmed", data_dir)


# Dataset statistics for reference
DATASET_INFO = {
    'cora': {
        'nodes': 2708,
        'edges': 10556,
        'features': 1433,
        'classes': 7,
        'train': 140,
        'val': 500,
        'test': 1000,
        'paper_gat': 83.0,
        'paper_gcn': 81.5
    },
    'citeseer': {
        'nodes': 3327,
        'edges': 9104,
        'features': 3703,
        'classes': 6,
        'train': 120,
        'val': 500,
        'test': 1000,
        'paper_gat': 72.5,
        'paper_gcn': 70.3
    },
    'pubmed': {
        'nodes': 19717,
        'edges': 88648,
        'features': 500,
        'classes': 3,
        'train': 60,
        'val': 500,
        'test': 1000,
        'paper_gat': 79.0,
        'paper_gcn': 79.0
    }
}


if __name__ == "__main__":
    # Test loading all datasets
    for name in ['cora', 'citeseer', 'pubmed']:
        print(f"\n{'='*50}")
        try:
            data = load_dataset(name, "./data")
            print(data.summary())
        except Exception as e:
            print(f"Error loading {name}: {e}")