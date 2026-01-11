# Location: src/data/__init__.py
"""
Data loading utilities for graph neural network experiments.
"""

from .cora_loader import CoraDataset, load_cora_data, GraphData

__all__ = ['CoraDataset', 'load_cora_data', 'GraphData']