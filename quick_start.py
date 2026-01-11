#!/usr/bin/env python3
"""
Quick Start Script

Run this to quickly train and test the GAT model.
Useful for verifying the installation works correctly.

Usage:
    python quick_start.py
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

import torch
from src.data import load_cora_data
from src.models import GraphAttentionNetwork
from src.training import GATTrainer, TrainingConfig


def main():
    print("=" * 60)
    print("GAT QUICK START")
    print("=" * 60)
    
    # Set seed for reproducibility
    torch.manual_seed(42)
    
    # Detect device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Load Cora dataset
    print("\n1. Loading Cora dataset...")
    graph = load_cora_data(data_dir="./data/cora", device=device)
    print(f"   Nodes: {graph.num_nodes}, Features: {graph.num_features}")
    print(f"   Edges: {graph.num_edges}, Classes: {graph.num_classes}")
    
    # Create GAT model
    print("\n2. Creating GAT model...")
    model = GraphAttentionNetwork(
        num_node_features=graph.num_features,
        num_classes=graph.num_classes,
        hidden_dims=[8, graph.num_classes],
        num_heads=[8, 1],
        dropout=0.6
    )
    print(f"   Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Configure training (fewer epochs for quick test)
    config = TrainingConfig(
        learning_rate=0.005,
        weight_decay=5e-4,
        max_epochs=200,  # Quick test
        patience=50,
        log_interval=50,
        verbose=True,
        checkpoint_dir="checkpoints",
        device=device
    )
    
    # Train
    print("\n3. Training model...")
    print("-" * 60)
    trainer = GATTrainer(model, graph, config)
    history = trainer.train()
    
    # Evaluate
    print("\n4. Evaluating on test set...")
    test_results = trainer.evaluate()
    
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    print(f"Test Accuracy:       {test_results['accuracy']*100:.2f}%")
    print(f"Best Val Accuracy:   {history.best_val_accuracy*100:.2f}%")
    print(f"Best Epoch:          {history.best_epoch}")
    print("=" * 60)
    
    # Compare to paper
    print("\nComparison to Paper:")
    print(f"  Our result:   {test_results['accuracy']*100:.1f}%")
    print(f"  Paper result: 83.0% ± 0.7%")
    
    if test_results['accuracy'] >= 0.80:
        print("\n✓ SUCCESS: Results are close to paper!")
    else:
        print("\n! Note: Run with more epochs (--epochs 1000) for better results")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())