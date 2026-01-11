# Location: train_gcn.py
#!/usr/bin/env python3
"""
GCN Training Script for Cora Dataset

Train Graph Convolutional Network (FIXED aggregation) for comparison with GAT.

Usage:
    python train_gcn.py                    # Single run
    python train_gcn.py --runs 10          # Multiple runs for statistics
"""

import argparse
import os
import sys
import time
from pathlib import Path

import torch
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from src.data import load_cora_data
from src.models import GraphConvNetwork
from src.training import GATTrainer, TrainingConfig
from src.evaluation import (
    plot_training_curves,
    compute_classification_report,
    create_summary_table
)


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Train GCN (fixed aggregation) on Cora dataset"
    )
    
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--dropout", type=float, default=0.6)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--patience", type=int, default=100)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--save-plots", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quiet", action="store_true")
    
    return parser.parse_args()


def set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True


def create_model(args) -> GraphConvNetwork:
    return GraphConvNetwork(
        num_node_features=1433,
        num_classes=7,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout
    )


def single_run(args, graph_data, seed: int = 42):
    set_seed(seed)
    
    model = create_model(args)
    
    config = TrainingConfig(
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        max_epochs=args.epochs,
        patience=args.patience,
        log_interval=50 if not args.quiet else args.epochs + 1,
        verbose=not args.quiet,
        checkpoint_dir=os.path.join(args.output_dir, "checkpoints_gcn"),
        device=args.device
    )
    
    trainer = GATTrainer(model, graph_data, config)
    history = trainer.train()
    test_results = trainer.evaluate()
    
    return {
        'trainer': trainer,
        'history': history,
        'test_accuracy': test_results['accuracy'],
        'test_loss': test_results['loss'],
        'val_accuracy': history.best_val_accuracy
    }


def main():
    args = parse_arguments()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("GCN TRAINING (FIXED AGGREGATION)")
    print("=" * 60)
    print(f"Configuration:")
    print(f"  - Runs: {args.runs}")
    print(f"  - Hidden Dim: {args.hidden_dim}")
    print(f"  - Dropout: {args.dropout}")
    print(f"  - Aggregation: FIXED (normalized mean)")
    print("=" * 60)
    
    print("\nLoading Cora dataset...")
    graph_data = load_cora_data(data_dir="./data/cora")
    
    if args.runs == 1:
        print("\n" + "-" * 60)
        result = single_run(args, graph_data, seed=args.seed)
        
        print("\n" + "=" * 60)
        print("GCN RESULTS")
        print("=" * 60)
        print(f"Test Accuracy: {result['test_accuracy']*100:.2f}%")
        print(f"Best Val Accuracy: {result['val_accuracy']*100:.2f}%")
        print("=" * 60)
        
        if args.save_plots:
            history = result['history']
            plot_training_curves(
                history.train_losses, history.val_losses,
                history.train_accuracies, history.val_accuracies,
                save_path=os.path.join(args.output_dir, "gcn_training_curves.png"),
                title=f"GCN on Cora (Test Acc: {result['test_accuracy']*100:.1f}%)"
            )
    else:
        results = {'test_accuracies': [], 'val_accuracies': [], 'training_times': []}
        
        for run in range(args.runs):
            print(f"\n{'='*60}")
            print(f"RUN {run + 1}/{args.runs}")
            print('='*60)
            
            start_time = time.time()
            result = single_run(args, graph_data, seed=args.seed + run)
            training_time = time.time() - start_time
            
            results['test_accuracies'].append(result['test_accuracy'])
            results['val_accuracies'].append(result['val_accuracy'])
            results['training_times'].append(training_time)
            
            print(f"Run {run+1} Test Accuracy: {result['test_accuracy']*100:.2f}%")
        
        # Summary
        test_accs = np.array(results['test_accuracies']) * 100
        print("\n" + "=" * 60)
        print("GCN FINAL RESULTS (FIXED AGGREGATION)")
        print("=" * 60)
        print(f"Test Accuracy: {test_accs.mean():.1f}% ± {test_accs.std():.1f}%")
        print(f"Range: [{test_accs.min():.1f}%, {test_accs.max():.1f}%]")
        print("=" * 60)
        
        # Save results
        results_path = os.path.join(args.output_dir, "gcn_results.txt")
        with open(results_path, 'w') as f:
            f.write(f"GCN Results (Fixed Aggregation)\n")
            f.write(f"Test Accuracy: {test_accs.mean():.1f}% ± {test_accs.std():.1f}%\n")
            f.write(f"All runs: {[f'{a:.1f}%' for a in test_accs]}\n")
        print(f"Results saved to {results_path}")
    
    print("\nGCN training complete!")
    return 0


if __name__ == "__main__":
    sys.exit(main())