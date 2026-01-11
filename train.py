#!/usr/bin/env python3
"""
GAT Training Script for Cora Dataset

This script trains a Graph Attention Network on the Cora citation network
and evaluates its performance on the test set.

Usage:
    python train.py                          # Single run with default settings
    python train.py --runs 10                # Multiple runs for statistics
    python train.py --epochs 500 --lr 0.01   # Custom hyperparameters
    
Example:
    $ python train.py --runs 10 --save-plots
    
    This will:
    1. Train GAT 10 times with different random seeds
    2. Report mean ± std accuracy
    3. Save training curves and results
"""

import argparse
import os
import sys
import time
from pathlib import Path

import torch
import numpy as np
import yaml

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.data import load_cora_data
from src.models import GraphAttentionNetwork
from src.training import GATTrainer, TrainingConfig
from src.evaluation import (
    plot_training_curves,
    plot_results_comparison,
    compute_classification_report,
    create_summary_table
)


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Train Graph Attention Network on Cora dataset",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Training parameters
    parser.add_argument(
        "--runs", type=int, default=1,
        help="Number of training runs"
    )
    parser.add_argument(
        "--epochs", type=int, default=1000,
        help="Maximum number of training epochs"
    )
    parser.add_argument(
        "--lr", type=float, default=0.005,
        help="Learning rate"
    )
    parser.add_argument(
        "--weight-decay", type=float, default=5e-4,
        help="L2 regularization weight"
    )
    parser.add_argument(
        "--dropout", type=float, default=0.6,
        help="Dropout probability"
    )
    parser.add_argument(
        "--patience", type=int, default=100,
        help="Early stopping patience"
    )
    
    # Model architecture
    parser.add_argument(
        "--hidden-dim", type=int, default=8,
        help="Hidden dimension per attention head"
    )
    parser.add_argument(
        "--num-heads", type=int, default=8,
        help="Number of attention heads in first layer"
    )
    
    # Device
    parser.add_argument(
        "--device", type=str, default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Device to use for training"
    )
    
    # Output
    parser.add_argument(
        "--output-dir", type=str, default="outputs",
        help="Directory for output files"
    )
    parser.add_argument(
        "--save-plots", action="store_true",
        help="Save training plots"
    )
    parser.add_argument(
        "--quiet", action="store_true",
        help="Suppress detailed output"
    )
    
    # Reproducibility
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed (for single run)"
    )
    
    return parser.parse_args()


def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # Make CUDA operations deterministic
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def create_model(args) -> GraphAttentionNetwork:
    """Create GAT model with specified architecture."""
    return GraphAttentionNetwork(
        num_node_features=1433,  # Cora feature dimension
        num_classes=7,          # Cora classes
        hidden_dims=[args.hidden_dim, 7],
        num_heads=[args.num_heads, 1],
        dropout=args.dropout,
        leaky_slope=0.2
    )


def single_run(args, graph_data, run_id: int = 1, seed: int = 42):
    """Execute a single training run."""
    set_seed(seed)
    
    # Create model
    model = create_model(args)
    
    # Training configuration
    config = TrainingConfig(
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        max_epochs=args.epochs,
        patience=args.patience,
        log_interval=50 if not args.quiet else args.epochs + 1,
        verbose=not args.quiet,
        checkpoint_dir=os.path.join(args.output_dir, "checkpoints"),
        device=args.device
    )
    
    # Train
    trainer = GATTrainer(model, graph_data, config)
    history = trainer.train()
    
    # Evaluate on test set
    test_results = trainer.evaluate()
    
    return {
        'trainer': trainer,
        'history': history,
        'test_accuracy': test_results['accuracy'],
        'test_loss': test_results['loss'],
        'val_accuracy': history.best_val_accuracy
    }


def main():
    """Main entry point."""
    args = parse_arguments()
    
    # Create output directory
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    
    # Print header
    print("=" * 60)
    print("GAT CORA REPRODUCTION EXPERIMENT")
    print("=" * 60)
    print(f"Configuration:")
    print(f"  - Runs: {args.runs}")
    print(f"  - Max Epochs: {args.epochs}")
    print(f"  - Learning Rate: {args.lr}")
    print(f"  - Weight Decay: {args.weight_decay}")
    print(f"  - Dropout: {args.dropout}")
    print(f"  - Architecture: [{args.hidden_dim}×{args.num_heads}, 7×1]")
    print(f"  - Device: {args.device}")
    print("=" * 60)
    
    # Load data
    print("\nLoading Cora dataset...")
    graph_data = load_cora_data(data_dir="./data/cora")
    
    # Determine device
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    print(f"Using device: {device}")
    
    # Run experiments
    if args.runs == 1:
        # Single run
        print("\n" + "-" * 60)
        print("Starting single training run...")
        print("-" * 60)
        
        start_time = time.time()
        result = single_run(args, graph_data, run_id=1, seed=args.seed)
        total_time = time.time() - start_time
        
        print("\n" + "=" * 60)
        print("RESULTS")
        print("=" * 60)
        print(f"Test Accuracy: {result['test_accuracy']*100:.2f}%")
        print(f"Best Validation Accuracy: {result['val_accuracy']*100:.2f}%")
        print(f"Total Training Time: {total_time:.2f}s")
        print("=" * 60)
        
        # Save training plots if requested
        if args.save_plots:
            history = result['history']
            fig = plot_training_curves(
                history.train_losses,
                history.val_losses,
                history.train_accuracies,
                history.val_accuracies,
                save_path=os.path.join(args.output_dir, "training_curves.png"),
                title=f"GAT on Cora (Test Acc: {result['test_accuracy']*100:.1f}%)"
            )
            
        # Detailed classification report
        trainer = result['trainer']
        preds, _ = trainer.get_predictions()
        
        class_names = [
            "Case_Based", "Genetic_Algorithms", "Neural_Networks",
            "Probabilistic_Methods", "Reinforcement_Learning",
            "Rule_Learning", "Theory"
        ]
        
        report = compute_classification_report(
            preds, graph_data.labels,
            class_names=class_names,
            mask=graph_data.test_mask
        )
        
        print("\nPer-Class Performance:")
        for cls in class_names:
            if cls in report['classification_report']:
                cls_metrics = report['classification_report'][cls]
                print(f"  {cls}: P={cls_metrics['precision']:.3f}, "
                      f"R={cls_metrics['recall']:.3f}, "
                      f"F1={cls_metrics['f1-score']:.3f}")
    
    else:
        # Multiple runs for statistical significance
        results = {
            'test_accuracies': [],
            'val_accuracies': [],
            'training_times': []
        }
        
        for run in range(args.runs):
            print(f"\n{'='*60}")
            print(f"RUN {run + 1}/{args.runs}")
            print('='*60)
            
            seed = args.seed + run
            start_time = time.time()
            
            result = single_run(args, graph_data, run_id=run+1, seed=seed)
            
            training_time = time.time() - start_time
            
            results['test_accuracies'].append(result['test_accuracy'])
            results['val_accuracies'].append(result['val_accuracy'])
            results['training_times'].append(training_time)
            
            print(f"Run {run+1} Test Accuracy: {result['test_accuracy']*100:.2f}%")
        
        # Print summary
        summary = create_summary_table(results)
        print("\n" + summary)
        
        # Save summary to file
        summary_path = os.path.join(args.output_dir, "results_summary.txt")
        with open(summary_path, 'w') as f:
            f.write(summary)
        print(f"\nResults saved to {summary_path}")
        
        # Save plots
        if args.save_plots:
            fig = plot_results_comparison(
                results,
                save_path=os.path.join(args.output_dir, "results_comparison.png")
            )
    
    print("\nExperiment complete!")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())