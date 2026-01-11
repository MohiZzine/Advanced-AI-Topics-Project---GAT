# Location: compare_models.py
#!/usr/bin/env python3
"""
GAT vs GCN Comparison Script

Compare learned attention (GAT) vs fixed aggregation (GCN) on Cora.

This is the main experiment to answer:
"Can learned attention outperform fixed aggregation?"

Usage:
    python compare_models.py                    # Quick comparison (1 run each)
    python compare_models.py --runs 10          # Statistical comparison
    python compare_models.py --runs 10 --save   # Save plots and results
"""

import argparse
import os
import sys
import time
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List

import torch
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))

from src.data import load_cora_data
from src.models import GraphAttentionNetwork, GraphConvNetwork
from src.training import GATTrainer, TrainingConfig


@dataclass
class ExperimentResults:
    """Container for experiment results."""
    model_name: str
    test_accuracies: List[float]
    val_accuracies: List[float]
    training_times: List[float]
    
    @property
    def mean_acc(self) -> float:
        return np.mean(self.test_accuracies) * 100
    
    @property
    def std_acc(self) -> float:
        return np.std(self.test_accuracies) * 100
    
    @property
    def mean_time(self) -> float:
        return np.mean(self.training_times)


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Compare GAT (learned attention) vs GCN (fixed aggregation)"
    )
    
    parser.add_argument("--runs", type=int, default=1,
                       help="Number of runs per model")
    parser.add_argument("--epochs", type=int, default=1000,
                       help="Max epochs per run")
    parser.add_argument("--patience", type=int, default=100,
                       help="Early stopping patience")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--save", action="store_true",
                       help="Save plots and results")
    parser.add_argument("--seed", type=int, default=42)
    
    return parser.parse_args()


def set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True


def create_gat_model() -> GraphAttentionNetwork:
    """Create GAT with standard Cora config."""
    return GraphAttentionNetwork(
        num_node_features=1433,
        num_classes=7,
        hidden_dims=[8, 7],
        num_heads=[8, 1],
        dropout=0.6
    )


def create_gcn_model() -> GraphConvNetwork:
    """Create GCN with comparable config."""
    return GraphConvNetwork(
        num_node_features=1433,
        num_classes=7,
        hidden_dim=64,  # 8 heads × 8 features = 64
        dropout=0.6
    )


def train_model(model, graph_data, args, model_name: str, seed: int) -> Dict:
    """Train a single model and return results."""
    config = TrainingConfig(
        learning_rate=0.005,
        weight_decay=5e-4,
        max_epochs=args.epochs,
        patience=args.patience,
        log_interval=100,
        verbose=True,
        checkpoint_dir=os.path.join(args.output_dir, f"checkpoints_{model_name.lower()}"),
        device=args.device
    )
    
    trainer = GATTrainer(model, graph_data, config)
    history = trainer.train()
    test_results = trainer.evaluate()
    
    return {
        'test_accuracy': test_results['accuracy'],
        'val_accuracy': history.best_val_accuracy,
        'history': history
    }


def run_experiments(args, graph_data) -> Dict[str, ExperimentResults]:
    """Run experiments for both models."""
    results = {}
    
    for model_name, model_fn in [("GAT", create_gat_model), ("GCN", create_gcn_model)]:
        print("\n" + "=" * 60)
        print(f"TRAINING {model_name}")
        if model_name == "GAT":
            print("(Learned Attention Weights)")
        else:
            print("(Fixed Aggregation)")
        print("=" * 60)
        
        test_accs = []
        val_accs = []
        times = []
        
        for run in range(args.runs):
            if args.runs > 1:
                print(f"\n--- {model_name} Run {run + 1}/{args.runs} ---")
            
            seed = args.seed + run
            set_seed(seed)
            
            model = model_fn()
            print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
            
            start_time = time.time()
            result = train_model(model, graph_data, args, model_name, seed)
            elapsed = time.time() - start_time
            
            test_accs.append(result['test_accuracy'])
            val_accs.append(result['val_accuracy'])
            times.append(elapsed)
            
            print(f"{model_name} Test Accuracy: {result['test_accuracy']*100:.2f}%")
        
        results[model_name] = ExperimentResults(
            model_name=model_name,
            test_accuracies=test_accs,
            val_accuracies=val_accs,
            training_times=times
        )
    
    return results


def plot_comparison(results: Dict[str, ExperimentResults], save_path: str = None):
    """Create comparison visualization."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    
    models = list(results.keys())
    colors = {'GAT': '#2ecc71', 'GCN': '#3498db'}
    
    # Plot 1: Accuracy comparison (bar chart)
    ax1 = axes[0]
    means = [results[m].mean_acc for m in models]
    stds = [results[m].std_acc for m in models]
    x = np.arange(len(models))
    bars = ax1.bar(x, means, yerr=stds, capsize=5, 
                   color=[colors[m] for m in models], edgecolor='black', linewidth=1.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, fontsize=12)
    ax1.set_ylabel('Test Accuracy (%)', fontsize=11)
    ax1.set_title('Accuracy Comparison', fontsize=12, fontweight='bold')
    ax1.set_ylim(70, 90)
    
    # Add value labels on bars
    for bar, mean, std in zip(bars, means, stds):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + std + 0.5,
                f'{mean:.1f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    # Add paper reference line
    ax1.axhline(y=83.0, color='red', linestyle='--', alpha=0.7, label='Paper (GAT): 83.0%')
    ax1.legend(loc='lower right')
    
    # Plot 2: Box plot of accuracies
    ax2 = axes[1]
    data = [np.array(results[m].test_accuracies) * 100 for m in models]
    bp = ax2.boxplot(data, tick_labels=models, patch_artist=True)
    for patch, model in zip(bp['boxes'], models):
        patch.set_facecolor(colors[model])
        patch.set_alpha(0.7)
    ax2.set_ylabel('Test Accuracy (%)', fontsize=11)
    ax2.set_title('Accuracy Distribution', fontsize=12, fontweight='bold')
    ax2.set_ylim(70, 90)
    
    # Plot 3: Training time comparison
    ax3 = axes[2]
    time_means = [results[m].mean_time for m in models]
    bars = ax3.bar(x, time_means, color=[colors[m] for m in models], 
                   edgecolor='black', linewidth=1.5)
    ax3.set_xticks(x)
    ax3.set_xticklabels(models, fontsize=12)
    ax3.set_ylabel('Training Time (s)', fontsize=11)
    ax3.set_title('Training Time', fontsize=12, fontweight='bold')
    
    for bar, t in zip(bars, time_means):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                f'{t:.1f}s', ha='center', va='bottom', fontsize=11)
    
    plt.suptitle('GAT (Learned Attention) vs GCN (Fixed Aggregation) on Cora',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"\nPlot saved to {save_path}")
    
    return fig


def print_summary(results: Dict[str, ExperimentResults]):
    """Print formatted comparison summary."""
    print("\n")
    print("=" * 70)
    print("COMPARISON RESULTS: LEARNED ATTENTION vs FIXED AGGREGATION")
    print("=" * 70)
    
    print("\n┌─────────────────────────────────────────────────────────────────┐")
    print("│                        TEST ACCURACY                            │")
    print("├─────────────────────────────────────────────────────────────────┤")
    
    for name, res in results.items():
        agg_type = "Learned Attention" if name == "GAT" else "Fixed Aggregation"
        print(f"│  {name:4s} ({agg_type:18s}):  {res.mean_acc:5.1f}% ± {res.std_acc:4.1f}%          │")
    
    print("├─────────────────────────────────────────────────────────────────┤")
    print("│  Paper Reference (GAT):            83.0% ± 0.7%                 │")
    print("│  Paper Reference (GCN):            81.5%                        │")
    print("└─────────────────────────────────────────────────────────────────┘")
    
    # Determine winner
    gat_acc = results['GAT'].mean_acc
    gcn_acc = results['GCN'].mean_acc
    diff = gat_acc - gcn_acc
    
    print("\n" + "=" * 70)
    print("CONCLUSION")
    print("=" * 70)
    
    if diff > 0.5:
        print(f"✓ GAT outperforms GCN by {diff:.1f}%")
        print("✓ LEARNED ATTENTION > FIXED AGGREGATION")
        print("\nAnswer: YES, learned attention CAN outperform fixed aggregation!")
    elif diff < -0.5:
        print(f"✗ GCN outperforms GAT by {-diff:.1f}%")
        print("✗ FIXED AGGREGATION > LEARNED ATTENTION")
        print("\nAnswer: NO, learned attention does NOT outperform fixed aggregation.")
    else:
        print(f"≈ GAT and GCN perform similarly (difference: {diff:.1f}%)")
        print("\nAnswer: Results are comparable, more runs may be needed.")
    
    print("=" * 70)


def save_results_to_file(results: Dict[str, ExperimentResults], filepath: str):
    """Save results to text file."""
    with open(filepath, 'w') as f:
        f.write("=" * 70 + "\n")
        f.write("GAT vs GCN COMPARISON RESULTS\n")
        f.write("Research Question: Can learned attention outperform fixed aggregation?\n")
        f.write("=" * 70 + "\n\n")
        
        f.write("MODELS:\n")
        f.write("  - GAT: Graph Attention Network (LEARNED attention weights)\n")
        f.write("  - GCN: Graph Convolutional Network (FIXED aggregation)\n\n")
        
        f.write("RESULTS:\n")
        for name, res in results.items():
            f.write(f"\n{name}:\n")
            f.write(f"  Test Accuracy: {res.mean_acc:.1f}% ± {res.std_acc:.1f}%\n")
            f.write(f"  All runs: {[f'{a*100:.1f}%' for a in res.test_accuracies]}\n")
            f.write(f"  Training time: {res.mean_time:.1f}s (avg)\n")
        
        f.write("\n" + "=" * 70 + "\n")
        f.write("PAPER REFERENCES:\n")
        f.write("  GAT (Veličković et al., 2018): 83.0% ± 0.7%\n")
        f.write("  GCN (Kipf & Welling, 2017): 81.5%\n")
        f.write("=" * 70 + "\n")
        
        # Conclusion
        gat_acc = results['GAT'].mean_acc
        gcn_acc = results['GCN'].mean_acc
        diff = gat_acc - gcn_acc
        
        f.write("\nCONCLUSION:\n")
        if diff > 0.5:
            f.write(f"GAT outperforms GCN by {diff:.1f}%\n")
            f.write("ANSWER: YES, learned attention CAN outperform fixed aggregation.\n")
        elif diff < -0.5:
            f.write(f"GCN outperforms GAT by {-diff:.1f}%\n")
            f.write("ANSWER: NO, learned attention does NOT outperform fixed aggregation.\n")
        else:
            f.write(f"Results are comparable (difference: {diff:.1f}%)\n")
    
    print(f"Results saved to {filepath}")


def main():
    args = parse_arguments()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    
    print("=" * 70)
    print("GAT vs GCN COMPARISON EXPERIMENT")
    print("=" * 70)
    print("Research Question: Can learned attention outperform fixed aggregation?")
    print("=" * 70)
    print(f"\nConfiguration:")
    print(f"  - Runs per model: {args.runs}")
    print(f"  - Max epochs: {args.epochs}")
    print(f"  - Early stopping patience: {args.patience}")
    print("=" * 70)
    
    # Load data
    print("\nLoading Cora dataset...")
    graph_data = load_cora_data(data_dir="./data/cora")
    
    # Run experiments
    results = run_experiments(args, graph_data)
    
    # Print summary
    print_summary(results)
    
    # Save results if requested
    if args.save:
        # Save plot
        plot_comparison(
            results,
            save_path=os.path.join(args.output_dir, "gat_vs_gcn_comparison.png")
        )
        
        # Save text results
        save_results_to_file(
            results,
            os.path.join(args.output_dir, "comparison_results.txt")
        )
    else:
        # Just show plot
        plot_comparison(results)
        plt.show()
    
    print("\nExperiment complete!")
    return 0


if __name__ == "__main__":
    sys.exit(main())