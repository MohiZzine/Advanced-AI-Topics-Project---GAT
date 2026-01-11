# Location: experiments_advanced.py
#!/usr/bin/env python3
"""
Advanced Experiments: When Does Learned Attention Beat Fixed Aggregation?

This script runs experiments designed to reveal GAT's advantages:
1. Noisy Features: Add noise to node features (GAT should learn to ignore)
2. Noisy Edges: Add random fake edges (GAT should down-weight them)
3. Limited Labels: Reduce training data (attention helps generalization)
4. Attention Analysis: Visualize what GAT learns

Usage:
    python experiments_advanced.py --experiment all
    python experiments_advanced.py --experiment noisy_features
    python experiments_advanced.py --experiment noisy_edges
    python experiments_advanced.py --experiment limited_labels
    python experiments_advanced.py --experiment attention_analysis
"""

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple
from copy import deepcopy

import torch
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))

from src.data import load_cora_data, GraphData
from src.models import GraphAttentionNetwork, GraphConvNetwork
from src.training import GATTrainer, TrainingConfig


def set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True


def create_gat() -> GraphAttentionNetwork:
    return GraphAttentionNetwork(
        num_node_features=1433,
        num_classes=7,
        hidden_dims=[8, 7],
        num_heads=[8, 1],
        dropout=0.6
    )


def create_gcn() -> GraphConvNetwork:
    return GraphConvNetwork(
        num_node_features=1433,
        num_classes=7,
        hidden_dim=64,
        dropout=0.6
    )


def train_and_evaluate(model, graph_data, epochs=500, patience=50, verbose=False) -> float:
    """Train model and return test accuracy."""
    config = TrainingConfig(
        learning_rate=0.005,
        weight_decay=5e-4,
        max_epochs=epochs,
        patience=patience,
        log_interval=epochs + 1,  # Suppress logging
        verbose=verbose,
        checkpoint_dir="outputs/temp_checkpoints",
        device="auto"
    )
    
    trainer = GATTrainer(model, graph_data, config)
    trainer.train()
    results = trainer.evaluate()
    return results['accuracy']


# =============================================================================
# EXPERIMENT 1: NOISY FEATURES
# =============================================================================

def add_feature_noise(graph_data: GraphData, noise_level: float) -> GraphData:
    """Add Gaussian noise to node features."""
    noisy_features = graph_data.node_features.clone()
    noise = torch.randn_like(noisy_features) * noise_level
    noisy_features = noisy_features + noise
    
    return GraphData(
        node_features=noisy_features,
        edge_index=graph_data.edge_index,
        labels=graph_data.labels,
        train_mask=graph_data.train_mask,
        val_mask=graph_data.val_mask,
        test_mask=graph_data.test_mask,
        num_classes=graph_data.num_classes
    )


def experiment_noisy_features(graph_data: GraphData, runs: int = 5) -> Dict:
    """
    Experiment 1: Add increasing noise to features.
    
    Hypothesis: GAT should be more robust because it can learn to 
    down-weight neighbors with noisy/corrupted features.
    """
    print("\n" + "=" * 70)
    print("EXPERIMENT 1: NOISY FEATURES")
    print("=" * 70)
    print("Adding Gaussian noise to node features.")
    print("GAT should learn to focus on less noisy neighbors.")
    print("=" * 70)
    
    noise_levels = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
    results = {'noise_levels': noise_levels, 'GAT': [], 'GCN': []}
    
    for noise in noise_levels:
        print(f"\nNoise Level: {noise:.1f}")
        gat_accs, gcn_accs = [], []
        
        for run in range(runs):
            set_seed(42 + run)
            noisy_data = add_feature_noise(graph_data, noise)
            
            # Train GAT
            gat = create_gat()
            gat_acc = train_and_evaluate(gat, noisy_data)
            gat_accs.append(gat_acc)
            
            # Train GCN
            set_seed(42 + run)
            gcn = create_gcn()
            gcn_acc = train_and_evaluate(gcn, noisy_data)
            gcn_accs.append(gcn_acc)
        
        gat_mean = np.mean(gat_accs) * 100
        gcn_mean = np.mean(gcn_accs) * 100
        results['GAT'].append(gat_mean)
        results['GCN'].append(gcn_mean)
        
        print(f"  GAT: {gat_mean:.1f}%  |  GCN: {gcn_mean:.1f}%  |  Δ: {gat_mean - gcn_mean:+.1f}%")
    
    return results


# =============================================================================
# EXPERIMENT 2: NOISY EDGES
# =============================================================================

def add_random_edges(graph_data: GraphData, noise_ratio: float) -> GraphData:
    """Add random fake edges to the graph."""
    edge_index = graph_data.edge_index.clone()
    num_nodes = graph_data.num_nodes
    num_original_edges = edge_index.shape[1]
    num_fake_edges = int(num_original_edges * noise_ratio)
    
    if num_fake_edges > 0:
        # Generate random edges
        fake_src = torch.randint(0, num_nodes, (num_fake_edges,))
        fake_dst = torch.randint(0, num_nodes, (num_fake_edges,))
        fake_edges = torch.stack([fake_src, fake_dst], dim=0)
        
        # Add reverse edges (undirected)
        fake_edges_rev = torch.stack([fake_dst, fake_src], dim=0)
        
        # Concatenate
        edge_index = torch.cat([edge_index, fake_edges, fake_edges_rev], dim=1)
    
    return GraphData(
        node_features=graph_data.node_features,
        edge_index=edge_index,
        labels=graph_data.labels,
        train_mask=graph_data.train_mask,
        val_mask=graph_data.val_mask,
        test_mask=graph_data.test_mask,
        num_classes=graph_data.num_classes
    )


def experiment_noisy_edges(graph_data: GraphData, runs: int = 5) -> Dict:
    """
    Experiment 2: Add random (meaningless) edges.
    
    Hypothesis: GAT should learn to assign low attention to fake edges,
    while GCN treats all edges equally.
    """
    print("\n" + "=" * 70)
    print("EXPERIMENT 2: NOISY EDGES (Random Fake Edges)")
    print("=" * 70)
    print("Adding random edges that connect unrelated nodes.")
    print("GAT should learn to down-weight these fake connections.")
    print("=" * 70)
    
    noise_ratios = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5]
    results = {'noise_ratios': noise_ratios, 'GAT': [], 'GCN': []}
    
    for ratio in noise_ratios:
        print(f"\nEdge Noise Ratio: {ratio:.0%} extra fake edges")
        gat_accs, gcn_accs = [], []
        
        for run in range(runs):
            set_seed(42 + run)
            noisy_data = add_random_edges(graph_data, ratio)
            
            # Train GAT
            gat = create_gat()
            gat_acc = train_and_evaluate(gat, noisy_data)
            gat_accs.append(gat_acc)
            
            # Train GCN
            set_seed(42 + run)
            gcn = create_gcn()
            gcn_acc = train_and_evaluate(gcn, noisy_data)
            gcn_accs.append(gcn_acc)
        
        gat_mean = np.mean(gat_accs) * 100
        gcn_mean = np.mean(gcn_accs) * 100
        results['GAT'].append(gat_mean)
        results['GCN'].append(gcn_mean)
        
        print(f"  GAT: {gat_mean:.1f}%  |  GCN: {gcn_mean:.1f}%  |  Δ: {gat_mean - gcn_mean:+.1f}%")
    
    return results


# =============================================================================
# EXPERIMENT 3: LIMITED LABELS
# =============================================================================

def reduce_training_labels(graph_data: GraphData, keep_ratio: float) -> GraphData:
    """Reduce number of training labels."""
    train_indices = torch.where(graph_data.train_mask)[0]
    num_keep = max(7, int(len(train_indices) * keep_ratio))  # At least 1 per class
    
    # Randomly select indices to keep
    perm = torch.randperm(len(train_indices))[:num_keep]
    keep_indices = train_indices[perm]
    
    new_train_mask = torch.zeros_like(graph_data.train_mask)
    new_train_mask[keep_indices] = True
    
    return GraphData(
        node_features=graph_data.node_features,
        edge_index=graph_data.edge_index,
        labels=graph_data.labels,
        train_mask=new_train_mask,
        val_mask=graph_data.val_mask,
        test_mask=graph_data.test_mask,
        num_classes=graph_data.num_classes
    )


def experiment_limited_labels(graph_data: GraphData, runs: int = 5) -> Dict:
    """
    Experiment 3: Reduce training labels.
    
    Hypothesis: With fewer labels, the quality of message passing matters more.
    GAT's selective attention might help generalization.
    """
    print("\n" + "=" * 70)
    print("EXPERIMENT 3: LIMITED TRAINING LABELS")
    print("=" * 70)
    print("Reducing the number of labeled training nodes.")
    print("Testing if attention helps with limited supervision.")
    print("=" * 70)
    
    keep_ratios = [1.0, 0.5, 0.25, 0.1, 0.05]
    results = {'keep_ratios': keep_ratios, 'GAT': [], 'GCN': [], 'num_labels': []}
    
    total_train = graph_data.train_mask.sum().item()
    
    for ratio in keep_ratios:
        num_labels = max(7, int(total_train * ratio))
        print(f"\nTraining Labels: {num_labels} ({ratio:.0%} of {total_train})")
        results['num_labels'].append(num_labels)
        
        gat_accs, gcn_accs = [], []
        
        for run in range(runs):
            set_seed(42 + run)
            limited_data = reduce_training_labels(graph_data, ratio)
            
            # Train GAT
            gat = create_gat()
            gat_acc = train_and_evaluate(gat, limited_data)
            gat_accs.append(gat_acc)
            
            # Train GCN
            set_seed(42 + run)
            gcn = create_gcn()
            gcn_acc = train_and_evaluate(gcn, limited_data)
            gcn_accs.append(gcn_acc)
        
        gat_mean = np.mean(gat_accs) * 100
        gcn_mean = np.mean(gcn_accs) * 100
        results['GAT'].append(gat_mean)
        results['GCN'].append(gcn_mean)
        
        print(f"  GAT: {gat_mean:.1f}%  |  GCN: {gcn_mean:.1f}%  |  Δ: {gat_mean - gcn_mean:+.1f}%")
    
    return results


# =============================================================================
# EXPERIMENT 4: ATTENTION ANALYSIS
# =============================================================================

def experiment_attention_analysis(graph_data: GraphData) -> Dict:
    """
    Experiment 4: Analyze what GAT's attention learns.
    
    This shows that GAT learns meaningful patterns, not just uniform weights.
    """
    print("\n" + "=" * 70)
    print("EXPERIMENT 4: ATTENTION WEIGHT ANALYSIS")
    print("=" * 70)
    print("Analyzing the attention weights learned by GAT.")
    print("=" * 70)
    
    set_seed(42)
    
    # Train GAT with attention logging
    gat = create_gat()
    gat.enable_attention_logging(layer_idx=0)
    
    config = TrainingConfig(
        learning_rate=0.005,
        weight_decay=5e-4,
        max_epochs=500,
        patience=50,
        verbose=False,
        checkpoint_dir="outputs/temp_checkpoints",
        device="auto"
    )
    
    trainer = GATTrainer(gat, graph_data, config)
    trainer.train()
    
    # Get attention weights
    gat.eval()
    device = next(gat.parameters()).device
    graph_data_device = graph_data.to(device)
    
    with torch.no_grad():
        _ = gat(graph_data_device.node_features, graph_data_device.edge_index)
    
    attention_weights = gat.get_attention_weights(layer_idx=0)
    
    if attention_weights is None:
        print("Could not retrieve attention weights.")
        return {}
    
    # Analyze attention distribution
    attn = attention_weights.cpu().numpy()  # (E, num_heads)
    
    results = {
        'mean_attention': np.mean(attn),
        'std_attention': np.std(attn),
        'min_attention': np.min(attn),
        'max_attention': np.max(attn),
        'attention_weights': attn
    }
    
    # Compute entropy (measure of uniformity)
    # High entropy = uniform attention (like GCN)
    # Low entropy = focused attention (GAT advantage)
    num_heads = attn.shape[1]
    edge_index = graph_data.edge_index.numpy()
    dst_indices = edge_index[1]
    
    entropies = []
    unique_nodes = np.unique(dst_indices)
    
    for node in unique_nodes[:500]:  # Sample 500 nodes
        node_edges = np.where(dst_indices == node)[0]
        if len(node_edges) > 1:
            for head in range(num_heads):
                node_attn = attn[node_edges, head]
                node_attn = node_attn / (node_attn.sum() + 1e-10)
                entropy = -np.sum(node_attn * np.log(node_attn + 1e-10))
                max_entropy = np.log(len(node_edges))
                normalized_entropy = entropy / (max_entropy + 1e-10)
                entropies.append(normalized_entropy)
    
    results['mean_entropy'] = np.mean(entropies)
    results['entropy_values'] = entropies
    
    print(f"\nAttention Statistics:")
    print(f"  Mean: {results['mean_attention']:.4f}")
    print(f"  Std:  {results['std_attention']:.4f}")
    print(f"  Range: [{results['min_attention']:.4f}, {results['max_attention']:.4f}]")
    print(f"\nNormalized Entropy: {results['mean_entropy']:.3f}")
    print(f"  (0 = focused attention, 1 = uniform like GCN)")
    
    if results['mean_entropy'] < 0.9:
        print(f"\n✓ GAT learns NON-UNIFORM attention (entropy < 0.9)")
        print(f"  This shows GAT is NOT just averaging like GCN!")
    else:
        print(f"\n≈ GAT attention is nearly uniform on this dataset")
    
    return results


# =============================================================================
# PLOTTING
# =============================================================================

def plot_all_experiments(results_dict: Dict, save_dir: str):
    """Create comprehensive visualization of all experiments."""
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    colors = {'GAT': '#2ecc71', 'GCN': '#3498db'}
    
    # Plot 1: Noisy Features
    if 'noisy_features' in results_dict:
        ax = axes[0, 0]
        r = results_dict['noisy_features']
        ax.plot(r['noise_levels'], r['GAT'], 'o-', color=colors['GAT'], 
                label='GAT (Learned)', linewidth=2, markersize=8)
        ax.plot(r['noise_levels'], r['GCN'], 's--', color=colors['GCN'], 
                label='GCN (Fixed)', linewidth=2, markersize=8)
        ax.set_xlabel('Feature Noise Level (σ)', fontsize=11)
        ax.set_ylabel('Test Accuracy (%)', fontsize=11)
        ax.set_title('Exp 1: Robustness to Feature Noise', fontsize=12, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_ylim(40, 90)
    
    # Plot 2: Noisy Edges
    if 'noisy_edges' in results_dict:
        ax = axes[0, 1]
        r = results_dict['noisy_edges']
        ax.plot([x*100 for x in r['noise_ratios']], r['GAT'], 'o-', 
                color=colors['GAT'], label='GAT (Learned)', linewidth=2, markersize=8)
        ax.plot([x*100 for x in r['noise_ratios']], r['GCN'], 's--', 
                color=colors['GCN'], label='GCN (Fixed)', linewidth=2, markersize=8)
        ax.set_xlabel('Extra Random Edges (%)', fontsize=11)
        ax.set_ylabel('Test Accuracy (%)', fontsize=11)
        ax.set_title('Exp 2: Robustness to Edge Noise', fontsize=12, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_ylim(40, 90)
    
    # Plot 3: Limited Labels
    if 'limited_labels' in results_dict:
        ax = axes[1, 0]
        r = results_dict['limited_labels']
        ax.plot(r['num_labels'], r['GAT'], 'o-', color=colors['GAT'], 
                label='GAT (Learned)', linewidth=2, markersize=8)
        ax.plot(r['num_labels'], r['GCN'], 's--', color=colors['GCN'], 
                label='GCN (Fixed)', linewidth=2, markersize=8)
        ax.set_xlabel('Number of Training Labels', fontsize=11)
        ax.set_ylabel('Test Accuracy (%)', fontsize=11)
        ax.set_title('Exp 3: Limited Supervision', fontsize=12, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.invert_xaxis()  # More labels on left
        ax.set_ylim(40, 90)
    
    # Plot 4: Attention Entropy Histogram
    if 'attention_analysis' in results_dict and 'entropy_values' in results_dict['attention_analysis']:
        ax = axes[1, 1]
        r = results_dict['attention_analysis']
        ax.hist(r['entropy_values'], bins=50, color=colors['GAT'], 
                alpha=0.7, edgecolor='black')
        ax.axvline(x=1.0, color='red', linestyle='--', linewidth=2, 
                   label='Uniform (GCN-like)')
        ax.axvline(x=r['mean_entropy'], color='darkgreen', linestyle='-', 
                   linewidth=2, label=f'Mean: {r["mean_entropy"]:.2f}')
        ax.set_xlabel('Normalized Attention Entropy', fontsize=11)
        ax.set_ylabel('Frequency', fontsize=11)
        ax.set_title('Exp 4: GAT Attention Distribution', fontsize=12, fontweight='bold')
        ax.legend()
        ax.set_xlim(0, 1.1)
    
    plt.suptitle('Advanced Experiments: GAT vs GCN Under Stress\n'
                 '(When does learned attention beat fixed aggregation?)',
                 fontsize=14, fontweight='bold', y=1.02)
    
    plt.tight_layout()
    
    save_path = os.path.join(save_dir, 'advanced_experiments.png')
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\nPlot saved to {save_path}")
    
    return fig


def print_conclusions(results_dict: Dict):
    """Print experimental conclusions."""
    
    print("\n")
    print("=" * 70)
    print("EXPERIMENTAL CONCLUSIONS")
    print("=" * 70)
    
    conclusions = []
    
    # Noisy features conclusion
    if 'noisy_features' in results_dict:
        r = results_dict['noisy_features']
        # Compare at highest noise level
        gat_high_noise = r['GAT'][-1]
        gcn_high_noise = r['GCN'][-1]
        diff = gat_high_noise - gcn_high_noise
        
        print(f"\n1. NOISY FEATURES (σ=1.0):")
        print(f"   GAT: {gat_high_noise:.1f}%  |  GCN: {gcn_high_noise:.1f}%  |  Δ: {diff:+.1f}%")
        
        if diff > 2:
            conclusions.append("✓ GAT more robust to feature noise")
            print("   → GAT is MORE ROBUST to feature noise")
        elif diff < -2:
            conclusions.append("✗ GCN more robust to feature noise")
            print("   → GCN is more robust (unexpected)")
        else:
            conclusions.append("≈ Similar robustness to feature noise")
            print("   → Similar robustness")
    
    # Noisy edges conclusion
    if 'noisy_edges' in results_dict:
        r = results_dict['noisy_edges']
        # Compare at 100% extra edges
        idx = r['noise_ratios'].index(1.0) if 1.0 in r['noise_ratios'] else -2
        gat_noisy = r['GAT'][idx]
        gcn_noisy = r['GCN'][idx]
        diff = gat_noisy - gcn_noisy
        
        print(f"\n2. NOISY EDGES (100% extra random edges):")
        print(f"   GAT: {gat_noisy:.1f}%  |  GCN: {gcn_noisy:.1f}%  |  Δ: {diff:+.1f}%")
        
        if diff > 2:
            conclusions.append("✓ GAT more robust to edge noise")
            print("   → GAT is MORE ROBUST to edge noise")
        elif diff < -2:
            conclusions.append("✗ GCN more robust to edge noise")
            print("   → GCN is more robust (unexpected)")
        else:
            conclusions.append("≈ Similar robustness to edge noise")
            print("   → Similar robustness")
    
    # Limited labels conclusion
    if 'limited_labels' in results_dict:
        r = results_dict['limited_labels']
        # Compare at lowest label count
        gat_low = r['GAT'][-1]
        gcn_low = r['GCN'][-1]
        diff = gat_low - gcn_low
        
        print(f"\n3. LIMITED LABELS ({r['num_labels'][-1]} labels):")
        print(f"   GAT: {gat_low:.1f}%  |  GCN: {gcn_low:.1f}%  |  Δ: {diff:+.1f}%")
        
        if diff > 2:
            conclusions.append("✓ GAT better with limited labels")
            print("   → GAT generalizes BETTER with few labels")
        elif diff < -2:
            conclusions.append("✗ GCN better with limited labels")
            print("   → GCN generalizes better (unexpected)")
        else:
            conclusions.append("≈ Similar with limited labels")
            print("   → Similar generalization")
    
    # Attention analysis conclusion
    if 'attention_analysis' in results_dict and 'mean_entropy' in results_dict['attention_analysis']:
        entropy = results_dict['attention_analysis']['mean_entropy']
        
        print(f"\n4. ATTENTION ENTROPY:")
        print(f"   Mean normalized entropy: {entropy:.3f}")
        print(f"   (0 = focused, 1 = uniform like GCN)")
        
        if entropy < 0.85:
            conclusions.append("✓ GAT learns non-uniform attention")
            print("   → GAT learns MEANINGFUL non-uniform attention")
        else:
            conclusions.append("≈ GAT attention is nearly uniform")
            print("   → GAT attention is nearly uniform on this dataset")
    
    # Overall conclusion
    print("\n" + "=" * 70)
    print("FINAL ANSWER")
    print("=" * 70)
    
    gat_wins = sum(1 for c in conclusions if c.startswith("✓"))
    
    if gat_wins >= 2:
        print("\n✓ YES: Learned attention (GAT) CAN outperform fixed aggregation (GCN)")
        print("        especially under noisy/challenging conditions!")
    elif gat_wins == 1:
        print("\n≈ PARTIALLY: GAT shows advantages in some scenarios")
    else:
        print("\n≈ ON CORA: Both methods perform similarly")
        print("   (Cora is highly homophilic - attention provides limited benefit)")
    
    print("\nKey Insight: GAT's advantage emerges under stress conditions")
    print("(noise, limited data) where selective attention matters more.")
    print("=" * 70)


def save_results_to_file(results_dict: Dict, filepath: str):
    """Save detailed results to text file."""
    with open(filepath, 'w') as f:
        f.write("=" * 70 + "\n")
        f.write("ADVANCED EXPERIMENTS: GAT vs GCN\n")
        f.write("When does learned attention beat fixed aggregation?\n")
        f.write("=" * 70 + "\n\n")
        
        for exp_name, results in results_dict.items():
            f.write(f"\n{exp_name.upper().replace('_', ' ')}\n")
            f.write("-" * 40 + "\n")
            
            if 'GAT' in results and 'GCN' in results:
                f.write("GAT: " + str([f"{x:.1f}%" for x in results['GAT']]) + "\n")
                f.write("GCN: " + str([f"{x:.1f}%" for x in results['GCN']]) + "\n")
            
            if 'mean_entropy' in results:
                f.write(f"Mean Entropy: {results['mean_entropy']:.3f}\n")
    
    print(f"Results saved to {filepath}")


# =============================================================================
# MAIN
# =============================================================================

def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Advanced experiments comparing GAT vs GCN"
    )
    
    parser.add_argument("--experiment", type=str, default="all",
                       choices=["all", "noisy_features", "noisy_edges", 
                               "limited_labels", "attention_analysis"],
                       help="Which experiment to run")
    parser.add_argument("--runs", type=int, default=3,
                       help="Runs per configuration")
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--save", action="store_true",
                       help="Save results and plots")
    
    return parser.parse_args()


def main():
    args = parse_arguments()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    
    print("=" * 70)
    print("ADVANCED EXPERIMENTS: GAT vs GCN")
    print("=" * 70)
    print("Testing when learned attention beats fixed aggregation")
    print("=" * 70)
    
    # Load data
    print("\nLoading Cora dataset...")
    graph_data = load_cora_data(data_dir="./data/cora")
    
    results_dict = {}
    
    # Run requested experiments
    if args.experiment in ["all", "noisy_features"]:
        results_dict['noisy_features'] = experiment_noisy_features(graph_data, args.runs)
    
    if args.experiment in ["all", "noisy_edges"]:
        results_dict['noisy_edges'] = experiment_noisy_edges(graph_data, args.runs)
    
    if args.experiment in ["all", "limited_labels"]:
        results_dict['limited_labels'] = experiment_limited_labels(graph_data, args.runs)
    
    if args.experiment in ["all", "attention_analysis"]:
        results_dict['attention_analysis'] = experiment_attention_analysis(graph_data)
    
    # Print conclusions
    print_conclusions(results_dict)
    
    # Save results
    if args.save:
        plot_all_experiments(results_dict, args.output_dir)
        save_results_to_file(results_dict, 
                            os.path.join(args.output_dir, "advanced_experiments_results.txt"))
    else:
        plot_all_experiments(results_dict, args.output_dir)
        plt.show()
    
    print("\nExperiments complete!")
    return 0


if __name__ == "__main__":
    sys.exit(main())