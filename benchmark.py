#!/usr/bin/env python3
"""
GAT vs GCN Benchmark - Paper-faithful
"""

import argparse
import os
import sys
import time
import json
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))

from src.data import load_dataset, DATASET_INFO, GraphData
from src.models import GraphAttentionNetwork, GraphConvNetwork


@dataclass
class TrainingConfig:
    # GAT paper hyperparameters
    lr_gat: float = 0.005
    wd_gat: float = 0.0005  # L2 regularization
    dropout_gat: float = 0.6
    hidden_gat: int = 8
    heads_l1: int = 8
    heads_l2: int = 1
    
    # GCN paper hyperparameters
    lr_gcn: float = 0.01
    wd_gcn: float = 0.0005
    dropout_gcn: float = 0.5
    hidden_gcn: int = 16
    
    # Training
    max_epochs: int = 1000
    patience: int = 100


@dataclass
class BenchmarkResult:
    dataset: str
    model: str
    mean_acc: float
    std_acc: float
    all_accs: List[float]
    mean_time: float
    paper_acc: Optional[float] = None


def set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_model(model, data, optimizer, config, device):
    """Train with early stopping on validation accuracy."""
    data = data.to(device)
    model = model.to(device)
    
    best_val_acc = 0
    patience_counter = 0
    best_state = None
    
    start = time.time()
    
    for epoch in range(config.max_epochs):
        # Train
        model.train()
        optimizer.zero_grad()
        out = model(data.node_features, data.edge_index)
        loss = F.nll_loss(out[data.train_mask], data.labels[data.train_mask])
        loss.backward()
        optimizer.step()
        
        # Validate
        model.eval()
        with torch.no_grad():
            out = model(data.node_features, data.edge_index)
            val_pred = out[data.val_mask].argmax(dim=1)
            val_acc = (val_pred == data.labels[data.val_mask]).float().mean().item()
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= config.patience:
                break
    
    elapsed = time.time() - start
    
    # Load best and evaluate
    model.load_state_dict(best_state)
    model = model.to(device)
    model.eval()
    with torch.no_grad():
        out = model(data.node_features, data.edge_index)
        test_pred = out[data.test_mask].argmax(dim=1)
        test_acc = (test_pred == data.labels[data.test_mask]).float().mean().item()
    
    return test_acc, elapsed


def run_benchmark(datasets, num_runs, config, device):
    results = {}
    
    for dataset_name in datasets:
        print(f"\n{'='*60}")
        print(f"DATASET: {dataset_name.upper()}")
        print(f"{'='*60}")
        
        data = load_dataset(dataset_name)
        results[dataset_name] = {}
        
        # ===================== GAT =====================
        print(f"\n  GAT (Paper settings: lr={config.lr_gat}, wd={config.wd_gat}, dropout={config.dropout_gat})")
        print(f"  {'-'*50}")
        
        gat_accs = []
        gat_times = []
        
        for run in range(num_runs):
            set_seed(42 + run)
            
            model = GraphAttentionNetwork(
                num_features=data.num_features,
                num_classes=data.num_classes,
                hidden_dim=config.hidden_gat,
                num_heads_l1=config.heads_l1,
                num_heads_l2=config.heads_l2,
                dropout=config.dropout_gat
            )
            
            optimizer = optim.Adam(
                model.parameters(),
                lr=config.lr_gat,
                weight_decay=config.wd_gat
            )
            
            acc, elapsed = train_model(model, data, optimizer, config, device)
            gat_accs.append(acc)
            gat_times.append(elapsed)
            
            print(f"    Run {run+1:2d}/{num_runs}: {acc*100:.1f}% ({elapsed:.1f}s)")
        
        paper_gat = DATASET_INFO.get(dataset_name, {}).get('paper_gat')
        results[dataset_name]['gat'] = BenchmarkResult(
            dataset=dataset_name, model='gat',
            mean_acc=np.mean(gat_accs), std_acc=np.std(gat_accs),
            all_accs=gat_accs, mean_time=np.mean(gat_times),
            paper_acc=paper_gat
        )
        
        print(f"\n  GAT: {np.mean(gat_accs)*100:.1f}% ± {np.std(gat_accs)*100:.1f}%", end="")
        if paper_gat:
            print(f"  (Paper: {paper_gat}%)")
        else:
            print()
        
        # ===================== GCN =====================
        print(f"\n  GCN (Paper settings: lr={config.lr_gcn}, wd={config.wd_gcn}, dropout={config.dropout_gcn})")
        print(f"  {'-'*50}")
        
        gcn_accs = []
        gcn_times = []
        
        for run in range(num_runs):
            set_seed(42 + run)
            
            model = GraphConvNetwork(
                num_features=data.num_features,
                num_classes=data.num_classes,
                hidden_dim=config.hidden_gcn,
                dropout=config.dropout_gcn
            )
            
            optimizer = optim.Adam(
                model.parameters(),
                lr=config.lr_gcn,
                weight_decay=config.wd_gcn
            )
            
            acc, elapsed = train_model(model, data, optimizer, config, device)
            gcn_accs.append(acc)
            gcn_times.append(elapsed)
            
            print(f"    Run {run+1:2d}/{num_runs}: {acc*100:.1f}% ({elapsed:.1f}s)")
        
        paper_gcn = DATASET_INFO.get(dataset_name, {}).get('paper_gcn')
        results[dataset_name]['gcn'] = BenchmarkResult(
            dataset=dataset_name, model='gcn',
            mean_acc=np.mean(gcn_accs), std_acc=np.std(gcn_accs),
            all_accs=gcn_accs, mean_time=np.mean(gcn_times),
            paper_acc=paper_gcn
        )
        
        print(f"\n  GCN: {np.mean(gcn_accs)*100:.1f}% ± {np.std(gcn_accs)*100:.1f}%", end="")
        if paper_gcn:
            print(f"  (Paper: {paper_gcn}%)")
        else:
            print()
        
        # Compare
        diff = np.mean(gat_accs) - np.mean(gcn_accs)
        winner = "GAT" if diff > 0 else "GCN"
        print(f"\n  >>> {winner} wins by {abs(diff)*100:.1f}%")
    
    return results


def print_summary(results):
    print("\n" + "="*70)
    print("FINAL SUMMARY")
    print("="*70)
    print(f"{'Dataset':<12} {'GAT':<18} {'GCN':<18} {'Δ':<10} {'Winner':<8}")
    print("-"*70)
    
    for dataset, res in results.items():
        gat = res['gat']
        gcn = res['gcn']
        diff = gat.mean_acc - gcn.mean_acc
        winner = "GAT ✓" if diff > 0.001 else ("GCN" if diff < -0.001 else "Tie")
        
        print(f"{dataset.upper():<12} "
              f"{gat.mean_acc*100:.1f}% ± {gat.std_acc*100:.1f}%    "
              f"{gcn.mean_acc*100:.1f}% ± {gcn.std_acc*100:.1f}%    "
              f"{diff*100:+.1f}%     {winner}")
    
    print("-"*70)
    
    # Paper comparison
    print("\nComparison with Paper Results:")
    print(f"{'Dataset':<12} {'GAT (Ours)':<12} {'GAT (Paper)':<12} {'GCN (Ours)':<12} {'GCN (Paper)':<12}")
    print("-"*60)
    for dataset, res in results.items():
        gat = res['gat']
        gcn = res['gcn']
        print(f"{dataset.upper():<12} "
              f"{gat.mean_acc*100:.1f}%        "
              f"{gat.paper_acc or '-'}%        "
              f"{gcn.mean_acc*100:.1f}%        "
              f"{gcn.paper_acc or '-'}%")


def create_plots(results, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    
    datasets = list(results.keys())
    
    fig, axes = plt.subplots(1, len(datasets), figsize=(5*len(datasets), 5))
    if len(datasets) == 1:
        axes = [axes]
    
    colors = {'gat': '#e74c3c', 'gcn': '#3498db'}
    
    for idx, dataset in enumerate(datasets):
        ax = axes[idx]
        gat = results[dataset]['gat']
        gcn = results[dataset]['gcn']
        
        x = [0, 1, 2, 3]
        labels = ['GAT\n(Ours)', f'GAT\n(Paper)', 'GCN\n(Ours)', f'GCN\n(Paper)']
        values = [
            gat.mean_acc * 100,
            gat.paper_acc or 0,
            gcn.mean_acc * 100,
            gcn.paper_acc or 0
        ]
        errs = [gat.std_acc * 100, 0, gcn.std_acc * 100, 0]
        bar_colors = [colors['gat'], colors['gat'], colors['gcn'], colors['gcn']]
        alphas = [1.0, 0.5, 1.0, 0.5]
        
        bars = ax.bar(x, values, yerr=errs, capsize=4, color=bar_colors, edgecolor='black')
        for bar, alpha in zip(bars, alphas):
            bar.set_alpha(alpha)
        
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel('Test Accuracy (%)')
        ax.set_title(f'{dataset.upper()}', fontweight='bold')
        ax.set_ylim(60, 90)
        ax.grid(axis='y', alpha=0.3)
        
        # Add value labels
        for i, v in enumerate(values):
            if v > 0:
                ax.text(i, v + 1, f'{v:.1f}%', ha='center', fontsize=9)
    
    plt.suptitle('GAT vs GCN Benchmark Results', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'benchmark_results.png'), dpi=150, bbox_inches='tight')
    print(f"\nSaved: {output_dir}/benchmark_results.png")
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--datasets', nargs='+', default=['cora', 'citeseer', 'pubmed'])
    parser.add_argument('--runs', type=int, default=10)
    parser.add_argument('--output-dir', type=str, default='./outputs')
    parser.add_argument('--save', action='store_true')
    parser.add_argument('--device', type=str, default='auto')
    args = parser.parse_args()
    
    device = torch.device('cuda' if args.device == 'auto' and torch.cuda.is_available() else 'cpu')
    
    print("="*60)
    print("GAT vs GCN BENCHMARK (Paper-faithful)")
    print("="*60)
    print(f"Device: {device}")
    print(f"Runs: {args.runs}")
    
    config = TrainingConfig()
    results = run_benchmark(args.datasets, args.runs, config, device)
    
    print_summary(results)
    
    if args.save:
        create_plots(results, args.output_dir)
        
        # Save JSON
        output = {}
        for d, r in results.items():
            output[d] = {
                'gat': {'mean': r['gat'].mean_acc, 'std': r['gat'].std_acc, 'paper': r['gat'].paper_acc},
                'gcn': {'mean': r['gcn'].mean_acc, 'std': r['gcn'].std_acc, 'paper': r['gcn'].paper_acc}
            }
        with open(os.path.join(args.output_dir, 'results.json'), 'w') as f:
            json.dump(output, f, indent=2)
        print(f"Saved: {args.output_dir}/results.json")
    
    print("\nDone!")


if __name__ == "__main__":
    import torch.nn.functional as F
    main()