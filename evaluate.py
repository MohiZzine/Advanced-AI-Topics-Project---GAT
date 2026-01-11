#!/usr/bin/env python3
"""
GAT Evaluation Script

Load a trained GAT model and evaluate on test set.

Usage:
    python evaluate.py --checkpoint checkpoints/best_model.pt
"""

import argparse
import sys
from pathlib import Path

import torch

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.data import load_cora_data
from src.models import GraphAttentionNetwork
from src.evaluation import (
    compute_classification_report,
    plot_confusion_matrix
)


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Evaluate trained GAT model on Cora test set"
    )
    
    parser.add_argument(
        "--checkpoint", type=str, 
        default="checkpoints/best_model.pt",
        help="Path to model checkpoint"
    )
    parser.add_argument(
        "--device", type=str, default="auto",
        help="Device to use"
    )
    parser.add_argument(
        "--save-confusion", action="store_true",
        help="Save confusion matrix plot"
    )
    parser.add_argument(
        "--output-dir", type=str, default="outputs",
        help="Directory for output files"
    )
    
    return parser.parse_args()


def main():
    args = parse_arguments()
    
    # Check checkpoint exists
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        print(f"Error: Checkpoint not found at {checkpoint_path}")
        print("Please train a model first with: python train.py")
        return 1
    
    # Determine device
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    
    print("=" * 60)
    print("GAT MODEL EVALUATION")
    print("=" * 60)
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Device: {device}")
    
    # Load data
    print("\nLoading Cora dataset...")
    graph_data = load_cora_data(data_dir="./data/cora", device=str(device))
    
    # Create model with standard Cora architecture
    model = GraphAttentionNetwork(
        num_node_features=1433,
        num_classes=7,
        hidden_dims=[8, 7],
        num_heads=[8, 1],
        dropout=0.6
    ).to(device)
    
    # Load checkpoint
    print("Loading model weights...")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Evaluate
    model.eval()
    with torch.no_grad():
        logits = model(graph_data.node_features, graph_data.edge_index)
        predictions = logits.argmax(dim=1)
    
    # Compute metrics
    class_names = [
        "Case_Based", "Genetic_Algorithms", "Neural_Networks",
        "Probabilistic_Methods", "Reinforcement_Learning",
        "Rule_Learning", "Theory"
    ]
    
    # Test set evaluation
    test_correct = (predictions[graph_data.test_mask] == 
                   graph_data.labels[graph_data.test_mask]).sum().item()
    test_total = graph_data.test_mask.sum().item()
    test_acc = test_correct / test_total
    
    print("\n" + "=" * 60)
    print("TEST SET RESULTS")
    print("=" * 60)
    print(f"Test Accuracy: {test_acc * 100:.2f}%")
    print(f"Correct: {test_correct}/{test_total}")
    
    # Detailed report
    report = compute_classification_report(
        predictions, graph_data.labels,
        class_names=class_names,
        mask=graph_data.test_mask
    )
    
    print("\nPer-Class Performance:")
    print("-" * 50)
    print(f"{'Class':<25} {'Precision':>10} {'Recall':>10} {'F1':>10}")
    print("-" * 50)
    
    for cls in class_names:
        if cls in report['classification_report']:
            m = report['classification_report'][cls]
            print(f"{cls:<25} {m['precision']:>10.3f} {m['recall']:>10.3f} {m['f1-score']:>10.3f}")
    
    print("-" * 50)
    
    # Confusion matrix
    if args.save_confusion:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        fig = plot_confusion_matrix(
            report['confusion_matrix'],
            class_names=class_names,
            save_path=str(Path(args.output_dir) / "confusion_matrix.png"),
            title=f"Confusion Matrix (Accuracy: {test_acc*100:.1f}%)"
        )
    
    print("\nEvaluation complete!")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())