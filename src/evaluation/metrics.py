"""
Evaluation Metrics and Visualization Utilities

Provides functions for:
- Computing classification metrics
- Visualizing training progress
- Analyzing attention patterns
- Creating publication-ready figures
"""

import numpy as np
import torch
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib


def compute_accuracy(
    predictions: torch.Tensor,
    labels: torch.Tensor,
    mask: Optional[torch.Tensor] = None
) -> float:
    """
    Compute classification accuracy.
    
    Args:
        predictions: (N,) predicted class labels
        labels: (N,) ground truth labels
        mask: Optional boolean mask to select specific nodes
        
    Returns:
        Accuracy as a float between 0 and 1
    """
    if mask is not None:
        predictions = predictions[mask]
        labels = labels[mask]
    
    correct = (predictions == labels).sum().item()
    total = labels.shape[0]
    
    return correct / total


def compute_classification_report(
    predictions: torch.Tensor,
    labels: torch.Tensor,
    class_names: Optional[List[str]] = None,
    mask: Optional[torch.Tensor] = None
) -> Dict[str, Any]:
    """
    Compute detailed classification metrics.
    
    Args:
        predictions: (N,) predicted class labels
        labels: (N,) ground truth labels  
        class_names: Optional list of class names
        mask: Optional boolean mask
        
    Returns:
        Dictionary with per-class precision, recall, F1
    """
    from sklearn.metrics import classification_report, confusion_matrix
    
    if mask is not None:
        predictions = predictions[mask]
        labels = labels[mask]
    
    # Convert to numpy
    preds_np = predictions.cpu().numpy()
    labels_np = labels.cpu().numpy()
    
    # Get unique classes
    classes = np.unique(np.concatenate([preds_np, labels_np]))
    
    if class_names is None:
        class_names = [f"Class {i}" for i in classes]
    
    report = classification_report(
        labels_np, 
        preds_np, 
        target_names=class_names,
        output_dict=True
    )
    
    conf_matrix = confusion_matrix(labels_np, preds_np)
    
    return {
        'classification_report': report,
        'confusion_matrix': conf_matrix,
        'accuracy': report['accuracy']
    }


def plot_training_curves(
    train_losses: List[float],
    val_losses: List[float],
    train_accuracies: List[float],
    val_accuracies: List[float],
    save_path: Optional[str] = None,
    title: str = "GAT Training on Cora"
) -> plt.Figure:
    """
    Plot training and validation curves.
    
    Args:
        train_losses: Training loss per epoch
        val_losses: Validation loss per epoch
        train_accuracies: Training accuracy per epoch
        val_accuracies: Validation accuracy per epoch
        save_path: Optional path to save figure
        title: Figure title
        
    Returns:
        Matplotlib figure object
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    epochs = range(1, len(train_losses) + 1)
    
    # Loss plot
    ax1 = axes[0]
    ax1.plot(epochs, train_losses, 'b-', label='Train', linewidth=1.5)
    ax1.plot(epochs, val_losses, 'r-', label='Validation', linewidth=1.5)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Cross-Entropy Loss')
    ax1.set_title('Loss Curves')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Accuracy plot
    ax2 = axes[1]
    ax2.plot(epochs, [a * 100 for a in train_accuracies], 'b-', label='Train', linewidth=1.5)
    ax2.plot(epochs, [a * 100 for a in val_accuracies], 'r-', label='Validation', linewidth=1.5)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Accuracy Curves')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Mark best validation accuracy
    best_idx = np.argmax(val_accuracies)
    best_acc = val_accuracies[best_idx] * 100
    ax2.axhline(y=best_acc, color='r', linestyle='--', alpha=0.5)
    ax2.annotate(
        f'Best: {best_acc:.1f}%',
        xy=(best_idx + 1, best_acc),
        xytext=(10, 10),
        textcoords='offset points',
        fontsize=9,
        color='red'
    )
    
    fig.suptitle(title, fontsize=12, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to {save_path}")
    
    return fig


def plot_confusion_matrix(
    confusion_matrix: np.ndarray,
    class_names: Optional[List[str]] = None,
    save_path: Optional[str] = None,
    title: str = "Confusion Matrix"
) -> plt.Figure:
    """
    Plot confusion matrix heatmap.
    
    Args:
        confusion_matrix: (num_classes, num_classes) confusion matrix
        class_names: Optional list of class names
        save_path: Optional path to save figure
        title: Figure title
        
    Returns:
        Matplotlib figure object
    """
    num_classes = confusion_matrix.shape[0]
    
    if class_names is None:
        class_names = [f"Class {i}" for i in range(num_classes)]
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    im = ax.imshow(confusion_matrix, cmap='Blues')
    
    # Add colorbar
    cbar = ax.figure.colorbar(im, ax=ax)
    cbar.ax.set_ylabel("Count", rotation=-90, va="bottom")
    
    # Set ticks
    ax.set_xticks(np.arange(num_classes))
    ax.set_yticks(np.arange(num_classes))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    
    # Add text annotations
    thresh = confusion_matrix.max() / 2.
    for i in range(num_classes):
        for j in range(num_classes):
            color = "white" if confusion_matrix[i, j] > thresh else "black"
            ax.text(j, i, format(confusion_matrix[i, j], 'd'),
                   ha="center", va="center", color=color)
    
    ax.set_xlabel('Predicted Label')
    ax.set_ylabel('True Label')
    ax.set_title(title)
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to {save_path}")
    
    return fig


def plot_results_comparison(
    results: Dict[str, List[float]],
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot comparison of multiple training runs.
    
    Args:
        results: Dictionary with 'test_accuracies' key
        save_path: Optional path to save figure
        
    Returns:
        Matplotlib figure object
    """
    test_accs = np.array(results['test_accuracies']) * 100
    
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    
    # Histogram
    ax1 = axes[0]
    ax1.hist(test_accs, bins=10, edgecolor='black', alpha=0.7)
    ax1.axvline(test_accs.mean(), color='red', linestyle='--', 
                label=f'Mean: {test_accs.mean():.1f}%')
    ax1.set_xlabel('Test Accuracy (%)')
    ax1.set_ylabel('Frequency')
    ax1.set_title('Distribution of Test Accuracies')
    ax1.legend()
    
    # Box plot
    ax2 = axes[1]
    bp = ax2.boxplot(test_accs, vert=True, patch_artist=True)
    bp['boxes'][0].set_facecolor('lightblue')
    ax2.set_ylabel('Test Accuracy (%)')
    ax2.set_title('Summary Statistics')
    ax2.set_xticklabels(['GAT'])
    
    # Add annotations
    stats_text = (
        f"Mean: {test_accs.mean():.1f}%\n"
        f"Std: {test_accs.std():.1f}%\n"
        f"Min: {test_accs.min():.1f}%\n"
        f"Max: {test_accs.max():.1f}%"
    )
    ax2.text(1.3, test_accs.mean(), stats_text, fontsize=9,
             verticalalignment='center')
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to {save_path}")
    
    return fig


def create_summary_table(results: Dict[str, List[float]]) -> str:
    """
    Create a formatted summary table of results.
    
    Args:
        results: Dictionary with test accuracies and other metrics
        
    Returns:
        Formatted string table
    """
    test_accs = np.array(results['test_accuracies']) * 100
    val_accs = np.array(results.get('val_accuracies', [])) * 100
    times = np.array(results.get('training_times', []))
    
    lines = [
        "=" * 50,
        "GAT REPRODUCTION RESULTS",
        "=" * 50,
        f"Number of runs: {len(test_accs)}",
        "",
        "Test Accuracy:",
        f"  Mean ± Std: {test_accs.mean():.1f}% ± {test_accs.std():.1f}%",
        f"  Range: [{test_accs.min():.1f}%, {test_accs.max():.1f}%]",
    ]
    
    if len(val_accs) > 0:
        lines.extend([
            "",
            "Validation Accuracy:",
            f"  Mean ± Std: {val_accs.mean():.1f}% ± {val_accs.std():.1f}%",
        ])
    
    if len(times) > 0:
        lines.extend([
            "",
            "Training Time:",
            f"  Mean: {times.mean():.1f}s",
        ])
    
    lines.extend([
        "",
        "Reference (Paper): 83.0% ± 0.7%",
        "=" * 50,
    ])
    
    return "\n".join(lines)


# =============================================================================
# TESTING
# =============================================================================

if __name__ == "__main__":
    # Test visualization functions
    print("Testing visualization utilities...")
    
    # Generate dummy training data
    epochs = 100
    train_losses = [1.5 * np.exp(-0.03 * i) + 0.2 + np.random.normal(0, 0.05) 
                   for i in range(epochs)]
    val_losses = [1.5 * np.exp(-0.02 * i) + 0.3 + np.random.normal(0, 0.08) 
                 for i in range(epochs)]
    train_accs = [min(0.99, 0.3 + 0.6 * (1 - np.exp(-0.05 * i)) + np.random.normal(0, 0.02))
                 for i in range(epochs)]
    val_accs = [min(0.99, 0.2 + 0.5 * (1 - np.exp(-0.04 * i)) + np.random.normal(0, 0.03))
               for i in range(epochs)]
    
    # Plot training curves
    fig = plot_training_curves(
        train_losses, val_losses,
        train_accs, val_accs,
        title="Test Training Curves"
    )
    plt.show()
    
    print("Visualization test complete!")