"""
Training Utilities for Graph Attention Networks

Handles the training loop, validation, early stopping, and checkpointing
for GAT models on node classification tasks.
"""

import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Callable
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau

from ..data.cora_loader import GraphData


@dataclass
class TrainingConfig:
    """Configuration for GAT training."""
    
    # Optimization
    learning_rate: float = 0.005
    weight_decay: float = 5e-4  # L2 regularization
    
    # Training duration
    max_epochs: int = 1000
    
    # Early stopping
    patience: int = 100
    min_delta: float = 1e-4
    
    # Logging
    log_interval: int = 50
    verbose: bool = True
    
    # Checkpointing
    checkpoint_dir: str = "checkpoints"
    save_best: bool = True
    
    # Device
    device: str = "auto"  # "auto", "cuda", or "cpu"
    
    def get_device(self) -> torch.device:
        """Resolve device string to torch.device."""
        if self.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.device)


@dataclass
class TrainingHistory:
    """Container for training metrics over epochs."""
    
    train_losses: List[float] = field(default_factory=list)
    train_accuracies: List[float] = field(default_factory=list)
    val_losses: List[float] = field(default_factory=list)
    val_accuracies: List[float] = field(default_factory=list)
    
    best_val_accuracy: float = 0.0
    best_epoch: int = 0
    
    def update(
        self,
        epoch: int,
        train_loss: float,
        train_acc: float,
        val_loss: float,
        val_acc: float
    ) -> bool:
        """
        Update history with new epoch results.
        
        Returns:
            True if this is a new best validation accuracy
        """
        self.train_losses.append(train_loss)
        self.train_accuracies.append(train_acc)
        self.val_losses.append(val_loss)
        self.val_accuracies.append(val_acc)
        
        is_best = val_acc > self.best_val_accuracy
        if is_best:
            self.best_val_accuracy = val_acc
            self.best_epoch = epoch
        
        return is_best


class EarlyStopping:
    """
    Early stopping handler to prevent overfitting.
    
    Monitors validation loss or accuracy and stops training
    if no improvement is seen for 'patience' epochs.
    """
    
    def __init__(
        self,
        patience: int = 100,
        min_delta: float = 1e-4,
        mode: str = "max"  # "max" for accuracy, "min" for loss
    ):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        
        self.best_value = float('-inf') if mode == "max" else float('inf')
        self.counter = 0
        self.should_stop = False
    
    def step(self, value: float) -> bool:
        """
        Check if training should stop.
        
        Args:
            value: Current metric value (accuracy or loss)
            
        Returns:
            True if training should stop
        """
        if self.mode == "max":
            improved = value > self.best_value + self.min_delta
        else:
            improved = value < self.best_value - self.min_delta
        
        if improved:
            self.best_value = value
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        
        return self.should_stop
    
    def reset(self) -> None:
        """Reset early stopping state."""
        self.best_value = float('-inf') if self.mode == "max" else float('inf')
        self.counter = 0
        self.should_stop = False


class GATTrainer:
    """
    Trainer for Graph Attention Networks.
    
    Handles the complete training pipeline including:
    - Training loop with cross-entropy loss
    - Validation monitoring
    - Early stopping
    - Model checkpointing
    - Logging
    
    Example:
        >>> trainer = GATTrainer(model, graph_data, config)
        >>> history = trainer.train()
        >>> test_acc = trainer.evaluate()
    """
    
    def __init__(
        self,
        model: nn.Module,
        graph_data: GraphData,
        config: Optional[TrainingConfig] = None
    ):
        self.config = config or TrainingConfig()
        self.device = self.config.get_device()
        
        # Move model and data to device
        self.model = model.to(self.device)
        self.graph = graph_data.to(self.device)
        
        # Setup optimizer with L2 regularization
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay
        )
        
        # Loss function
        self.criterion = nn.CrossEntropyLoss()
        
        # Early stopping
        self.early_stopping = EarlyStopping(
            patience=self.config.patience,
            min_delta=self.config.min_delta,
            mode="max"  # Monitor validation accuracy
        )
        
        # Training history
        self.history = TrainingHistory()
        
        # Best model state
        self._best_model_state = None
        
        # Create checkpoint directory
        Path(self.config.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    
    def _train_epoch(self) -> Tuple[float, float]:
        """
        Execute one training epoch.
        
        Returns:
            (loss, accuracy) on training nodes
        """
        self.model.train()
        
        # Forward pass
        logits = self.model(self.graph.node_features, self.graph.edge_index)
        
        # Compute loss only on training nodes
        train_logits = logits[self.graph.train_mask]
        train_labels = self.graph.labels[self.graph.train_mask]
        
        loss = self.criterion(train_logits, train_labels)
        
        # Backward pass
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        # Compute accuracy
        with torch.no_grad():
            preds = train_logits.argmax(dim=1)
            accuracy = (preds == train_labels).float().mean().item()
        
        return loss.item(), accuracy
    
    @torch.no_grad()
    def _validate(self) -> Tuple[float, float]:
        """
        Evaluate on validation set.
        
        Returns:
            (loss, accuracy) on validation nodes
        """
        self.model.eval()
        
        # Forward pass
        logits = self.model(self.graph.node_features, self.graph.edge_index)
        
        # Compute metrics on validation nodes
        val_logits = logits[self.graph.val_mask]
        val_labels = self.graph.labels[self.graph.val_mask]
        
        loss = self.criterion(val_logits, val_labels)
        
        preds = val_logits.argmax(dim=1)
        accuracy = (preds == val_labels).float().mean().item()
        
        return loss.item(), accuracy
    
    @torch.no_grad()
    def evaluate(self, mask: Optional[torch.Tensor] = None) -> Dict[str, float]:
        """
        Evaluate model on test set or specified mask.
        
        Args:
            mask: Optional boolean mask for evaluation nodes.
                  If None, uses test_mask.
                  
        Returns:
            Dictionary with 'loss' and 'accuracy'
        """
        self.model.eval()
        
        if mask is None:
            mask = self.graph.test_mask
        
        logits = self.model(self.graph.node_features, self.graph.edge_index)
        
        eval_logits = logits[mask]
        eval_labels = self.graph.labels[mask]
        
        loss = self.criterion(eval_logits, eval_labels)
        
        preds = eval_logits.argmax(dim=1)
        accuracy = (preds == eval_labels).float().mean().item()
        
        return {
            'loss': loss.item(),
            'accuracy': accuracy
        }
    
    def _save_checkpoint(self, epoch: int, is_best: bool = False) -> None:
        """Save model checkpoint."""
        if not self.config.save_best:
            return
        
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'history': self.history,
        }
        
        if is_best:
            path = Path(self.config.checkpoint_dir) / "best_model.pt"
            torch.save(checkpoint, path)
            self._best_model_state = self.model.state_dict()
    
    def load_best_model(self) -> None:
        """Load the best model weights."""
        if self._best_model_state is not None:
            self.model.load_state_dict(self._best_model_state)
        else:
            path = Path(self.config.checkpoint_dir) / "best_model.pt"
            if path.exists():
                checkpoint = torch.load(path, map_location=self.device)
                self.model.load_state_dict(checkpoint['model_state_dict'])
    
    def train(self) -> TrainingHistory:
        """
        Execute full training loop.
        
        Returns:
            TrainingHistory with all metrics
        """
        start_time = time.time()
        
        if self.config.verbose:
            print(f"Training on {self.device}")
            print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
            print("-" * 60)
        
        for epoch in range(1, self.config.max_epochs + 1):
            # Training step
            train_loss, train_acc = self._train_epoch()
            
            # Validation step
            val_loss, val_acc = self._validate()
            
            # Update history
            is_best = self.history.update(
                epoch, train_loss, train_acc, val_loss, val_acc
            )
            
            # Save checkpoint if best
            if is_best:
                self._save_checkpoint(epoch, is_best=True)
            
            # Logging
            if self.config.verbose and epoch % self.config.log_interval == 0:
                elapsed = time.time() - start_time
                print(
                    f"Epoch {epoch:4d} | "
                    f"Train Loss: {train_loss:.4f} | "
                    f"Train Acc: {train_acc:.4f} | "
                    f"Val Loss: {val_loss:.4f} | "
                    f"Val Acc: {val_acc:.4f} | "
                    f"Time: {elapsed:.1f}s"
                )
            
            # Early stopping check
            if self.early_stopping.step(val_acc):
                if self.config.verbose:
                    print(f"\nEarly stopping at epoch {epoch}")
                    print(f"Best validation accuracy: {self.history.best_val_accuracy:.4f} "
                          f"(epoch {self.history.best_epoch})")
                break
        
        # Load best model for final evaluation
        self.load_best_model()
        
        total_time = time.time() - start_time
        if self.config.verbose:
            print("-" * 60)
            print(f"Training complete in {total_time:.2f}s")
        
        return self.history
    
    def get_predictions(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get predictions for all nodes.
        
        Returns:
            (predictions, probabilities) tensors
        """
        self.model.eval()
        with torch.no_grad():
            logits = self.model(self.graph.node_features, self.graph.edge_index)
            probs = torch.softmax(logits, dim=1)
            preds = logits.argmax(dim=1)
        
        return preds, probs


def train_multiple_runs(
    model_fn: Callable[[], nn.Module],
    graph_data: GraphData,
    config: TrainingConfig,
    num_runs: int = 10,
    seeds: Optional[List[int]] = None
) -> Dict[str, List[float]]:
    """
    Train model multiple times for statistical significance.
    
    Args:
        model_fn: Function that creates a fresh model instance
        graph_data: The graph dataset
        config: Training configuration
        num_runs: Number of training runs
        seeds: Random seeds for each run
        
    Returns:
        Dictionary with lists of metrics across runs
    """
    if seeds is None:
        seeds = list(range(num_runs))
    
    results = {
        'test_accuracies': [],
        'val_accuracies': [],
        'training_times': []
    }
    
    print(f"Running {num_runs} training runs...")
    
    for run, seed in enumerate(seeds):
        print(f"\n{'='*60}")
        print(f"Run {run + 1}/{num_runs} (seed={seed})")
        print('='*60)
        
        # Set seed
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
        
        # Create fresh model
        model = model_fn()
        
        # Train
        start = time.time()
        trainer = GATTrainer(model, graph_data, config)
        history = trainer.train()
        training_time = time.time() - start
        
        # Evaluate
        test_results = trainer.evaluate()
        
        results['test_accuracies'].append(test_results['accuracy'])
        results['val_accuracies'].append(history.best_val_accuracy)
        results['training_times'].append(training_time)
        
        print(f"Test Accuracy: {test_results['accuracy']:.4f}")
    
    # Compute statistics
    import numpy as np
    test_accs = np.array(results['test_accuracies'])
    
    print("\n" + "="*60)
    print("FINAL RESULTS")
    print("="*60)
    print(f"Test Accuracy: {test_accs.mean()*100:.1f}% ± {test_accs.std()*100:.1f}%")
    print(f"Best Run: {test_accs.max()*100:.1f}%")
    print(f"Worst Run: {test_accs.min()*100:.1f}%")
    
    return results


# =============================================================================
# TESTING
# =============================================================================

if __name__ == "__main__":
    print("Trainer module loaded successfully!")
    print("Use GATTrainer class to train models.")