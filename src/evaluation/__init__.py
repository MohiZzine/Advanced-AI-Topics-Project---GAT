# Location: src/evaluation/__init__.py
"""
Evaluation metrics and visualization utilities.
"""

from .metrics import (
    compute_accuracy,
    compute_classification_report,
    plot_training_curves,
    plot_confusion_matrix,
    plot_results_comparison,
    create_summary_table
)

__all__ = [
    'compute_accuracy',
    'compute_classification_report', 
    'plot_training_curves',
    'plot_confusion_matrix',
    'plot_results_comparison',
    'create_summary_table'
]