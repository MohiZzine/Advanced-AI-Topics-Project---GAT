All Commands and What They Do

1. Quick Start (Recommended First Run)
bashpython quick_start.py
What it does:

Loads Cora dataset (downloads automatically if not present)
Creates GAT model with standard architecture
Trains for 200 epochs (quick test)
Evaluates on test set
Prints accuracy comparison with the paper


2. Full Training (Single Run)
bashpython train.py
What it does:

Trains GAT for 1000 epochs (with early stopping)
Uses default hyperparameters from the paper
Saves best model to checkpoints/best_model.pt
Prints detailed per-class performance


3. Multiple Runs (For Statistical Significance)
bashpython train.py --runs 10
What it does:

Trains GAT 10 times with different random seeds
Reports mean ± std accuracy (like the paper does)
Saves summary to outputs/results_summary.txt


4. Multiple Runs + Save Plots
bashpython train.py --runs 10 --save-plots
What it does:

Same as above, plus:
Saves training curves to outputs/training_curves.png
Saves results histogram to outputs/results_comparison.png


5. Custom Hyperparameters
bashpython train.py --lr 0.01 --dropout 0.5 --epochs 500 --patience 50
What it does:

Learning rate: 0.01 (default: 0.005)
Dropout: 0.5 (default: 0.6)
Max epochs: 500 (default: 1000)
Early stopping patience: 50 (default: 100)


6. Custom Architecture
bashpython train.py --hidden-dim 16 --num-heads 4
What it does:

Hidden dimension per head: 16 (default: 8)
Number of attention heads: 4 (default: 8)
First layer output: 16 × 4 = 64 features


7. Force CPU Training
bashpython train.py --device cpu
What it does:

Forces training on CPU even if GPU is available
Useful for debugging or comparison


8. Force GPU Training
bashpython train.py --device cuda
What it does:

Forces training on GPU
Will error if no GPU available


9. Quiet Mode (Minimal Output)
bashpython train.py --quiet
What it does:

Suppresses epoch-by-epoch logging
Only prints final results


10. Custom Seed (Reproducibility)
bashpython train.py --seed 123
What it does:

Sets random seed to 123 (default: 42)
Ensures reproducible results


11. Custom Output Directory
bashpython train.py --output-dir my_experiments
What it does:

Saves all outputs to my_experiments/ folder
Default is outputs/


12. Evaluate Saved Model
bashpython evaluate.py --checkpoint checkpoints/best_model.pt
What it does:

Loads trained model from checkpoint
Evaluates on test set
Prints per-class precision, recall, F1


13. Evaluate + Save Confusion Matrix
bashpython evaluate.py --checkpoint checkpoints/best_model.pt --save-confusion
What it does:

Same as above, plus:
Saves confusion matrix plot to outputs/confusion_matrix.png


14. Full Example (Paper Reproduction)
bashpython train.py --runs 10 --epochs 1000 --save-plots
What it does:

Runs the full experiment as described in the paper
10 runs, 1000 epochs each, early stopping
Reports: Expected ~83.0% ± 0.7% test accuracy

