# GAT Reproduction: Node Classification on Cora

## 🎯 Project Goal

Reproduce the Graph Attention Network (GAT) experiment from **Veličković et al., ICLR 2018** on the Cora citation network dataset. This implementation validates whether **learned attention** can outperform **fixed aggregation** (like GCN).

**Research Question:** Can learned attention outperform fixed aggregation?

## 📁 Project Structure

```
gat_cora_reproduction/
├── src/
│   ├── models/
│   │   ├── __init__.py
│   │   ├── attention_layer.py    # Single GAT attention layer
│   │   └── graph_attention_net.py # Full GAT model
│   ├── data/
│   │   ├── __init__.py
│   │   └── cora_loader.py        # Cora dataset loading utilities
│   ├── training/
│   │   ├── __init__.py
│   │   └── trainer.py            # Training loop and utilities
│   └── evaluation/
│       ├── __init__.py
│       └── metrics.py            # Evaluation metrics
├── configs/
│   └── cora_config.yaml          # Hyperparameters configuration
├── notebooks/
│   └── experiment_analysis.ipynb # Results visualization
├── outputs/                      # Training logs and plots
├── checkpoints/                  # Saved model weights
├── train.py                      # Main training script
├── evaluate.py                   # Evaluation script
├── requirements.txt              # Dependencies
└── README.md
```

## 🔬 Technical Details

### GAT Architecture (as per paper)

**For Cora (Transductive Setting):**
- **Layer 1:** 8 attention heads, each producing 8 features → concatenated to 64 features
- **Layer 2:** 1 attention head producing 7 features (number of classes) → averaged
- **Activation:** ELU (between layers)
- **Dropout:** 0.6 (on inputs and attention coefficients)
- **L2 Regularization:** 5e-4 on first layer weights

### Attention Mechanism

For each edge (i,j), compute attention coefficient:

```
e_ij = LeakyReLU(a^T · [W·h_i || W·h_j])
α_ij = softmax_j(e_ij)
```

Where:
- `W` is a learnable weight matrix
- `a` is a learnable attention vector
- `||` denotes concatenation

### Dataset: Cora Citation Network

- **Nodes:** 2,708 scientific publications
- **Edges:** 5,429 citation links
- **Features:** 1,433 (bag-of-words)
- **Classes:** 7 (research topics)
- **Split:** 140 train / 500 val / 1000 test (standard Planetoid split)

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install torch numpy scipy pyyaml matplotlib scikit-learn tqdm
```

### 2. Run Training

```bash
python train.py
```

### 3. Run Evaluation

```bash
python evaluate.py --checkpoint checkpoints/best_model.pt
```

### 4. Expected Results

| Metric | Expected | Our Result |
|--------|----------|------------|
| Test Accuracy | 83.0% ± 0.7% | TBD |

## 💻 Hardware Requirements

**Cora is lightweight!**
- CPU training: ~30-60 seconds
- GPU memory: ~200MB
- Model size: ~365KB

You can run this on any modern laptop - no GPU required.

## 📚 References

1. Veličković, P., et al. "Graph Attention Networks." ICLR 2018.
2. Kipf, T. N., & Welling, M. "Semi-Supervised Classification with Graph Convolutional Networks." ICLR 2017.
3. Sen, P., et al. "Collective Classification in Network Data." AI Magazine, 2008.

## 📝 Authors

Mohieddine Farid & Basma Arnaoui  
Advanced AI Topics — December 2024# Advanced-AI-Topics-Project---GAT
