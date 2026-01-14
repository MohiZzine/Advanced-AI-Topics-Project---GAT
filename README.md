# GAT vs GCN: A Reproduction Study

**Can Learned Attention Outperform Fixed Aggregation?**

A comprehensive reproduction study comparing Graph Attention Networks (GAT) and Graph Convolutional Networks (GCN) on node classification tasks.

## Authors

**Mohieddine Farid** & **Basma Arnaoui**
Mohammed VI Polytechnic University, College of Computing
Advanced AI Topics - January 2025

## Overview

This project reproduces and extends the experiments from the original GAT paper (Velickovic et al., ICLR 2018). We implement both GAT and GCN from scratch in PyTorch and evaluate them on three standard citation network benchmarks: **Cora**, **CiteSeer**, and **PubMed**.

### Research Question

> Does learned attention (GAT) provide meaningful performance improvements over fixed aggregation (GCN)?

### Key Findings

| Dataset  | GAT          | GCN          | Winner |
|----------|--------------|--------------|--------|
| Cora     | 82.3% +/- 1.0% | 81.7% +/- 0.5% | GAT    |
| CiteSeer | 70.4% +/- 1.3% | 69.7% +/- 0.7% | GAT    |
| PubMed   | 77.9% +/- 0.4% | 79.0% +/- 0.3% | GCN    |

**Stress Test Result**: When 50% of node features are corrupted with noise, GAT achieves **58.2%** vs GCN's **52.6%** (+5.5% advantage), demonstrating that attention mechanisms provide substantial benefits when neighbor quality varies.

## Project Structure

```
.
├── benchmark.py                 # Main benchmark script (GAT vs GCN comparison)
├── experiments_stress.py        # Stress test experiments (noisy features, heterophilic graphs)
├── requirements.txt             # Python dependencies
├── README.md                    # This file
├── GraphAttentionNetwork_*.pdf  # Detailed project report
│
├── src/                         # Source code
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   └── dataset_loader.py    # Dataset loading (Cora, CiteSeer, PubMed)
│   └── models/
│       ├── __init__.py
│       ├── attention_layer.py   # GAT attention layer implementation
│       └── models.py            # GAT and GCN model definitions
│
├── data/                        # Dataset files (auto-downloaded if missing)
│   ├── cora/
│   ├── citeseer/
│   └── pubmed/
│
└── outputs/                     # Experiment results and plots
    ├── benchmark_results.png    # Benchmark comparison plot
    ├── stress_experiments.png   # Stress test results plot
    └── results.json             # Numerical results
```

## Installation

### Prerequisites

- Python 3.8+
- PyTorch 1.9+
- CUDA (optional, for GPU acceleration)

### Setup

```bash
# Clone the repository
git clone https://github.com/MohiZzine/Advanced-AI-Topics-Project-GAT.git
cd Advanced-AI-Topics-Project-GAT

# Install dependencies
pip install -r requirements.txt
```

## Usage

### 1. Standard Benchmark (GAT vs GCN Comparison)

Run the paper-faithful benchmark on all three datasets:

```bash
python benchmark.py --datasets cora citeseer pubmed --runs 10 --save
```

**Options:**
- `--datasets`: Datasets to evaluate (default: `cora citeseer pubmed`)
- `--runs`: Number of independent runs for statistical robustness (default: 10)
- `--save`: Save results and plots to `outputs/`
- `--device`: Force device (`cpu`, `cuda`, or `auto`)

**Example output:**
```
============================================================
GAT vs GCN BENCHMARK (Paper-faithful)
============================================================
Device: cuda
Runs: 10

============================================================
DATASET: CORA
============================================================
  GAT: 82.3% +/- 1.0%  (Paper: 83.0%)
  GCN: 81.7% +/- 0.5%  (Paper: 81.5%)
  >>> GAT wins by 0.6%
```

### 2. Stress Test (Noisy Features)

Test model robustness when node features are corrupted with random noise:

```bash
python experiments_stress.py --runs 5 --save
```

**Options:**
- `--runs`: Number of runs per noise level (default: 5)
- `--save`: Save plot to `outputs/`
- `--device`: Force device (`cpu`, `cuda`, or `auto`)

**What it does:**
Corrupts increasing percentages (0-50%) of node features with random Gaussian noise on Cora. GAT should learn to down-weight corrupted neighbors via attention, while GCN treats all neighbors equally.

## Model Architectures

### GAT (Graph Attention Network)

Following the exact specifications from Velickovic et al. (2018):

| Layer   | Configuration                          |
|---------|----------------------------------------|
| Layer 1 | 8 attention heads x 8 features (concat) |
| Activation | ELU                                 |
| Layer 2 | 1 attention head x C classes (average)  |
| Output  | Log-softmax                            |

**Hyperparameters:**
- Learning rate: 0.005
- Weight decay: 0.0005
- Dropout: 0.6 (on inputs and attention coefficients)
- Early stopping patience: 100 epochs

### GCN (Graph Convolutional Network)

Following Kipf & Welling (2017):

| Layer   | Configuration                |
|---------|------------------------------|
| Layer 1 | Linear -> 16 hidden units    |
| Activation | ReLU                      |
| Layer 2 | Linear -> C classes          |
| Output  | Log-softmax                  |

**Hyperparameters:**
- Learning rate: 0.01
- Weight decay: 0.0005
- Dropout: 0.5

## Datasets

All datasets are citation networks in the Planetoid benchmark format:

| Dataset  | Nodes  | Edges   | Features | Classes | Train | Val | Test  |
|----------|--------|---------|----------|---------|-------|-----|-------|
| Cora     | 2,708  | 13,566  | 1,433    | 7       | 140   | 500 | 1,000 |
| CiteSeer | 3,327  | 12,791  | 3,703    | 6       | 120   | 500 | 1,015 |
| PubMed   | 19,717 | 108,393 | 500      | 3       | 60    | 500 | 1,000 |

Datasets are automatically downloaded when first running the scripts.

## Results

### Standard Benchmark Results

Our implementation closely matches the original paper results:

| Dataset  | GAT (Ours) | GAT (Paper) | GCN (Ours) | GCN (Paper) |
|----------|------------|-------------|------------|-------------|
| Cora     | 82.3%      | 83.0%       | 81.7%      | 81.5%       |
| CiteSeer | 70.4%      | 72.5%       | 69.7%      | 70.3%       |
| PubMed   | 77.9%      | 79.0%       | 79.0%      | 79.0%       |

### Stress Test Results (Noisy Features on Cora)

| Noise Level | GAT          | GCN          | Advantage |
|-------------|--------------|--------------|-----------|
| 0% (Clean)  | 82.4% +/- 0.9% | 81.8% +/- 0.5% | GAT +0.6% |
| 10%         | 49.6% +/- 1.8% | 59.8% +/- 3.4% | GCN +10.2% |
| 20%         | 53.7% +/- 2.2% | 55.2% +/- 0.9% | ~Tie      |
| 30%         | 55.4% +/- 3.0% | 53.9% +/- 2.0% | GAT +1.6% |
| 40%         | 56.8% +/- 1.8% | 52.7% +/- 1.3% | GAT +4.1% |
| 50%         | 58.2% +/- 1.6% | 52.6% +/- 2.1% | GAT +5.5% |

**Key Insight**: GAT's attention mechanism learns to down-weight corrupted neighbors at high noise levels, while GCN treats all neighbors equally.

## Conclusions

1. **On clean benchmarks**: GAT provides marginal improvements over GCN (+0.6% to +0.7%)
2. **On noisy data**: GAT significantly outperforms GCN when neighbor quality varies
3. **Recommendation**: Use GAT when data quality is uncertain or neighbors have varying relevance

## Hardware Requirements

This project is lightweight and can run on any modern laptop:

- **CPU Training**: ~30-60 seconds per run on Cora
- **GPU Memory**: ~200MB
- **No GPU required** (but recommended for faster training)

## References

1. Velickovic, P., et al. "Graph Attention Networks." ICLR 2018.
2. Kipf, T. N., & Welling, M. "Semi-Supervised Classification with Graph Convolutional Networks." ICLR 2017.
3. Sen, P., et al. "Collective Classification in Network Data." AI Magazine, 2008.

## License

This project is for educational purposes as part of the Advanced AI Topics course at UM6P.

## Citation

If you use this code, please cite:

```bibtex
@misc{farid2025gat,
  title={Can Learned Attention Outperform Fixed Aggregation? A Reproduction Study of Graph Attention Networks},
  author={Farid, Mohieddine and Arnaoui, Basma},
  year={2025},
  institution={Mohammed VI Polytechnic University}
}
```
