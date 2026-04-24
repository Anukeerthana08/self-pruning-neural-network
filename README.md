# Self-Pruning Neural Network — CIFAR-10

## What This Is
A neural network that learns to prune itself **during training** using learnable 
gate parameters. Each weight has a sigmoid gate that the optimizer gradually 
drives toward zero, effectively removing unnecessary connections on the fly.

## How It Works

### PrunableLinear Layer
Each weight has a matching `gate_score` parameter (same shape).
- Forward pass: `output = Linear(weight × sigmoid(gate_scores), x)`
- `sigmoid` keeps gates between 0 and 1
- Gates near 0 = weight is pruned (removed)
- Gates are `nn.Parameter` so gradients flow automatically

### Network Architecture
- Input: 3072 (flattened 32×32×3 CIFAR-10 image)
- Layer 1: PrunableLinear(3072→512) + BatchNorm + ReLU
- Layer 2: PrunableLinear(512→256) + BatchNorm + ReLU
- Layer 3: PrunableLinear(256→10) — output

### Loss Function
Total Loss = CrossEntropyLoss + λ × SparsityLoss

SparsityLoss = sum of all sigmoid(gate_scores) across all layers (L1 norm of gates)

## Why L1 Encourages Sparsity
The L1 penalty has a constant gradient regardless of magnitude — it keeps 
pushing gate values toward zero even when they are already small. Unlike L2, 
whose gradient shrinks near zero and rarely reaches exactly 0, L1 drives gates 
to the hard floor. Combined with sigmoid bounding gates at 0, this actively 
prunes weak weights during training.

## Results

| Lambda | Test Accuracy (%) | Sparsity Level (%) |
|--------|------------------|-------------------|
| 0.0001 | 56.83 | 77.21 |
| 0.001  | 56.86 | 99.47 |
| 0.01   | 55.56 | 99.99 |

**Key observation:** Higher λ pushes more gates to zero (more pruning) with 
only a small accuracy drop. λ=0.001 gives the best trade-off — nearly 99.5% 
of weights pruned while maintaining ~56.9% accuracy on CIFAR-10.

## Gate Distribution
See `gate_distribution.png` — higher λ shows a larger spike near 0 
(pruned weights) with fewer active gates surviving.

## How to Run
1. Clone this repo
2. Create virtual environment: `python3 -m venv venv && source venv/bin/activate`
3. Install dependencies: `pip install torch torchvision matplotlib numpy`
4. Run: `python3 solution.py`
5. Results print automatically, plot saved as `gate_distribution.png`

## Design Decisions
- `gate_scores` initialized to 3.0 so sigmoid(3)=0.95 — gates start open
- Single Adam optimizer lr=0.001 for stable training
- BatchNorm added for training stability
- Threshold of 0.05 used for sparsity measurement
- 10 epochs balances training time vs convergence

## What I Would Add With More Time
- Convolutional layers for better CIFAR-10 accuracy
- Structured pruning (remove entire neurons not just weights)
- Fine-tuning phase after pruning to recover accuracy
- More lambda values to find optimal trade-off point
- Comparison against standard post-training pruning baseline