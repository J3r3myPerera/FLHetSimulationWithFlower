#!/bin/bash
# Examples of running federated learning with different data heterogeneity settings

echo "=============================================="
echo "Federated Learning Heterogeneity Examples"
echo "=============================================="
echo ""

# Example 1: Dirichlet with moderate heterogeneity (most common)
echo "Example 1: Dirichlet Distribution (alpha=0.5) - Moderate Heterogeneity"
echo "This is the most commonly used setting in FL research"
echo "Command: python run_experiment.py --num-clients 3 --num-rounds 5 --heterogeneity dirichlet --alpha 0.5 --visualize"
echo ""

# Example 2: Highly heterogeneous
echo "Example 2: Dirichlet Distribution (alpha=0.1) - High Heterogeneity"
echo "Each client has very different class distributions"
echo "Command: python run_experiment.py --num-clients 3 --num-rounds 5 --heterogeneity dirichlet --alpha 0.1 --visualize"
echo ""

# Example 3: Pathological split
echo "Example 3: Pathological Non-IID (2 classes per client)"
echo "Each client only has samples from 2 digit classes"
echo "Command: python run_experiment.py --num-clients 5 --num-rounds 5 --heterogeneity pathological --classes-per-client 2 --visualize"
echo ""

# Example 4: IID baseline
echo "Example 4: IID Distribution - Baseline"
echo "Traditional random split for comparison"
echo "Command: python run_experiment.py --num-clients 3 --num-rounds 5 --heterogeneity iid --visualize"
echo ""

# Example 5: Quantity skew
echo "Example 5: Quantity Skew"
echo "Clients have different amounts of data"
echo "Command: python run_experiment.py --num-clients 3 --num-rounds 5 --heterogeneity quantity --visualize"
echo ""

echo "=============================================="
echo "To run any example, copy and paste the command"
echo "=============================================="

