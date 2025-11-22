# Quick Start Guide - Federated Learning with Data Heterogeneity

## Installation

```bash
pip install -r requirements.txt
```

## 1-Minute Quick Start

Run a complete federated learning experiment with heterogeneous data:

```bash
python run_experiment.py --num-clients 3 --visualize
```

This will:
- Start a server and 3 clients automatically
- Use Dirichlet distribution (alpha=0.5) for data heterogeneity
- Run 5 federated learning rounds
- Generate a visualization of data distribution

## Understanding the Output

### Data Distribution Visualization

You'll see two plots:
1. **Stacked Bar Chart**: Shows how many samples of each class each client has
2. **Heatmap**: Shows the distribution pattern (darker = more samples)

### Console Output

```
==============================================================
DATA HETEROGENEITY ANALYSIS
==============================================================

Client 0:
  Total samples: 18234
  Classes present: 10/10
  Dominant class: 3 (24.5%)
  Class distribution: [1456, 2134, 876, 4467, ...]
```

This tells you:
- How many samples each client has
- Which classes are present
- The dominant class and its percentage
- Exact distribution across all 10 digit classes

### Training Progress

```
[SERVER] Round 1: accuracy aggregated: 0.8234
[SERVER] Round 2: accuracy aggregated: 0.8756
```

Watch how accuracy improves across rounds despite heterogeneous data!

## Common Use Cases

### 1. Compare Heterogeneity Levels

```bash
# Highly heterogeneous (challenging)
python run_experiment.py --alpha 0.1 --visualize

# Moderately heterogeneous (realistic)
python run_experiment.py --alpha 0.5 --visualize

# Nearly IID (easier)
python run_experiment.py --alpha 1.0 --visualize
```

### 2. Extreme Specialization

Each client only has 2 classes:

```bash
python run_experiment.py --heterogeneity pathological --classes-per-client 2 --num-clients 5 --visualize
```

### 3. Baseline Comparison

Run with IID data to see the difference:

```bash
python run_experiment.py --heterogeneity iid --visualize
```

### 4. Just Visualize (No Training)

See data distribution without running FL:

```bash
python visualize_data.py --num-clients 3 --heterogeneity dirichlet --alpha 0.3
```

## Key Parameters

| Parameter | Description | Default | Typical Range |
|-----------|-------------|---------|---------------|
| `--num-clients` | Number of participating clients | 3 | 2-10 |
| `--num-rounds` | Federated learning rounds | 5 | 3-20 |
| `--alpha` | Dirichlet concentration (lower = more heterogeneous) | 0.5 | 0.1-1.0 |
| `--heterogeneity` | Type of data split | dirichlet | dirichlet, pathological, quantity, iid |
| `--local-epochs` | Training epochs per round | 1 | 1-5 |

## Manual Mode (Advanced)

### Terminal 1 - Start Server
```bash
python server.py --num-rounds 5 --min-clients 3
```

### Terminal 2, 3, 4 - Start Clients
```bash
python client.py --partition-id 0 --num-partitions 3 --heterogeneity dirichlet --alpha 0.5 --visualize
python client.py --partition-id 1 --num-partitions 3 --heterogeneity dirichlet --alpha 0.5
python client.py --partition-id 2 --num-partitions 3 --heterogeneity dirichlet --alpha 0.5
```

**Important**: All clients must use the same heterogeneity configuration!

## Troubleshooting

**Can't see visualization?**
```bash
pip install matplotlib
```

**Clients won't connect?**
- Make sure server starts first (wait 3 seconds)
- Check that all use same server address

**Out of memory?**
- Reduce `--num-clients`
- Lower batch size in `model.py`

**Want to stop experiment?**
- Press `Ctrl+C` (automatic cleanup in run_experiment.py)

## What's Happening Under the Hood?

1. **Data Split**: MNIST is divided among clients with controlled heterogeneity
2. **Local Training**: Each client trains on its unique data distribution
3. **Model Aggregation**: Server combines models using weighted averaging (FedAvg)
4. **Global Evaluation**: Combined model tested on all clients' test data
5. **Iteration**: Process repeats for specified rounds

## Next Steps

- Modify `model.py` to use different neural networks
- Adjust learning rate and batch size
- Try different datasets (CIFAR-10, Fashion-MNIST)
- Implement custom aggregation strategies
- Add personalization techniques

## Example Workflow

```bash
# 1. First, visualize the data distribution
python visualize_data.py --num-clients 3 --alpha 0.3

# 2. Run experiment with same settings
python run_experiment.py --num-clients 3 --alpha 0.3

# 3. Compare with IID baseline
python run_experiment.py --num-clients 3 --heterogeneity iid

# 4. Try more extreme heterogeneity
python run_experiment.py --num-clients 3 --alpha 0.1
```

## Performance Expectations

With default settings on CPU:
- Setup: ~10 seconds (download MNIST first time)
- Per round: ~30-60 seconds with 3 clients
- Total experiment: ~3-5 minutes

With GPU:
- Per round: ~10-15 seconds
- Total experiment: ~1-2 minutes

## Key Takeaways

✅ **Lower alpha = More heterogeneity = Harder learning**
✅ **Visualization helps understand why convergence may be slow**
✅ **Federated learning works even with very different client data**
✅ **More rounds typically needed with heterogeneous data**

Happy experimenting! 🚀

