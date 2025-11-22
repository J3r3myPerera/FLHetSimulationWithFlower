# Federated Learning with Flower - Data Heterogeneity Simulation

A comprehensive federated learning implementation using the Flower framework and PyTorch. This project demonstrates federated learning with **realistic data heterogeneity** across clients, simulating real-world scenarios where data is non-IID (non-Independent and Identically Distributed).

## 📚 Documentation

- **🚀 [QUICKSTART.md](QUICKSTART.md)** - Get started in 1 minute
- **📖 [HETEROGENEITY_GUIDE.md](HETEROGENEITY_GUIDE.md)** - Deep dive into data heterogeneity
- **💡 [examples.sh](examples.sh)** - Example commands for common scenarios

## Overview

This implementation includes:
- **Server**: Coordinates the federated learning process
- **Clients**: Train a CNN model on heterogeneous local data partitions
- **Model**: Simple CNN for MNIST digit classification
- **Strategy**: FedAvg (Federated Averaging)
- **Data Heterogeneity**: Multiple strategies to simulate non-IID data distributions
- **Visualization**: Tools to analyze and visualize data distribution across clients

## Requirements

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Project Structure

```
.
├── server.py                  # Flower server implementation
├── client.py                  # Flower client implementation
├── model.py                   # Neural network model and training/testing functions
├── data_utils.py              # Data partitioning utilities for heterogeneity
├── run_experiment.py          # Automated experiment runner
├── visualize_data.py          # Standalone data distribution visualizer
├── examples.sh                # Example commands for different scenarios
├── requirements.txt           # Python dependencies
├── README.md                  # This file (comprehensive documentation)
├── QUICKSTART.md              # Quick start guide
└── HETEROGENEITY_GUIDE.md     # Deep dive into heterogeneity concepts
```

## Data Heterogeneity Types

This implementation supports multiple types of data heterogeneity to simulate realistic federated learning scenarios:

### 1. **Dirichlet Distribution (Recommended)** 🎯
- Uses Dirichlet distribution to create label imbalance
- Controlled by `alpha` parameter:
  - `alpha < 0.1`: Highly heterogeneous (each client has very different class distributions)
  - `alpha = 0.5`: Moderate heterogeneity (realistic scenario)
  - `alpha > 1.0`: Closer to IID
- Most commonly used in federated learning research

### 2. **Pathological Non-IID**
- Each client receives data from only a limited number of classes
- Controlled by `classes_per_client` parameter
- Example: Client 0 only has digits 0-1, Client 1 only has digits 2-3, etc.
- Simulates extreme specialization scenarios

### 3. **Quantity Skew**
- Each client receives different amounts of data
- Some clients have much more data than others
- Simulates scenarios with varying data availability

### 4. **IID (Baseline)**
- Independent and Identically Distributed
- Each client receives a random balanced subset
- Used as baseline for comparison

## Usage

### Option 0: Visualize Data Distribution First (Optional) 👁️

Before running experiments, you can visualize how data will be distributed:

```bash
# Visualize Dirichlet distribution
python visualize_data.py --num-clients 3 --heterogeneity dirichlet --alpha 0.5

# Visualize pathological split
python visualize_data.py --num-clients 5 --heterogeneity pathological --classes-per-client 2

# Compare different alpha values
python visualize_data.py --num-clients 3 --heterogeneity dirichlet --alpha 0.1
python visualize_data.py --num-clients 3 --heterogeneity dirichlet --alpha 1.0
```

This generates visualizations without running the actual federated learning, useful for understanding data distribution before training.

### Option 1: Automated Experiment Runner (Recommended) 🚀

The easiest way to run experiments with different heterogeneity settings:

```bash
# Run with Dirichlet heterogeneity (moderate)
python run_experiment.py --num-clients 3 --num-rounds 5 --heterogeneity dirichlet --alpha 0.5 --visualize

# Run with high heterogeneity
python run_experiment.py --num-clients 3 --heterogeneity dirichlet --alpha 0.1 --visualize

# Run with pathological split (2 classes per client)
python run_experiment.py --num-clients 5 --heterogeneity pathological --classes-per-client 2 --visualize

# Run with IID data (baseline)
python run_experiment.py --num-clients 3 --heterogeneity iid --visualize
```

**Experiment Runner Options:**
- `--num-clients`: Number of clients (default: 3)
- `--num-rounds`: Number of federated rounds (default: 5)
- `--heterogeneity`: Type of heterogeneity (dirichlet/pathological/quantity/iid)
- `--alpha`: Dirichlet alpha parameter (default: 0.5)
- `--classes-per-client`: Classes per client for pathological split (default: 2)
- `--local-epochs`: Local training epochs (default: 1)
- `--visualize`: Generate visualization of data distribution

### Option 2: Manual Setup (Advanced)

#### 1. Start the Server

In one terminal:

```bash
python server.py --num-rounds 5 --min-clients 3 --local-epochs 1
```

#### 2. Start Clients with Heterogeneous Data

In separate terminals, start clients with heterogeneity configuration:

**Terminal 2 - Client 0:**
```bash
python client.py --partition-id 0 --num-partitions 3 --heterogeneity dirichlet --alpha 0.5 --visualize
```

**Terminal 3 - Client 1:**
```bash
python client.py --partition-id 1 --num-partitions 3 --heterogeneity dirichlet --alpha 0.5
```

**Terminal 4 - Client 2:**
```bash
python client.py --partition-id 2 --num-partitions 3 --heterogeneity dirichlet --alpha 0.5
```

**Client Options:**
- `--partition-id`: Client ID (0-indexed)
- `--num-partitions`: Total number of clients
- `--heterogeneity`: Type of heterogeneity (dirichlet/pathological/quantity/iid)
- `--alpha`: Dirichlet concentration parameter (lower = more heterogeneous)
- `--classes-per-client`: Number of classes for pathological split
- `--visualize`: Show data distribution (only client 0 generates plot)
- `--server-address`: Server address (default: 127.0.0.1:8080)

## How It Works

1. **Heterogeneous Data Partitioning**: 
   - MNIST dataset is split among clients with controlled heterogeneity
   - Different strategies create different types of non-IID distributions
   - Each client receives data with varying class distributions
   
2. **Federated Training**: 
   - Server initializes the global model
   - Clients receive model parameters
   - Each client trains on its heterogeneous local data
   - Clients send updates back to server
   - Server aggregates updates using FedAvg (weighted by dataset size)
   - Process repeats for specified rounds
   
3. **Evaluation & Analysis**: 
   - After each round, global model is evaluated on all clients
   - Data distribution can be visualized to understand heterogeneity
   - Training progress shows how model handles non-IID data

## Model Architecture

The project uses a simple CNN with:
- 2 convolutional layers (32 and 64 filters)
- 2 dropout layers for regularization
- 2 fully connected layers
- Output: 10 classes (digits 0-9)

## Expected Output

### Data Distribution Analysis

When using `--visualize`, you'll see:

```
==============================================================
DATA HETEROGENEITY ANALYSIS
==============================================================

Client 0:
  Total samples: 18234
  Classes present: 10/10
  Dominant class: 3 (24.5%)
  Class distribution: [1456, 2134, 876, 4467, 1234, ...]

Client 1:
  Total samples: 21456
  Classes present: 8/10
  Dominant class: 7 (31.2%)
  Class distribution: [3456, 234, 0, 1876, 2345, ...]
...
==============================================================
```

Plus visualization plots showing:
- Stacked bar chart of class distribution per client
- Heatmap showing which classes each client has

### Server Output

```
[SERVER] Starting Flower server...
[SERVER] FL starting
[SERVER] Round 1: strategy sampled 3 clients
[SERVER] Round 1: accuracy aggregated: 0.8234
[SERVER] Round 2: strategy sampled 3 clients
[SERVER] Round 2: accuracy aggregated: 0.8756
...
[SERVER] FL finished in XX.X seconds
```

### Client Output

```
Client 0 Configuration:
  Heterogeneity type: dirichlet
  Alpha parameter: 0.5
  Training samples: 18234
  Test samples: 10000

Epoch 1: train loss 0.234, accuracy 0.912
Epoch 2: train loss 0.156, accuracy 0.945
...
```

## Experimental Scenarios

### Scenario 1: Impact of Heterogeneity Level
Compare different alpha values with Dirichlet distribution:

```bash
# High heterogeneity (very different client data)
python run_experiment.py --alpha 0.1 --visualize

# Moderate heterogeneity (realistic scenario)
python run_experiment.py --alpha 0.5 --visualize

# Low heterogeneity (closer to IID)
python run_experiment.py --alpha 1.0 --visualize

# IID baseline
python run_experiment.py --heterogeneity iid --visualize
```

### Scenario 2: Extreme Specialization
Test with pathological splits:

```bash
# Each client has only 2 classes
python run_experiment.py --heterogeneity pathological --classes-per-client 2 --num-clients 5

# Each client has only 1 class (extreme)
python run_experiment.py --heterogeneity pathological --classes-per-client 1 --num-clients 10
```

### Scenario 3: Varying Number of Clients

```bash
# Few clients with more data each
python run_experiment.py --num-clients 2 --alpha 0.3

# Many clients with less data each
python run_experiment.py --num-clients 10 --alpha 0.3
```

## Customization

You can customize the implementation by:
- **Adding new models**: Modify `model.py` for different architectures
- **Different datasets**: Adapt `data_utils.py` for CIFAR-10, Fashion-MNIST, etc.
- **Custom heterogeneity**: Add new partitioning strategies in `data_utils.py`
- **Advanced aggregation**: Implement custom strategies in `server.py`
- **More metrics**: Add evaluation metrics in `model.py`
- **Personalization**: Implement client-specific model adaptations

## Understanding Heterogeneity Impact

Data heterogeneity in federated learning affects:
- **Convergence speed**: More heterogeneous data typically slows convergence
- **Final accuracy**: Extreme heterogeneity can reduce global model accuracy
- **Client fairness**: Some clients may benefit more than others
- **Communication efficiency**: More rounds may be needed

This implementation helps you:
1. Visualize and understand data heterogeneity
2. Compare different heterogeneity scenarios
3. Test robustness of federated algorithms
4. Research heterogeneity-aware strategies

## Notes

- First run downloads MNIST dataset (~50MB)
- Training uses CPU by default; CUDA is used if available
- Data partitioning uses fixed random seed (42) for reproducibility
- Visualization saved as PNG in project directory
- All clients must use the same heterogeneity configuration

## Research Context

This implementation is based on common practices in federated learning research:

- **Dirichlet Distribution**: Widely used in papers like "Federated Learning with Non-IID Data" (Yurochkin et al., 2019)
- **Pathological Splits**: Introduced in "Communication-Efficient Learning of Deep Networks from Decentralized Data" (McMahan et al., 2017)
- **FedAvg Strategy**: The foundational federated averaging algorithm

## Resources

- [Flower Documentation](https://flower.dev/docs/)
- [Flower Examples](https://github.com/adap/flower/tree/main/examples)
- [Federated Learning Paper](https://arxiv.org/abs/1602.05629)
- [Non-IID Data in FL](https://arxiv.org/abs/1806.00582)
- [Measuring Non-IIDness](https://arxiv.org/abs/2102.02079)

## Troubleshooting

**Issue**: Clients can't connect to server
- Solution: Ensure server is running first and check firewall settings

**Issue**: Out of memory errors
- Solution: Reduce batch size in `model.py` or use smaller model

**Issue**: Visualization not showing
- Solution: Install matplotlib with `pip install matplotlib`, ensure display available

**Issue**: Very slow training
- Solution: Reduce `--local-epochs`, use GPU if available, or reduce number of clients

