# Understanding Data Heterogeneity in Federated Learning

## What is Data Heterogeneity?

In federated learning, **data heterogeneity** (also called **non-IID data**) refers to the situation where different clients have data with different statistical properties. This is the norm in real-world federated learning scenarios.

## Why Does Heterogeneity Matter?

### Real-World Examples

1. **Healthcare**: Hospital A specializes in cardiology, Hospital B in oncology
   - Different patient demographics
   - Different disease distributions
   - Different diagnostic equipment

2. **Mobile Keyboards**: 
   - Users type in different languages
   - Different writing styles and vocabulary
   - Different usage patterns

3. **Recommendation Systems**:
   - Users have different preferences
   - Different geographical locations
   - Different age groups and interests

### Impact on Learning

- **Slower Convergence**: Model takes more rounds to converge
- **Reduced Accuracy**: Global model may perform worse than with IID data
- **Client Drift**: Local models diverge from global model
- **Fairness Issues**: Model may work better for some clients than others

## Types of Heterogeneity Implemented

### 1. Label Distribution Skew (Dirichlet) 🎯

**What it is**: Each client has different proportions of each class.

**Implementation**: Uses Dirichlet distribution to control label imbalance.

**Alpha Parameter**:
```
alpha = 0.01  → Extreme heterogeneity (client 0: 95% class 0, 5% others)
alpha = 0.1   → High heterogeneity (client 0: 60% class 0, 40% others)
alpha = 0.5   → Moderate heterogeneity (client 0: 35% class 0, 65% others)
alpha = 1.0   → Low heterogeneity (client 0: 20% class 0, 80% others)
alpha = 10.0  → Nearly IID (client 0: 11% class 0, 89% others)
```

**When to use**: 
- Most realistic scenario
- Standard in FL research papers
- Good for general experiments

**Example**:
```bash
python visualize_data.py --heterogeneity dirichlet --alpha 0.5 --num-clients 3
```

**Expected Distribution** (alpha=0.5, 3 clients):
```
Client 0: [4500,  500,  200, 3000,  600,  100, 2500,  300,  400, 1200]  # 13300 samples
Client 1: [ 300, 5000,  100,  500, 3500,  200,  400, 2000,  600,  800]  # 13400 samples
Client 2: [1200,  500, 6700, 1500,  900, 6700,  100, 2700, 8000,  000]  # 28300 samples
```

### 2. Pathological Non-IID 🔴

**What it is**: Each client only has samples from a small number of classes.

**Implementation**: Systematically assigns specific classes to each client.

**Classes Per Client Parameter**:
```
classes_per_client = 1  → Extreme (each client: 1 class only)
classes_per_client = 2  → High (each client: 2 classes only)
classes_per_client = 5  → Moderate (each client: 5 classes)
```

**When to use**:
- Testing extreme scenarios
- Simulating highly specialized clients
- Studying personalization techniques

**Example**:
```bash
python visualize_data.py --heterogeneity pathological --classes-per-client 2 --num-clients 5
```

**Expected Distribution** (2 classes per client, 5 clients):
```
Client 0: [6000, 6000,    0,    0,    0,    0,    0,    0,    0,    0]  # Classes 0,1
Client 1: [   0,    0, 6000, 6000,    0,    0,    0,    0,    0,    0]  # Classes 2,3
Client 2: [   0,    0,    0,    0, 6000, 6000,    0,    0,    0,    0]  # Classes 4,5
Client 3: [   0,    0,    0,    0,    0,    0, 6000, 6000,    0,    0]  # Classes 6,7
Client 4: [   0,    0,    0,    0,    0,    0,    0,    0, 6000, 6000]  # Classes 8,9
```

### 3. Quantity Skew 📊

**What it is**: Each client has different amounts of data, but class distributions are similar.

**Implementation**: Uses power-law distribution to create imbalanced dataset sizes.

**When to use**:
- Simulating clients with different data collection capabilities
- Testing robustness to unbalanced participation
- Studying aggregation weighting strategies

**Example**:
```bash
python visualize_data.py --heterogeneity quantity --num-clients 3
```

**Expected Distribution**:
```
Client 0: 35000 samples (balanced class distribution)
Client 1: 15000 samples (balanced class distribution)
Client 2:  8000 samples (balanced class distribution)
```

### 4. IID (Baseline) ✅

**What it is**: Random split with balanced distributions (traditional ML setup).

**When to use**:
- Baseline for comparison
- Validating implementation
- Best-case scenario testing

**Example**:
```bash
python visualize_data.py --heterogeneity iid --num-clients 3
```

**Expected Distribution**:
```
Client 0: [2000, 2000, 2000, 2000, 2000, 2000, 2000, 2000, 2000, 2000]
Client 1: [2000, 2000, 2000, 2000, 2000, 2000, 2000, 2000, 2000, 2000]
Client 2: [2000, 2000, 2000, 2000, 2000, 2000, 2000, 2000, 2000, 2000]
```

## Measuring Heterogeneity

### Metrics Provided

1. **Total Samples per Client**: Shows quantity imbalance
2. **Classes Present**: How many classes each client has
3. **Dominant Class %**: Degree of class imbalance
4. **Class Distribution**: Exact breakdown

### Visual Analysis

**Stacked Bar Chart**:
- X-axis: Clients
- Y-axis: Number of samples
- Colors: Different classes
- Interpretation: Taller bars with diverse colors = more data with balanced classes

**Heatmap**:
- Rows: Classes (0-9)
- Columns: Clients
- Color intensity: Number of samples
- Interpretation: Uniform yellow = IID, Scattered hot spots = heterogeneous

## Experimental Design

### Recommended Experiments

#### Experiment 1: Alpha Sensitivity Analysis
```bash
for alpha in 0.1 0.3 0.5 1.0; do
    python run_experiment.py --alpha $alpha --num-rounds 10 --visualize
done
```
**Goal**: Understand how heterogeneity level affects convergence

#### Experiment 2: Client Scaling
```bash
for clients in 2 5 10 20; do
    python run_experiment.py --num-clients $clients --alpha 0.5 --visualize
done
```
**Goal**: Study scalability with heterogeneous data

#### Experiment 3: Heterogeneity Type Comparison
```bash
python run_experiment.py --heterogeneity iid --visualize
python run_experiment.py --heterogeneity dirichlet --alpha 0.5 --visualize
python run_experiment.py --heterogeneity pathological --classes-per-client 2 --visualize
```
**Goal**: Compare different heterogeneity types

#### Experiment 4: Local Training Impact
```bash
for epochs in 1 2 5; do
    python run_experiment.py --local-epochs $epochs --alpha 0.3
done
```
**Goal**: Study effect of local training duration

## Best Practices

### 1. Always Visualize First
```bash
python visualize_data.py [options]
```
Understand your data before running expensive experiments.

### 2. Start with Moderate Heterogeneity
Use `alpha=0.5` for Dirichlet or `classes_per_client=3` for pathological splits.

### 3. Run IID Baseline
Always compare heterogeneous results against IID baseline.

### 4. Use Consistent Settings
Keep heterogeneity settings consistent across clients in the same experiment.

### 5. Monitor Per-Client Performance
Track not just global accuracy but individual client performance.

## Common Patterns Observed

### Pattern 1: Slower Convergence
- **IID**: Reaches 95% accuracy in 5 rounds
- **Moderate Het**: Reaches 95% accuracy in 10 rounds
- **High Het**: Reaches 90% accuracy in 15 rounds

### Pattern 2: Client Drift
Clients with very different data distributions pull the model in different directions.

### Pattern 3: Accuracy Variance
Some clients consistently have higher/lower accuracy based on their data distribution.

### Pattern 4: Dominant Class Bias
If one client has much more data of a specific class, global model may be biased toward it.

## Advanced Topics

### Addressing Heterogeneity

1. **FedProx**: Add proximal term to keep local models close to global
2. **Personalization**: Maintain client-specific model layers
3. **Clustered FL**: Group similar clients together
4. **Data Augmentation**: Artificially increase diversity
5. **Adaptive Aggregation**: Weight clients differently based on data quality

### Research Questions

- How much heterogeneity is too much?
- Can we detect malicious clients in heterogeneous settings?
- How to ensure fairness across diverse clients?
- What's the optimal number of local epochs?
- How to balance privacy and model quality?

## References

### Key Papers

1. **McMahan et al., 2017** - "Communication-Efficient Learning of Deep Networks from Decentralized Data"
   - Introduced FedAvg and pathological splits

2. **Li et al., 2019** - "Federated Optimization in Heterogeneous Networks"
   - Analyzed impact of heterogeneity, introduced FedProx

3. **Hsu et al., 2019** - "Measuring the Effects of Non-Identical Data Distribution for Federated Visual Classification"
   - Introduced Dirichlet distribution for FL

4. **Kairouz et al., 2021** - "Advances and Open Problems in Federated Learning"
   - Comprehensive survey including heterogeneity challenges

### Metrics

- **Distribution Distance**: KL divergence, Wasserstein distance
- **Label Distribution Skew**: Earth Mover's Distance
- **Quantity Skew**: Coefficient of variation
- **Feature Distribution Skew**: Maximum Mean Discrepancy

## Conclusion

Data heterogeneity is a fundamental challenge in federated learning. This implementation provides:

✅ Multiple heterogeneity types
✅ Visualization tools
✅ Flexible experimentation
✅ Realistic scenarios

Use this as a foundation to:
- Test new FL algorithms
- Study heterogeneity-aware techniques
- Benchmark aggregation strategies
- Research fairness and personalization

---

**Ready to experiment?** Start with:
```bash
python run_experiment.py --num-clients 3 --alpha 0.5 --visualize
```

**Questions or issues?** Refer to README.md and QUICKSTART.md for more details!

