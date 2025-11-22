"""Data partitioning utilities for heterogeneous federated learning."""

import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import Subset
import torch


def create_heterogeneous_partitions(dataset, num_partitions, alpha=0.5, min_samples_per_client=10):
    """
    Create heterogeneous data partitions using Dirichlet distribution.
    
    Args:
        dataset: PyTorch dataset to partition
        num_partitions: Number of clients/partitions
        alpha: Dirichlet concentration parameter (lower = more heterogeneous)
               - alpha < 0.1: highly heterogeneous
               - alpha = 0.5: moderate heterogeneity
               - alpha > 1.0: closer to IID
        min_samples_per_client: Minimum samples each client should have
    
    Returns:
        List of Subset objects, one for each partition
    """
    # Get labels
    if hasattr(dataset, 'targets'):
        labels = np.array(dataset.targets)
    elif hasattr(dataset, 'labels'):
        labels = np.array(dataset.labels)
    else:
        labels = np.array([dataset[i][1] for i in range(len(dataset))])
    
    num_classes = len(np.unique(labels))
    num_samples = len(labels)
    
    # Group indices by class
    class_indices = [np.where(labels == i)[0] for i in range(num_classes)]
    
    # Initialize client indices
    client_indices = [[] for _ in range(num_partitions)]
    
    # Distribute samples using Dirichlet distribution
    for class_idx, indices in enumerate(class_indices):
        np.random.shuffle(indices)
        
        # Sample proportions from Dirichlet distribution
        proportions = np.random.dirichlet(np.repeat(alpha, num_partitions))
        
        # Balance proportions to ensure minimum samples
        proportions = np.array([p * (len(indices) - min_samples_per_client * num_partitions) 
                                for p in proportions])
        proportions = proportions / proportions.sum()
        
        # Add minimum samples to each proportion
        proportions = proportions * len(indices)
        
        # Distribute indices according to proportions
        start_idx = 0
        for client_id in range(num_partitions):
            end_idx = start_idx + int(proportions[client_id])
            client_indices[client_id].extend(indices[start_idx:end_idx])
            start_idx = end_idx
        
        # Distribute remaining samples
        remaining = indices[start_idx:]
        for idx, sample_idx in enumerate(remaining):
            client_indices[idx % num_partitions].append(sample_idx)
    
    # Shuffle each client's indices
    for client_id in range(num_partitions):
        np.random.shuffle(client_indices[client_id])
    
    # Create subsets
    partitions = [Subset(dataset, indices) for indices in client_indices]
    
    return partitions, client_indices


def create_quantity_skew_partitions(dataset, num_partitions, skew_factor=2.0):
    """
    Create partitions with quantity skew (different amounts of data per client).
    
    Args:
        dataset: PyTorch dataset to partition
        num_partitions: Number of clients/partitions
        skew_factor: Factor controlling quantity imbalance (higher = more skewed)
    
    Returns:
        List of Subset objects, one for each partition
    """
    num_samples = len(dataset)
    indices = np.arange(num_samples)
    np.random.shuffle(indices)
    
    # Generate skewed proportions using power law
    proportions = np.random.power(skew_factor, num_partitions)
    proportions = proportions / proportions.sum()
    
    # Calculate partition sizes
    partition_sizes = (proportions * num_samples).astype(int)
    
    # Adjust to use all samples
    partition_sizes[-1] = num_samples - partition_sizes[:-1].sum()
    
    # Create partitions
    client_indices = []
    start_idx = 0
    for size in partition_sizes:
        end_idx = start_idx + size
        client_indices.append(indices[start_idx:end_idx].tolist())
        start_idx = end_idx
    
    partitions = [Subset(dataset, idx) for idx in client_indices]
    
    return partitions, client_indices


def create_pathological_partitions(dataset, num_partitions, classes_per_client=2):
    """
    Create pathological non-IID partitions (each client has only a few classes).
    
    Args:
        dataset: PyTorch dataset to partition
        num_partitions: Number of clients/partitions
        classes_per_client: Number of classes per client
    
    Returns:
        List of Subset objects, one for each partition
    """
    # Get labels
    if hasattr(dataset, 'targets'):
        labels = np.array(dataset.targets)
    elif hasattr(dataset, 'labels'):
        labels = np.array(dataset.labels)
    else:
        labels = np.array([dataset[i][1] for i in range(len(dataset))])
    
    num_classes = len(np.unique(labels))
    
    # Group indices by class
    class_indices = [np.where(labels == i)[0] for i in range(num_classes)]
    for indices in class_indices:
        np.random.shuffle(indices)
    
    # Assign classes to clients
    client_classes = []
    for i in range(num_partitions):
        # Randomly select classes for this client
        start_class = (i * classes_per_client) % num_classes
        client_class_list = []
        for j in range(classes_per_client):
            client_class_list.append((start_class + j) % num_classes)
        client_classes.append(client_class_list)
    
    # Distribute data
    client_indices = [[] for _ in range(num_partitions)]
    
    for class_id, indices in enumerate(class_indices):
        # Find which clients should have this class
        eligible_clients = [i for i, classes in enumerate(client_classes) if class_id in classes]
        
        # Split indices among eligible clients
        samples_per_client = len(indices) // len(eligible_clients)
        
        for i, client_id in enumerate(eligible_clients):
            start_idx = i * samples_per_client
            end_idx = start_idx + samples_per_client if i < len(eligible_clients) - 1 else len(indices)
            client_indices[client_id].extend(indices[start_idx:end_idx])
    
    # Shuffle each client's indices
    for client_id in range(num_partitions):
        np.random.shuffle(client_indices[client_id])
    
    partitions = [Subset(dataset, indices) for indices in client_indices]
    
    return partitions, client_indices


def analyze_partition_distribution(dataset, client_indices, num_classes=10, save_path=None):
    """
    Analyze and visualize the class distribution across clients.
    
    Args:
        dataset: PyTorch dataset
        client_indices: List of indices for each client
        num_classes: Number of classes in the dataset
        save_path: Optional path to save the visualization
    """
    # Get labels
    if hasattr(dataset, 'targets'):
        labels = np.array(dataset.targets)
    elif hasattr(dataset, 'labels'):
        labels = np.array(dataset.labels)
    else:
        labels = np.array([dataset[i][1] for i in range(len(dataset))])
    
    num_clients = len(client_indices)
    
    # Count class distribution for each client
    distribution = np.zeros((num_clients, num_classes))
    
    for client_id, indices in enumerate(client_indices):
        client_labels = labels[indices]
        for class_id in range(num_classes):
            distribution[client_id, class_id] = np.sum(client_labels == class_id)
    
    # Print statistics
    print("\n" + "="*60)
    print("DATA HETEROGENEITY ANALYSIS")
    print("="*60)
    
    for client_id in range(num_clients):
        total_samples = int(distribution[client_id].sum())
        non_zero_classes = np.sum(distribution[client_id] > 0)
        dominant_class = np.argmax(distribution[client_id])
        dominant_percentage = (distribution[client_id, dominant_class] / total_samples) * 100
        
        print(f"\nClient {client_id}:")
        print(f"  Total samples: {total_samples}")
        print(f"  Classes present: {non_zero_classes}/{num_classes}")
        print(f"  Dominant class: {dominant_class} ({dominant_percentage:.1f}%)")
        print(f"  Class distribution: {distribution[client_id].astype(int).tolist()}")
    
    # Calculate heterogeneity metrics
    total_samples_per_client = distribution.sum(axis=1)
    avg_samples = np.mean(total_samples_per_client)
    std_samples = np.std(total_samples_per_client)
    
    print(f"\n{'='*60}")
    print(f"Average samples per client: {avg_samples:.1f} ± {std_samples:.1f}")
    print(f"Min samples: {np.min(total_samples_per_client):.0f}")
    print(f"Max samples: {np.max(total_samples_per_client):.0f}")
    print(f"{'='*60}\n")
    
    # Visualize distribution
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot 1: Stacked bar chart of class distribution
    ax1 = axes[0]
    bottom = np.zeros(num_clients)
    colors = plt.cm.tab10(np.linspace(0, 1, num_classes))
    
    for class_id in range(num_classes):
        ax1.bar(range(num_clients), distribution[:, class_id], 
                bottom=bottom, label=f'Class {class_id}', color=colors[class_id])
        bottom += distribution[:, class_id]
    
    ax1.set_xlabel('Client ID', fontsize=12)
    ax1.set_ylabel('Number of Samples', fontsize=12)
    ax1.set_title('Data Distribution Across Clients', fontsize=14, fontweight='bold')
    ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left', ncol=1)
    ax1.set_xticks(range(num_clients))
    ax1.grid(axis='y', alpha=0.3)
    
    # Plot 2: Heatmap of class distribution
    ax2 = axes[1]
    im = ax2.imshow(distribution.T, aspect='auto', cmap='YlOrRd', interpolation='nearest')
    ax2.set_xlabel('Client ID', fontsize=12)
    ax2.set_ylabel('Class', fontsize=12)
    ax2.set_title('Class Distribution Heatmap', fontsize=14, fontweight='bold')
    ax2.set_xticks(range(num_clients))
    ax2.set_yticks(range(num_classes))
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax2)
    cbar.set_label('Number of Samples', rotation=270, labelpad=20)
    
    # Add text annotations
    for i in range(num_clients):
        for j in range(num_classes):
            text = ax2.text(i, j, int(distribution[i, j]),
                          ha="center", va="center", color="black", fontsize=8)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Distribution visualization saved to: {save_path}")
    
    plt.show()
    
    return distribution


def get_partition_statistics(dataset, client_indices):
    """
    Get statistics about the data partitions.
    
    Returns:
        Dictionary with partition statistics
    """
    # Get labels
    if hasattr(dataset, 'targets'):
        labels = np.array(dataset.targets)
    elif hasattr(dataset, 'labels'):
        labels = np.array(dataset.labels)
    else:
        labels = np.array([dataset[i][1] for i in range(len(dataset))])
    
    stats = {
        'num_clients': len(client_indices),
        'total_samples': len(labels),
        'samples_per_client': [len(indices) for indices in client_indices],
        'classes_per_client': []
    }
    
    for indices in client_indices:
        client_labels = labels[indices]
        unique_classes = len(np.unique(client_labels))
        stats['classes_per_client'].append(unique_classes)
    
    return stats

