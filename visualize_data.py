"""Standalone script to visualize data distribution without running FL."""

import argparse
from torchvision import datasets, transforms
from data_utils import (
    create_heterogeneous_partitions,
    create_pathological_partitions,
    create_quantity_skew_partitions,
    analyze_partition_distribution
)
import numpy as np
from torch.utils.data import Subset


def main():
    parser = argparse.ArgumentParser(
        description="Visualize data heterogeneity distribution"
    )
    parser.add_argument(
        "--num-clients",
        type=int,
        default=3,
        help="Number of clients (default: 3)"
    )
    parser.add_argument(
        "--heterogeneity",
        type=str,
        default="dirichlet",
        choices=["dirichlet", "pathological", "quantity", "iid"],
        help="Type of data heterogeneity (default: dirichlet)"
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.5,
        help="Dirichlet alpha parameter (default: 0.5)"
    )
    parser.add_argument(
        "--classes-per-client",
        type=int,
        default=2,
        help="Classes per client for pathological split (default: 2)"
    )
    parser.add_argument(
        "--save-path",
        type=str,
        default=None,
        help="Path to save visualization (default: auto-generated)"
    )
    
    args = parser.parse_args()
    
    # Load MNIST dataset
    print("Loading MNIST dataset...")
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    trainset = datasets.MNIST("./data", train=True, download=True, transform=transform)
    
    # Create partitions based on heterogeneity type
    print(f"\nCreating {args.heterogeneity} partitions for {args.num_clients} clients...")
    
    if args.heterogeneity == 'dirichlet':
        print(f"Using Dirichlet distribution with alpha={args.alpha}")
        partitions, client_indices = create_heterogeneous_partitions(
            trainset, args.num_clients, alpha=args.alpha
        )
    elif args.heterogeneity == 'pathological':
        print(f"Using pathological split with {args.classes_per_client} classes per client")
        partitions, client_indices = create_pathological_partitions(
            trainset, args.num_clients, classes_per_client=args.classes_per_client
        )
    elif args.heterogeneity == 'quantity':
        print("Using quantity skew partitioning")
        partitions, client_indices = create_quantity_skew_partitions(
            trainset, args.num_clients
        )
    elif args.heterogeneity == 'iid':
        print("Using IID partitioning")
        indices = np.arange(len(trainset))
        np.random.shuffle(indices)
        partition_size = len(trainset) // args.num_clients
        client_indices = []
        for i in range(args.num_clients):
            start = i * partition_size
            end = start + partition_size if i < args.num_clients - 1 else len(trainset)
            client_indices.append(indices[start:end].tolist())
        partitions = [Subset(trainset, idx) for idx in client_indices]
    
    # Generate save path if not provided
    if args.save_path is None:
        save_path = f"./data_distribution_{args.heterogeneity}"
        if args.heterogeneity == 'dirichlet':
            save_path += f"_alpha{args.alpha}"
        elif args.heterogeneity == 'pathological':
            save_path += f"_c{args.classes_per_client}"
        save_path += f"_n{args.num_clients}.png"
    else:
        save_path = args.save_path
    
    # Analyze and visualize
    print(f"\nAnalyzing distribution...")
    distribution = analyze_partition_distribution(
        trainset, client_indices, num_classes=10, save_path=save_path
    )
    
    print(f"\n✓ Visualization complete!")
    print(f"✓ Saved to: {save_path}")


if __name__ == "__main__":
    main()

