"""Flower Client for Federated Learning."""

import argparse
from collections import OrderedDict

import flwr as fl
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model import SimpleNet, train, test
from data_utils import (
    create_heterogeneous_partitions,
    create_quantity_skew_partitions,
    create_pathological_partitions,
    analyze_partition_distribution
)


class FlowerClient(fl.client.NumPyClient):
    """Flower client implementing MNIST classification."""
    
    def __init__(self, net, trainloader, testloader, device):
        self.net = net
        self.trainloader = trainloader
        self.testloader = testloader
        self.device = device

    def get_parameters(self, config):
        """Get model parameters as a list of NumPy ndarrays."""
        return [val.cpu().numpy() for _, val in self.net.state_dict().items()]

    def set_parameters(self, parameters):
        """Set model parameters from a list of NumPy ndarrays."""
        params_dict = zip(self.net.state_dict().keys(), parameters)
        state_dict = OrderedDict({k: torch.Tensor(v) for k, v in params_dict})
        self.net.load_state_dict(state_dict, strict=True)

    def fit(self, parameters, config):
        """Train the model on the local dataset."""
        self.set_parameters(parameters)
        
        # Get training config
        epochs = config.get("local_epochs", 1)
        
        # Train
        loss, accuracy = train(self.net, self.trainloader, epochs, self.device)
        
        # Return updated model parameters and metrics
        return self.get_parameters(config={}), len(self.trainloader.dataset), {
            "loss": float(loss),
            "accuracy": float(accuracy)
        }

    def evaluate(self, parameters, config):
        """Evaluate the model on the local test dataset."""
        self.set_parameters(parameters)
        loss, accuracy = test(self.net, self.testloader, self.device)
        
        return float(loss), len(self.testloader.dataset), {
            "accuracy": float(accuracy)
        }


def load_data(partition_id, num_partitions, heterogeneity_type='dirichlet', alpha=0.5, 
              classes_per_client=2, visualize=False):
    """
    Load MNIST dataset and partition it for federated learning with heterogeneity.
    
    Args:
        partition_id: ID of this client's partition
        num_partitions: Total number of partitions
        heterogeneity_type: Type of heterogeneity ('dirichlet', 'pathological', 'quantity', 'iid')
        alpha: Dirichlet concentration parameter (only for 'dirichlet')
        classes_per_client: Number of classes per client (only for 'pathological')
        visualize: Whether to visualize data distribution
    
    Returns:
        trainloader, testloader
    """
    # Download and transform MNIST data
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    trainset = datasets.MNIST("./data", train=True, download=True, transform=transform)
    testset = datasets.MNIST("./data", train=False, download=True, transform=transform)
    
    # Create heterogeneous partitions based on type
    if heterogeneity_type == 'dirichlet':
        print(f"Creating Dirichlet partitions (alpha={alpha})...")
        partitions, client_indices = create_heterogeneous_partitions(
            trainset, num_partitions, alpha=alpha
        )
    elif heterogeneity_type == 'pathological':
        print(f"Creating pathological partitions ({classes_per_client} classes per client)...")
        partitions, client_indices = create_pathological_partitions(
            trainset, num_partitions, classes_per_client=classes_per_client
        )
    elif heterogeneity_type == 'quantity':
        print("Creating quantity-skewed partitions...")
        partitions, client_indices = create_quantity_skew_partitions(
            trainset, num_partitions
        )
    elif heterogeneity_type == 'iid':
        print("Creating IID partitions...")
        # Simple IID partitioning
        import numpy as np
        indices = np.arange(len(trainset))
        np.random.shuffle(indices)
        partition_size = len(trainset) // num_partitions
        client_indices = []
        for i in range(num_partitions):
            start = i * partition_size
            end = start + partition_size if i < num_partitions - 1 else len(trainset)
            client_indices.append(indices[start:end].tolist())
        from torch.utils.data import Subset
        partitions = [Subset(trainset, idx) for idx in client_indices]
    else:
        raise ValueError(f"Unknown heterogeneity type: {heterogeneity_type}")
    
    # Visualize distribution if requested (only for partition 0 to avoid multiple plots)
    if visualize and partition_id == 0:
        try:
            analyze_partition_distribution(
                trainset, client_indices, num_classes=10,
                save_path=f'./data_distribution_{heterogeneity_type}.png'
            )
        except Exception as e:
            print(f"Warning: Could not visualize distribution: {e}")
    
    # Create data loaders
    trainloader = DataLoader(partitions[partition_id], batch_size=32, shuffle=True)
    testloader = DataLoader(testset, batch_size=32)
    
    return trainloader, testloader


def main():
    """Start Flower client."""
    parser = argparse.ArgumentParser(description="Flower Client")
    parser.add_argument(
        "--partition-id",
        type=int,
        default=0,
        help="Partition ID for this client (default: 0)"
    )
    parser.add_argument(
        "--num-partitions",
        type=int,
        default=2,
        help="Total number of partitions (default: 2)"
    )
    parser.add_argument(
        "--server-address",
        type=str,
        default="127.0.0.1:8080",
        help="Server address (default: 127.0.0.1:8080)"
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
        help="Dirichlet alpha parameter - lower means more heterogeneous (default: 0.5)"
    )
    parser.add_argument(
        "--classes-per-client",
        type=int,
        default=2,
        help="Number of classes per client for pathological split (default: 2)"
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Visualize data distribution (only client 0 will generate plot)"
    )
    
    args = parser.parse_args()
    
    # Set device
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device}")
    
    # Load data with heterogeneity
    print(f"\nClient {args.partition_id} Configuration:")
    print(f"  Heterogeneity type: {args.heterogeneity}")
    if args.heterogeneity == 'dirichlet':
        print(f"  Alpha parameter: {args.alpha}")
    elif args.heterogeneity == 'pathological':
        print(f"  Classes per client: {args.classes_per_client}")
    
    trainloader, testloader = load_data(
        args.partition_id, 
        args.num_partitions,
        heterogeneity_type=args.heterogeneity,
        alpha=args.alpha,
        classes_per_client=args.classes_per_client,
        visualize=args.visualize
    )
    
    print(f"  Training samples: {len(trainloader.dataset)}")
    print(f"  Test samples: {len(testloader.dataset)}\n")
    
    # Load model
    net = SimpleNet().to(device)
    
    # Start Flower client
    client = FlowerClient(net, trainloader, testloader, device)
    
    print(f"Starting client {args.partition_id}, connecting to {args.server_address}")
    fl.client.start_client(
        server_address=args.server_address,
        client=client
    )


if __name__ == "__main__":
    main()

