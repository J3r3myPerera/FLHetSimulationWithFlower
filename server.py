"""Flower Server for Federated Learning."""

import argparse
from typing import List, Tuple, Dict, Optional

import flwr as fl
from flwr.common import Metrics
from flwr.server.strategy import FedAvg


def weighted_average(metrics: List[Tuple[int, Metrics]]) -> Metrics:
    """Aggregate metrics from multiple clients using weighted average."""
    
    # Multiply accuracy of each client by number of examples used
    accuracies = [num_examples * m["accuracy"] for num_examples, m in metrics]
    examples = [num_examples for num_examples, _ in metrics]
    
    # Aggregate and return custom metric (weighted average)
    return {"accuracy": sum(accuracies) / sum(examples)}


def main():
    """Start Flower server."""
    parser = argparse.ArgumentParser(description="Flower Server")
    parser.add_argument(
        "--num-rounds",
        type=int,
        default=5,
        help="Number of federated learning rounds (default: 5)"
    )
    parser.add_argument(
        "--min-clients",
        type=int,
        default=2,
        help="Minimum number of clients (default: 2)"
    )
    parser.add_argument(
        "--server-address",
        type=str,
        default="0.0.0.0:8080",
        help="Server address (default: 0.0.0.0:8080)"
    )
    parser.add_argument(
        "--local-epochs",
        type=int,
        default=1,
        help="Number of local epochs per round (default: 1)"
    )
    
    args = parser.parse_args()
    
    # Define strategy
    strategy = FedAvg(
        fraction_fit=1.0,  # Use 100% of available clients for training
        fraction_evaluate=1.0,  # Use 100% of available clients for evaluation
        min_fit_clients=args.min_clients,  # Minimum number of clients for training
        min_evaluate_clients=args.min_clients,  # Minimum number of clients for evaluation
        min_available_clients=args.min_clients,  # Wait until at least this many clients are available
        evaluate_metrics_aggregation_fn=weighted_average,  # Aggregation function for metrics
        on_fit_config_fn=lambda server_round: {
            "local_epochs": args.local_epochs,
            "server_round": server_round,
        },
    )
    
    print(f"Starting Flower server on {args.server_address}")
    print(f"Configuration:")
    print(f"  - Rounds: {args.num_rounds}")
    print(f"  - Minimum clients: {args.min_clients}")
    print(f"  - Local epochs per round: {args.local_epochs}")
    
    # Start Flower server
    fl.server.start_server(
        server_address=args.server_address,
        config=fl.server.ServerConfig(num_rounds=args.num_rounds),
        strategy=strategy,
    )
    
    print("\nFederated Learning completed!")


if __name__ == "__main__":
    main()

