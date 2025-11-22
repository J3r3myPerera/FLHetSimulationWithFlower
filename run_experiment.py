"""Script to run federated learning experiments with different heterogeneity settings."""

import subprocess
import time
import sys
import argparse
from pathlib import Path


def run_experiment(num_clients=3, num_rounds=5, heterogeneity='dirichlet', 
                   alpha=0.5, classes_per_client=2, local_epochs=1, visualize=False):
    """
    Run a complete federated learning experiment.
    
    Args:
        num_clients: Number of clients to simulate
        num_rounds: Number of federated learning rounds
        heterogeneity: Type of data heterogeneity
        alpha: Dirichlet alpha parameter
        classes_per_client: Classes per client for pathological split
        local_epochs: Number of local epochs per round
        visualize: Whether to visualize data distribution
    """
    print("="*70)
    print("FEDERATED LEARNING EXPERIMENT")
    print("="*70)
    print(f"Configuration:")
    print(f"  Number of clients: {num_clients}")
    print(f"  Federated rounds: {num_rounds}")
    print(f"  Heterogeneity type: {heterogeneity}")
    if heterogeneity == 'dirichlet':
        print(f"  Alpha parameter: {alpha}")
    elif heterogeneity == 'pathological':
        print(f"  Classes per client: {classes_per_client}")
    print(f"  Local epochs: {local_epochs}")
    print("="*70 + "\n")
    
    # Start server
    print("Starting Flower server...")
    server_cmd = [
        sys.executable, "server.py",
        "--num-rounds", str(num_rounds),
        "--min-clients", str(num_clients),
        "--local-epochs", str(local_epochs)
    ]
    
    server_process = subprocess.Popen(
        server_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        universal_newlines=True,
        bufsize=1
    )
    
    # Wait for server to start
    time.sleep(3)
    
    # Start clients
    client_processes = []
    print(f"\nStarting {num_clients} clients...\n")
    
    for i in range(num_clients):
        client_cmd = [
            sys.executable, "client.py",
            "--partition-id", str(i),
            "--num-partitions", str(num_clients),
            "--heterogeneity", heterogeneity,
            "--alpha", str(alpha),
            "--classes-per-client", str(classes_per_client)
        ]
        
        if visualize and i == 0:
            client_cmd.append("--visualize")
        
        client_process = subprocess.Popen(
            client_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            bufsize=1
        )
        client_processes.append(client_process)
        time.sleep(1)
    
    print(f"All {num_clients} clients started!\n")
    print("="*70)
    print("Experiment running... (this may take several minutes)")
    print("="*70 + "\n")
    
    # Monitor server output
    try:
        for line in server_process.stdout:
            print(f"[SERVER] {line}", end='')
            if "Federated Learning completed!" in line or "FL finished" in line:
                break
    except KeyboardInterrupt:
        print("\n\nExperiment interrupted by user.")
    finally:
        # Cleanup
        print("\nCleaning up processes...")
        server_process.terminate()
        for client_process in client_processes:
            client_process.terminate()
        
        # Wait for processes to finish
        server_process.wait(timeout=5)
        for client_process in client_processes:
            try:
                client_process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                client_process.kill()
        
        print("Experiment completed!\n")


def main():
    parser = argparse.ArgumentParser(
        description="Run federated learning experiment with data heterogeneity"
    )
    parser.add_argument(
        "--num-clients",
        type=int,
        default=3,
        help="Number of clients (default: 3)"
    )
    parser.add_argument(
        "--num-rounds",
        type=int,
        default=5,
        help="Number of federated rounds (default: 5)"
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
        help="Dirichlet alpha - lower is more heterogeneous (default: 0.5)"
    )
    parser.add_argument(
        "--classes-per-client",
        type=int,
        default=2,
        help="Classes per client for pathological split (default: 2)"
    )
    parser.add_argument(
        "--local-epochs",
        type=int,
        default=1,
        help="Number of local training epochs (default: 1)"
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Visualize data distribution"
    )
    
    args = parser.parse_args()
    
    run_experiment(
        num_clients=args.num_clients,
        num_rounds=args.num_rounds,
        heterogeneity=args.heterogeneity,
        alpha=args.alpha,
        classes_per_client=args.classes_per_client,
        local_epochs=args.local_epochs,
        visualize=args.visualize
    )


if __name__ == "__main__":
    main()

