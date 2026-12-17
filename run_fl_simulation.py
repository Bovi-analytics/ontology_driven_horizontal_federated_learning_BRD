"""
run_fl_simulation.py - Federated Learning Simulation

This script orchestrates the federated learning simulation where all 6 labs
run on the same machine. Supports both local and Azure aggregation.

Usage:
    # Local aggregation (default)
    python run_fl_simulation.py

    # Azure aggregation
    python run_fl_simulation.py --use-azure

Pipeline:
1. Load global graph structure
2. Create FL server with global model
3. Create FL clients for each lab
4. For each communication round:
   a. Server sends global weights to all clients
   b. Each client trains locally for LOCAL_EPOCHS
   c. Clients send updated weights + sample counts to server
   d. Server aggregates using FedAvg (local or Azure)
   e. Server evaluates global model
   f. Early stopping if no improvement
5. Final evaluation on test set
6. Save results and plots

This uses the SAME model architecture and training logic as centralized train.py
"""

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from pathlib import Path
import pickle
import argparse
from tqdm import tqdm
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

from fl_client import FLClient, create_clients
from fl_server import FLServer
from fl_config import load_global_categories

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

# =============================================================================
# FL CONFIGURATION (Same hyperparameters as centralized train.py)
# =============================================================================

NUM_ROUNDS = 50          # Communication rounds (similar to epochs)
LOCAL_EPOCHS = 10        # Local training epochs per round
PATIENCE = 10            # Early stopping patience
BATCH_SIZE = 32          # Same as centralized
LEARNING_RATE = 0.001    # Same as centralized

BASE_DIR = Path(__file__).parent
FL_OUTPUT_DIR = BASE_DIR / 'fl_outputs'
GLOBAL_OUTPUT_DIR = FL_OUTPUT_DIR / 'global'


def run_federated_learning(use_azure=False):
    """
    Main FL simulation function.

    Args:
        use_azure: If True, use Azure for aggregation; if False, use local FedAvg

    Implements FedAvg algorithm:
    1. Initialize global model
    2. For each round:
       - Distribute global weights
       - Local training at each client
       - Collect and aggregate weights
       - Evaluate global model
    """

    # Load auto-detected global categories first
    feature_dim = load_global_categories()

    print("="*80)
    aggregation_mode = "(Azure Aggregation)" if use_azure else "(Local Aggregation)"
    print(f"FEDERATED LEARNING SIMULATION {aggregation_mode}")
    print("="*80)
    print(f"[Config] Loaded global categories. Feature dimension: {feature_dim}D")

    # Device configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # =========================================================================
    # Step 1: Load Graph Structure
    # =========================================================================

    print("\n[Step 1] Loading ontology-driven graph structure...")

    graph_data = torch.load(GLOBAL_OUTPUT_DIR / 'graph_structure.pt')
    edge_index = graph_data['edge_index']
    node_to_id = graph_data['node_to_id']
    num_nodes = graph_data['num_nodes']

    print(f"  Nodes: {num_nodes}")
    print(f"  Edges: {edge_index.shape[1]}")
    print(f"  Source: {graph_data.get('ontology_source', 'LHO_GraphBuilder_Extension.ttl')}")

    # =========================================================================
    # Step 2: Initialize FL Server
    # =========================================================================

    print("\n[Step 2] Initializing FL Server...")

    server = FLServer(
        device, edge_index, node_to_id, num_nodes,
        feature_dim=feature_dim,
        use_azure=use_azure
    )

    # =========================================================================
    # Step 3: Create FL Clients
    # =========================================================================

    print("\n[Step 3] Creating FL Clients for each lab...")

    clients = create_clients(
        device, edge_index, node_to_id, num_nodes,
        feature_dim=feature_dim
    )

    print(f"\n  Active clients: {len(clients)}")
    total_train_samples = 0
    for lab_id, client in clients.items():
        print(f"    Lab {lab_id}: {client.n_train:,} train, {client.n_val:,} val samples")
        total_train_samples += client.n_train

    print(f"\n  Total training samples across all labs: {total_train_samples:,}")

    if len(clients) < 2:
        print("\n  ERROR: Need at least 2 clients for federated learning!")
        return

    # =========================================================================
    # Step 4: Federated Training Loop
    # =========================================================================

    print("\n[Step 4] Starting Federated Training...")
    print(f"  Communication Rounds: {NUM_ROUNDS}")
    print(f"  Local Epochs per Round: {LOCAL_EPOCHS}")
    print(f"  Early Stopping Patience: {PATIENCE}")
    print()

    # Training tracking
    best_global_r2 = -float('inf')
    best_round = 0
    patience_counter = 0

    # History for plotting
    history = {
        'round': [],
        'global_val_r2': [],
        'global_val_loss': [],
        'global_val_mae': [],
        'global_val_rmse': [],
        'per_lab_val_r2': []
    }

    for round_num in range(1, NUM_ROUNDS + 1):
        print(f"\n{'='*60}")
        print(f"ROUND {round_num}/{NUM_ROUNDS}")
        print(f"{'='*60}")

        # ---------------------------------------------------------------------
        # Step 4a: Distribute Global Weights to Clients
        # ---------------------------------------------------------------------
        global_weights = server.get_global_weights()

        for lab_id, client in clients.items():
            client.set_weights(global_weights)

        # ---------------------------------------------------------------------
        # Step 4b: Local Training at Each Client
        # ---------------------------------------------------------------------
        print("\n[Local Training]")

        client_results = []
        per_lab_r2 = {}

        for lab_id, client in clients.items():
            result = client.train_local(LOCAL_EPOCHS, verbose=True)
            client_results.append(result)
            per_lab_r2[lab_id] = result['val_r2']

        # ---------------------------------------------------------------------
        # Step 4c: Aggregate Weights (FedAvg)
        # ---------------------------------------------------------------------
        server.aggregate_weights(client_results)

        # ---------------------------------------------------------------------
        # Step 4d: Evaluate Global Model
        # ---------------------------------------------------------------------
        print("\n[Global Evaluation]")

        val_metrics = server.evaluate_global('val')

        print(f"  Global Val R2:   {val_metrics['r2']:.4f}")
        print(f"  Global Val MAE:  {val_metrics['mae']*100:.2f}%")
        print(f"  Global Val RMSE: {val_metrics['rmse']*100:.2f}%")
        print(f"  Global Val Loss: {val_metrics['loss']:.6f}")

        # Record history
        history['round'].append(round_num)
        history['global_val_r2'].append(val_metrics['r2'])
        history['global_val_loss'].append(val_metrics['loss'])
        history['global_val_mae'].append(val_metrics['mae'])
        history['global_val_rmse'].append(val_metrics['rmse'])
        history['per_lab_val_r2'].append(per_lab_r2)

        server.record_round(round_num, val_metrics, per_lab_r2)

        # ---------------------------------------------------------------------
        # Step 4e: Early Stopping Check
        # ---------------------------------------------------------------------
        if val_metrics['r2'] > best_global_r2:
            best_global_r2 = val_metrics['r2']
            best_round = round_num
            patience_counter = 0

            # Save best model
            server.save_model()
            print(f"\n  [NEW BEST] R2: {best_global_r2:.4f} at round {best_round}")
        else:
            patience_counter += 1
            print(f"\n  No improvement. Patience: {patience_counter}/{PATIENCE}")

            if patience_counter >= PATIENCE:
                print(f"\n[EARLY STOPPING] at round {round_num}")
                print(f"Best R2: {best_global_r2:.4f} at round {best_round}")
                break

    # =========================================================================
    # Step 5: Final Evaluation on Test Set
    # =========================================================================

    print("\n" + "="*80)
    print("[Step 5] Final Evaluation on Test Set")
    print("="*80)

    # Load best model
    best_model_path = GLOBAL_OUTPUT_DIR / 'best_fl_model.pt'
    checkpoint = torch.load(best_model_path, weights_only=False)
    server.global_model.load_state_dict(checkpoint['model_state_dict'])

    test_metrics = server.evaluate_global('test')

    print(f"\n  Test Results (Best FL Model from Round {best_round}):")
    print(f"    R2:   {test_metrics['r2']:.4f}")
    print(f"    MAE:  {test_metrics['mae']*100:.2f}%")
    print(f"    RMSE: {test_metrics['rmse']*100:.2f}%")

    # =========================================================================
    # Step 5b: Save Test Predictions with Metadata
    # =========================================================================

    # Get predictions for all test samples
    server.global_model.eval()
    all_preds = []

    with torch.no_grad():
        for universal_feat, targets, node_ids_batch in server.test_loader:
            universal_feat = universal_feat.to(device)
            node_ids_batch = node_ids_batch.to(device)

            predictions = server.global_model(universal_feat, node_ids_batch, server.edge_index)
            all_preds.append(predictions.cpu().numpy())

    all_preds = np.concatenate(all_preds).flatten()

    # Create predictions DataFrame with metadata
    test_predictions_df = server.meta_test_global.copy()
    test_predictions_df['true_prevalence'] = server.y_test_global
    test_predictions_df['predicted_prevalence'] = all_preds

    # Keep only required columns for plot_results.py
    columns_to_keep = ['YearMonth', 'Country', 'Pathogen', 'Breed', 'SampleType',
                       'DiagnosticTest', 'true_prevalence', 'predicted_prevalence']
    test_predictions_df = test_predictions_df[columns_to_keep]

    # Save to CSV
    test_predictions_path = GLOBAL_OUTPUT_DIR / 'test_predictions_fl.csv'
    test_predictions_df.to_csv(test_predictions_path, index=False)

    # =========================================================================
    # Step 6: Save Results and Plots
    # =========================================================================

    # Save training history
    server.save_history()

    with open(GLOBAL_OUTPUT_DIR / 'fl_history.pkl', 'wb') as f:
        pickle.dump(history, f)

    # Save training history in format compatible with plot_results.py
    training_history_data = {
        'train_loss': history['global_val_loss'],  # FL doesn't track train loss separately
        'val_loss': history['global_val_loss'],
        'val_r2': history['global_val_r2'],
        'best_epoch': best_round,
        'best_val_r2': best_global_r2
    }
    with open(GLOBAL_OUTPUT_DIR / 'training_history_data.pkl', 'wb') as f:
        pickle.dump(training_history_data, f)

    # Plot training history
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Plot 1: Loss curve
    axes[0].plot(history['round'], history['global_val_loss'], label='Global Val Loss', alpha=0.7)
    axes[0].axvline(x=best_round, color='red', linestyle='--', alpha=0.5, label=f'Best Round ({best_round})')
    axes[0].set_xlabel('Communication Round')
    axes[0].set_ylabel('Huber Loss')
    axes[0].set_title('Global Validation Loss (Federated Learning)')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Plot 2: R2 curve
    axes[1].plot(history['round'], history['global_val_r2'], label='Global Val R2', color='green', alpha=0.7)
    axes[1].axvline(x=best_round, color='red', linestyle='--', alpha=0.5, label=f'Best Round ({best_round})')
    axes[1].set_xlabel('Communication Round')
    axes[1].set_ylabel('R2 Score')
    axes[1].set_title('Global Validation R2 Score (FedAvg)')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(GLOBAL_OUTPUT_DIR / 'fl_training_history.png', dpi=150, bbox_inches='tight')
    plt.close()

    # Plot per-lab R2 over rounds
    fig, ax = plt.subplots(figsize=(12, 6))

    for lab_id in clients.keys():
        lab_r2_history = [h.get(lab_id, 0) for h in history['per_lab_val_r2']]
        ax.plot(history['round'], lab_r2_history, label=f'Lab {lab_id}', alpha=0.7)

    ax.plot(history['round'], history['global_val_r2'], label='Global', linewidth=2, color='black')
    ax.axvline(x=best_round, color='red', linestyle='--', alpha=0.5, label=f'Best Round')
    ax.set_xlabel('Communication Round')
    ax.set_ylabel('Validation R2 Score')
    ax.set_title('Per-Lab vs Global R2 Over Training')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(GLOBAL_OUTPUT_DIR / 'fl_per_lab_r2.png', dpi=150, bbox_inches='tight')
    plt.close()

    # =========================================================================
    # Step 7: Summary
    # =========================================================================

    print("\n" + "="*80)
    print("FEDERATED LEARNING COMPLETE")
    print("="*80)

    print(f"\n[FL Configuration]")
    print(f"  Communication Rounds: {len(history['round'])}")
    print(f"  Local Epochs per Round: {LOCAL_EPOCHS}")
    print(f"  Total Local Epochs: {len(history['round']) * LOCAL_EPOCHS}")
    print(f"  Number of Clients: {len(clients)}")
    print(f"  Total Training Samples: {total_train_samples:,}")


    print(f"\n[Best Results (Round {best_round})]")
    print(f"  Validation R2: {best_global_r2:.4f}")
    print(f"  Test R2:       {test_metrics['r2']:.4f}")
    print(f"  Test MAE:      {test_metrics['mae']*100:.2f}%")
    print(f"  Test RMSE:     {test_metrics['rmse']*100:.2f}%")

    print(f"\n[Per-Lab Final Validation R2]")
    final_per_lab = history['per_lab_val_r2'][-1] if history['per_lab_val_r2'] else {}
    for lab_id, r2 in final_per_lab.items():
        print(f"    Lab {lab_id}: {r2:.4f}")

    print(f"\n[FedAvg Algorithm]")
    print(f"  Aggregation: Weighted average by sample count")
    print(f"  Formula: w_global = Sum(n_k / n_total) * w_k")

    print("="*80)

    return {
        'best_round': best_round,
        'best_val_r2': best_global_r2,
        'test_r2': test_metrics['r2'],
        'test_mae': test_metrics['mae'],
        'test_rmse': test_metrics['rmse'],
        'history': history
    }


if __name__ == "__main__":
    # Parse command-line arguments
    parser = argparse.ArgumentParser(description='Federated Learning Simulation')
    parser.add_argument('--use-azure', action='store_true', default=True,
                        help='Use Azure for aggregation (default: True)')
    parser.add_argument('--local', action='store_true',
                        help='Use local FedAvg instead of Azure')


    args = parser.parse_args()

    # If --local flag is set, disable Azure
    if args.local:
        args.use_azure = False

    # Check if feature building was done
    if not (GLOBAL_OUTPUT_DIR / 'graph_structure.pt').exists():
        print("ERROR: Graph structure not found!")
        print("Please run the following first:")
        print("  1. python feature_builder.py")
        print("  2. python graph_builder.py")
    else:
        # Run FL simulation
        results = run_federated_learning(
            use_azure=args.use_azure
        )
