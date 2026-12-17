"""
fl_server.py - FL Server for Weight Aggregation (FedAvg)

This module handles the central server in federated learning:
1. Maintains global model
2. Distributes global weights to clients
3. Aggregates client weights using FedAvg (Local or Azure)
4. Evaluates global model performance

Supports two aggregation modes:
- Local: FedAvg computed locally (for testing)
- Azure: FedAvg computed on Azure Function (for production)

Usage:
    # Local aggregation
    server = FLServer(device, edge_index, node_to_id, num_nodes, use_azure=False)

    # Azure aggregation
    server = FLServer(device, edge_index, node_to_id, num_nodes, use_azure=True)
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import pickle
import requests
import base64
import io
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import copy

from model import HybridGCNGRU

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

# =============================================================================
# AZURE FL SERVER CONFIGURATION
# =============================================================================

AZURE_FL_SERVER_URL = "https://global-fl-server-g4cjagh2gvdrane2.westeurope-01.azurewebsites.net/api/fl_server"


class HybridDataset(Dataset):
    """Dataset for Hybrid GCN+GRU model."""

    def __init__(self, X, y, node_ids):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y).unsqueeze(1)
        self.node_ids = torch.LongTensor(node_ids)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx], self.node_ids[idx]


class FLServer:
    """
    Federated Learning Server for weight aggregation.

    Implements FedAvg algorithm:
    w_global = sum_k (n_k / n_total) * w_k

    Where:
    - n_k = number of samples at client k
    - n_total = total samples across all clients
    - w_k = weights from client k

    Supports both local and Azure-based aggregation.
    """

    def __init__(self, device, edge_index, node_to_id, num_nodes, feature_dim=None,
                 use_azure=False, azure_url=None):
        """
        Initialize FL Server.

        Args:
            device: torch device (cuda or cpu)
            edge_index: Graph edge index
            node_to_id: Node to ID mapping
            num_nodes: Number of graph nodes
            feature_dim: Feature dimension (auto-detected if None)
            use_azure: If True, use Azure for aggregation; if False, use local FedAvg
            azure_url: Custom Azure FL server URL (optional)
        """
        self.device = device
        self.edge_index = edge_index.to(device)
        self.node_to_id = node_to_id
        self.num_nodes = num_nodes
        self.feature_dim = feature_dim
        self.use_azure = use_azure
        self.azure_url = azure_url or AZURE_FL_SERVER_URL

        # Paths
        self.base_dir = Path(__file__).parent
        self.global_dir = self.base_dir / 'fl_outputs' / 'global'

        # Initialize global model
        self.global_model = HybridGCNGRU(
            num_nodes=num_nodes,
            gcn_embed_dim=16,
            gru_units=64,
            dropout=0.5,
            universal_dim=feature_dim,
        ).to(device)

        # Loss function for evaluation
        self.criterion = nn.HuberLoss(delta=0.1)

        # Load combined validation/test data for global evaluation
        self._load_global_eval_data()

        # Training history
        self.history = {
            'round': [],
            'global_val_loss': [],
            'global_val_r2': [],
            'global_val_mae': [],
            'global_val_rmse': [],
            'per_lab_r2': []
        }

        # Count parameters
        param_counts = self.global_model.count_parameters()
        print(f"\n[FL Server] Model parameters:")
        print(f"  GCN:   {param_counts['gcn_params']:,}")
        print(f"  GRU:   {param_counts['gru_params']:,}")
        print(f"  Total: {param_counts['total_params']:,}")


        # Azure setup
        if self.use_azure:
            print(f"\n[FL Server] Using Azure for aggregation")
            print(f"  URL: {self.azure_url}")
            self._reset_azure_server()
        else:
            print(f"\n[FL Server] Using local FedAvg for aggregation")

    def _load_global_eval_data(self):
        """Load combined validation/test data from all labs for global evaluation."""
        print("\n[FL Server] Loading global evaluation data...")

        X_val_all = []
        y_val_all = []
        meta_val_all = []

        X_test_all = []
        y_test_all = []
        meta_test_all = []

        for lab_id in range(1, 7):
            lab_dir = self.base_dir / 'fl_outputs' / f'lab{lab_id}'

            if not lab_dir.exists():
                continue

            # Load validation data
            val_file = lab_dir / 'X_val.npy'
            if val_file.exists():
                X_val = np.load(val_file)
                y_val = np.load(lab_dir / 'y_val.npy')
                meta_val = pd.read_csv(lab_dir / 'meta_val.csv')

                if len(X_val) > 0:
                    X_val_all.append(X_val)
                    y_val_all.append(y_val)
                    meta_val_all.append(meta_val)

            # Load test data
            test_file = lab_dir / 'X_test.npy'
            if test_file.exists():
                X_test = np.load(test_file)
                y_test = np.load(lab_dir / 'y_test.npy')
                meta_test = pd.read_csv(lab_dir / 'meta_test.csv')

                if len(X_test) > 0:
                    X_test_all.append(X_test)
                    y_test_all.append(y_test)
                    meta_test_all.append(meta_test)

        # Combine validation data
        if X_val_all:
            self.X_val_global = np.concatenate(X_val_all)
            self.y_val_global = np.concatenate(y_val_all)
            self.meta_val_global = pd.concat(meta_val_all, ignore_index=True)
            self.node_ids_val = self._map_to_node_ids(self.meta_val_global)

            self.val_dataset = HybridDataset(
                self.X_val_global, self.y_val_global, self.node_ids_val
            )
            self.val_loader = DataLoader(self.val_dataset, batch_size=32, shuffle=False)

            print(f"  Global validation: {len(self.X_val_global):,} samples")
        else:
            self.val_loader = None
            print(f"  WARNING: No validation data available")

        # Combine test data
        if X_test_all:
            self.X_test_global = np.concatenate(X_test_all)
            self.y_test_global = np.concatenate(y_test_all)
            self.meta_test_global = pd.concat(meta_test_all, ignore_index=True)
            self.node_ids_test = self._map_to_node_ids(self.meta_test_global)

            self.test_dataset = HybridDataset(
                self.X_test_global, self.y_test_global, self.node_ids_test
            )
            self.test_loader = DataLoader(self.test_dataset, batch_size=32, shuffle=False)

            print(f"  Global test: {len(self.X_test_global):,} samples")
        else:
            self.test_loader = None
            print(f"  WARNING: No test data available")

    def _map_to_node_ids(self, metadata):
        """Map (Country, Pathogen) pairs to node IDs."""
        node_ids = []
        for _, row in metadata.iterrows():
            country = row['Country']
            pathogen = row['Pathogen']
            node_key = (country, pathogen)

            if node_key in self.node_to_id:
                node_ids.append(self.node_to_id[node_key])
            else:
                node_ids.append(0)

        return np.array(node_ids)

    def get_global_weights(self):
        """
        Get current global model weights.

        Returns:
            State dict of global model
        """
        return copy.deepcopy(self.global_model.state_dict())

    # =========================================================================
    # AGGREGATION METHODS
    # =========================================================================

    def aggregate_weights(self, client_results):
        """
        Aggregate client weights using FedAvg algorithm.

        Uses Azure or local aggregation based on use_azure flag.

        Args:
            client_results: List of dicts with 'weights' and 'n_samples' from each client

        Returns:
            Aggregated weights (state dict)
        """
        if self.use_azure:
            return self._aggregate_weights_azure(client_results)
        else:
            return self._aggregate_weights_local(client_results)

    def _aggregate_weights_local(self, client_results):
        """Local FedAvg aggregation."""
        print("\n[FL Server] Aggregating weights (Local FedAvg)...")

        # Calculate total samples
        total_samples = sum(result['n_samples'] for result in client_results)

        print(f"  Total samples: {total_samples:,}")

        # Collect weights for analysis
        weights_info = []
        for i, result in enumerate(client_results):
            weight = result['n_samples'] / total_samples
            weights_info.append({
                'lab': i + 1,
                'samples': result['n_samples'],
                'weight': weight
            })
            print(f"    Lab {i+1}: {result['n_samples']:,} samples ({weight:.1%} weight)")

        # Analyze weight distribution for bias explanation
        max_weight = max(w['weight'] for w in weights_info)
        min_weight = min(w['weight'] for w in weights_info)
        max_lab = [w['lab'] for w in weights_info if w['weight'] == max_weight][0]
        min_lab = [w['lab'] for w in weights_info if w['weight'] == min_weight][0]

        print(f"\n  [Weight Impact on Global Model]")
        print(f"  " + "-"*65)
        print(f"  FedAvg Formula: w_global = Sum(n_k / n_total) * w_k")
        print(f"  " + "-"*65)
        print(f"  - Lab {max_lab} has highest influence ({max_weight:.1%}) - contributes most to global model")
        print(f"  - Lab {min_lab} has lowest influence ({min_weight:.1%}) - contributes least to global model")
        print(f"  " + "-"*65)
        print(f"  [Bias Analysis]")
        print(f"  - Labs with MORE data have MORE influence on global model weights")
        print(f"  - Labs with LESS data still contribute but with proportionally smaller effect")
        print(f"  - This prevents small/noisy labs from destabilizing the global model")
        print(f"  - Low-weight labs benefit from knowledge learned by high-weight labs")
        print(f"  " + "-"*65)

        # Initialize aggregated weights
        aggregated_weights = {}

        # Get first client's weight keys
        first_weights = client_results[0]['weights']

        for key in first_weights.keys():
            # Weighted sum of weights from all clients
            weighted_sum = torch.zeros_like(first_weights[key], dtype=torch.float32)

            for result in client_results:
                weight = result['n_samples'] / total_samples
                weighted_sum += weight * result['weights'][key].float()

            aggregated_weights[key] = weighted_sum

        # Update global model
        self.global_model.load_state_dict(aggregated_weights)

        print(f"  [OK] Global model updated with FedAvg weights")

        return aggregated_weights

    def _aggregate_weights_azure(self, client_results):
        """
        Azure FedAvg aggregation - sends ALL weights in ONE request.

        Simple stateless design:
        1. Collect all lab weights
        2. Send to Azure in single request
        3. Azure aggregates and returns global weights
        4. No state management needed!
        """
        print("\n[FL Server] Aggregating weights via Azure...")

        # Calculate total samples for logging
        total_samples = sum(result['n_samples'] for result in client_results)
        print(f"  Total samples: {total_samples:,}")

        # Prepare all weights for single request
        all_weights = {}
        for i, result in enumerate(client_results):
            lab_id = str(i + 1)
            weight = result['n_samples'] / total_samples
            print(f"    Lab {lab_id}: {result['n_samples']:,} samples ({weight:.1%} weight)")

            all_weights[lab_id] = {
                'weights': self._encode_weights_to_base64(result['weights']),
                'n_samples': result['n_samples']
            }

        # Send ALL weights to Azure in ONE request
        print("\n  Sending all weights to Azure for FedAvg...")
        try:
            resp = requests.post(
                f"{self.azure_url}?action=fedavg",
                json={'weights': all_weights},
                timeout=120
            )
            result = resp.json()

            if result.get('success'):
                print(f"  -> Azure FedAvg complete!")
                print(f"  -> Clients aggregated: {result.get('clients_aggregated')}")
                print(f"  -> Total samples: {result.get('total_samples')}")

                # Decode global weights from Azure response
                global_weights_b64 = result.get('global_weights')
                aggregated_weights = self._decode_weights_from_base64(global_weights_b64)

                # Update global model
                self.global_model.load_state_dict(aggregated_weights)
                print(f"  [OK] Global model updated with Azure-aggregated weights")
                return aggregated_weights
            else:
                print(f"  -> Azure FedAvg failed: {result.get('error')}")
                print("  -> Falling back to local...")
                return self._aggregate_weights_local(client_results)

        except Exception as e:
            print(f"  -> Azure error: {e}")
            print("  -> Falling back to local...")
            return self._aggregate_weights_local(client_results)

    # =========================================================================
    # AZURE HELPER METHODS
    # =========================================================================

    def _encode_weights_to_base64(self, state_dict):
        """Convert PyTorch state dict to base64 string for sending to Azure."""
        weights_np = {k: v.cpu().numpy() for k, v in state_dict.items()}
        buffer = io.BytesIO()
        np.savez_compressed(buffer, **weights_np)
        return base64.b64encode(buffer.getvalue()).decode('utf-8')

    def _decode_weights_from_base64(self, weights_b64):
        """Convert base64 string from Azure back to state dict."""
        buffer = io.BytesIO(base64.b64decode(weights_b64))
        data = np.load(buffer, allow_pickle=True)
        weights_np = {key: data[key] for key in data.files}
        return {k: torch.from_numpy(v) for k, v in weights_np.items()}

    def _reset_azure_server(self):
        """Reset Azure FL server state."""
        try:
            resp = requests.get(f"{self.azure_url}?action=reset", timeout=30)
            result = resp.json()
            print(f"  Server reset: {result.get('message', 'OK')}")
            return result
        except Exception as e:
            print(f"  WARNING: Could not reset server: {e}")
            return None

    def _submit_to_azure(self, lab_id, weights, n_samples, metrics):
        """Submit weights from one lab to Azure server."""
        weights_b64 = self._encode_weights_to_base64(weights)

        payload = {
            "lab_id": lab_id,
            "weights": weights_b64,
            "n_samples": n_samples,
            "metrics": {
                "val_r2": metrics.get('val_r2', 0),
                "val_mae": metrics.get('val_mae', 0),
                "val_rmse": metrics.get('val_rmse', 0)
            }
        }

        try:
            resp = requests.post(
                f"{self.azure_url}?action=submit_weights",
                json=payload,
                timeout=60
            )
            return resp.json()
        except Exception as e:
            print(f"    ERROR submitting to Azure: {e}")
            return None

    def _get_azure_status(self):
        """Get Azure Durable Functions orchestrator status."""
        try:
            resp = requests.get(
                f"{self.azure_url}?action=status",
                timeout=30
            )
            return resp.json()
        except Exception as e:
            print(f"    ERROR getting status: {e}")
            return None

    def _get_global_weights_from_azure(self):
        """Get aggregated global weights from Azure server."""
        try:
            resp = requests.get(
                f"{self.azure_url}?action=get_global",
                timeout=60
            )
            result = resp.json()

            if result.get('success') and result.get('weights'):
                return self._decode_weights_from_base64(result['weights'])
            return None
        except Exception as e:
            print(f"    ERROR getting global weights: {e}")
            return None

    # =========================================================================
    # EVALUATION METHODS
    # =========================================================================

    def evaluate_global(self, data_type='val'):
        """
        Evaluate global model on combined data.

        Args:
            data_type: 'val' or 'test'

        Returns:
            dict with R2, MAE, RMSE metrics
        """
        if data_type == 'val':
            loader = self.val_loader
        else:
            loader = self.test_loader

        if loader is None:
            return {'r2': 0.0, 'mae': 1.0, 'rmse': 1.0, 'loss': 1.0}

        self.global_model.eval()
        all_preds = []
        all_targets = []
        all_losses = []

        with torch.no_grad():
            for universal_feat, targets, node_ids_batch in loader:
                universal_feat = universal_feat.to(self.device)
                targets = targets.to(self.device)
                node_ids_batch = node_ids_batch.to(self.device)

                predictions = self.global_model(universal_feat, node_ids_batch, self.edge_index)

                loss = self.criterion(predictions, targets)
                all_losses.append(loss.item())

                all_preds.append(predictions.cpu().numpy())
                all_targets.append(targets.cpu().numpy())

        all_preds = np.concatenate(all_preds)
        all_targets = np.concatenate(all_targets)

        r2 = r2_score(all_targets, all_preds)
        mae = mean_absolute_error(all_targets, all_preds)
        rmse = np.sqrt(mean_squared_error(all_targets, all_preds))
        avg_loss = np.mean(all_losses)

        return {'r2': r2, 'mae': mae, 'rmse': rmse, 'loss': avg_loss}

    def record_round(self, round_num, val_metrics, per_lab_r2=None):
        """Record metrics for this round."""
        self.history['round'].append(round_num)
        self.history['global_val_loss'].append(val_metrics['loss'])
        self.history['global_val_r2'].append(val_metrics['r2'])
        self.history['global_val_mae'].append(val_metrics['mae'])
        self.history['global_val_rmse'].append(val_metrics['rmse'])
        self.history['per_lab_r2'].append(per_lab_r2 or {})

    def save_model(self, filepath=None):
        """Save global model."""
        if filepath is None:
            filepath = self.global_dir / 'best_fl_model.pt'

        val_metrics = self.evaluate_global('val')

        torch.save({
            'model_state_dict': self.global_model.state_dict(),
            'val_loss': val_metrics['loss'],
            'val_r2': val_metrics['r2'],
            'val_mae': val_metrics['mae'],
            'val_rmse': val_metrics['rmse'],
            'training_type': 'federated_learning',
            'aggregation_mode': 'azure' if self.use_azure else 'local',
            'ontology_source': 'LHO_GraphBuilder_Extension.ttl',
        }, filepath)

    def save_history(self, filepath=None):
        """Save training history."""
        if filepath is None:
            filepath = self.global_dir / 'fl_training_history.pkl'

        with open(filepath, 'wb') as f:
            pickle.dump(self.history, f)


# =============================================================================
# TEST
# =============================================================================

if __name__ == "__main__":
    print("="*80)
    print("FL SERVER TEST")
    print("="*80)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load graph structure
    base_dir = Path(__file__).parent
    graph_data = torch.load(base_dir / 'fl_outputs' / 'global' / 'graph_structure.pt')
    edge_index = graph_data['edge_index']
    node_to_id = graph_data['node_to_id']
    num_nodes = graph_data['num_nodes']

    print(f"\nGraph: {num_nodes} nodes, {edge_index.shape[1]} edges")

    # Test local server
    print("\n--- Testing LOCAL aggregation ---")
    server_local = FLServer(device, edge_index, node_to_id, num_nodes, use_azure=False)

    val_metrics = server_local.evaluate_global('val')
    print(f"  Val R2: {val_metrics['r2']:.4f}")

    # Test Azure connection
    print("\n--- Testing AZURE connection ---")
    try:
        resp = requests.get(f"{AZURE_FL_SERVER_URL}?action=status", timeout=10)
        status = resp.json()
        print(f"  Azure Status: Connected")
        print(f"  Current round: {status.get('current_round', 0)}")
    except Exception as e:
        print(f"  Azure Status: Not available ({e})")

    print("\n[OK] FL Server test successful!")
    print("="*80)
