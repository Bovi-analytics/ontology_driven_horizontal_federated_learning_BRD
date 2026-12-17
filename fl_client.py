"""
fl_client.py - FL Client for Local Training (Based on train.py)

This module handles local training at each lab in the federated learning setup.
The training logic is the same as in centralized/train.py, except:
1. Trains on local lab data only
2. Receives global weights from server
3. Returns updated weights after local training

This version uses the ontology-driven graph structure from graph_builder.py
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import pickle
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import copy
import os

from model import HybridGCNGRU

# Set random seeds for reproducibility (SEED environment variable, default 42)
SEED = int(os.environ.get('SEED', '42'))
torch.manual_seed(SEED)
np.random.seed(SEED)

# Train with the GCN (USE_GRAPH=1, default) or without it (USE_GRAPH=0)
USE_GRAPH = os.environ.get('USE_GRAPH', '1') != '0'


class HybridDataset(Dataset):
    """Dataset for the hybrid GCN-GRU model (as in centralized/train.py)."""

    def __init__(self, X, y, node_ids):
        """
        Args:
            X: Universal features (N, 39)
            y: Targets (N,)
            node_ids: Node IDs for GCN lookup (N,)
        """
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y).unsqueeze(1)  # (N, 1)
        self.node_ids = torch.LongTensor(node_ids)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx], self.node_ids[idx]


class FLClient:
    """
    Federated Learning Client for local training at each lab.

    Training settings are the same as in centralized/train.py:
    - Adam optimizer, lr=0.001
    - Huber loss (more robust to outliers than MSE)
    - Batch size: 32
    """

    def __init__(self, lab_id, device, edge_index, node_to_id, num_nodes,
                 batch_size=32, learning_rate=0.001, feature_dim=None,
                 output_dir=None):  # override where lab data is read from
        """
        Initialize FL Client for a specific lab.

        Args:
            lab_id: Lab ID (1-6)
            device: torch device (cuda or cpu)
            edge_index: Graph edge index (shared across all labs)
            node_to_id: Node to ID mapping (shared across all labs)
            num_nodes: Number of graph nodes
            batch_size: Training batch size
            learning_rate: Learning rate for optimizer
            feature_dim: Feature dimension (auto-detected if None)
            output_dir: Override path to this lab's feature directory. Defaults to
                        fl_outputs/lab{lab_id} relative to this file.
        """
        self.lab_id = lab_id
        self.device = device
        self.edge_index = edge_index.to(device)
        self.node_to_id = node_to_id
        self.num_nodes = num_nodes
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.feature_dim = feature_dim

        # Paths
        self.base_dir = Path(__file__).parent
        # Use the provided directory, or the default fl_outputs/lab{lab_id}.
        self.lab_dir = Path(output_dir) if output_dir else self.base_dir / 'fl_outputs' / f'lab{lab_id}'

        # Load data
        self._load_data()

        # Initialize model (will be updated with global weights)
        # Feature dimension is auto-detected from data
        self.model = HybridGCNGRU(
            num_nodes=num_nodes,
            gcn_embed_dim=16,
            gru_units=64,
            dropout=0.5,
            universal_dim=feature_dim,  # Pass auto-detected dimension
            use_graph=USE_GRAPH,
        ).to(device)

        # Loss and optimizer
        # Huber loss: less sensitive to outliers in the positive sample rate
        # delta=0.1 means errors < 0.1 use MSE, errors > 0.1 use MAE-like penalty
        self.criterion = nn.HuberLoss(delta=0.1)
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)

    def _load_data(self):
        """Load this laboratory's features, targets and metadata."""
        print(f"\n  [Lab {self.lab_id}] Loading data...")

        # Load features and targets
        X_train = np.load(self.lab_dir / 'X_train.npy')
        X_val = np.load(self.lab_dir / 'X_val.npy')
        y_train = np.load(self.lab_dir / 'y_train.npy')
        y_val = np.load(self.lab_dir / 'y_val.npy')

        # Load metadata
        meta_train = pd.read_csv(self.lab_dir / 'meta_train.csv')
        meta_val = pd.read_csv(self.lab_dir / 'meta_val.csv')

        print(f"  [Lab {self.lab_id}] Train: {len(X_train):,} samples")
        print(f"  [Lab {self.lab_id}] Val:   {len(X_val):,} samples")

        # Map samples to graph node IDs
        node_ids_train = self._map_to_node_ids(meta_train)
        node_ids_val = self._map_to_node_ids(meta_val)

        # Create datasets
        self.train_dataset = HybridDataset(X_train, y_train, node_ids_train)
        self.val_dataset = HybridDataset(X_val, y_val, node_ids_val)

        # Create dataloaders
        self.train_loader = DataLoader(
            self.train_dataset, batch_size=self.batch_size, shuffle=True
        )
        self.val_loader = DataLoader(
            self.val_dataset, batch_size=self.batch_size, shuffle=False
        )

        self.n_train = len(X_train)
        self.n_val = len(X_val)

    def _map_to_node_ids(self, metadata):
        """Map (Country, Pathogen) pairs to graph node IDs."""
        node_ids = []
        for _, row in metadata.iterrows():
            country = row['Country']
            pathogen = row['Pathogen']
            node_key = (country, pathogen)

            if node_key in self.node_to_id:
                node_ids.append(self.node_to_id[node_key])
            else:
                # Shouldn't happen, but handle gracefully
                print(f"  WARNING: Node not found: {node_key}, using node 0")
                node_ids.append(0)

        return np.array(node_ids)

    def set_weights(self, global_weights):
        """
        Set model weights from global model.

        Args:
            global_weights: State dict from global model
        """
        self.model.load_state_dict(global_weights)
        # Reset optimizer after loading new weights
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)

    def get_weights(self):
        """Model weights (E0, W_gcn, GRU) for the FL server."""
        return copy.deepcopy(self.model.state_dict())

    def train_local(self, local_epochs, verbose=True, patience=None):
        """
        Train the model locally for the given number of epochs.

        Args:
            local_epochs: Number of local training epochs (upper bound; never exceeded)
            verbose: Print progress
            patience: If set, enables per-lab local early stopping. Training stops
                      before reaching local_epochs if local validation loss does not
                      improve for `patience` consecutive epochs, and the best-val-loss
                      weights (not necessarily the final epoch's) are kept. If None
                      (default), behavior is unchanged: always runs the full local_epochs.

        Returns:
            dict with updated weights, sample count, and metrics
        """
        if verbose:
            print(f"\n  [Lab {self.lab_id}] Training for up to {local_epochs} local epochs"
                  f"{f' (early stopping patience={patience})' if patience else ''}...")

        self.model.train()

        best_val_loss = float('inf')
        best_weights = None
        epochs_no_improve = 0
        epochs_run = 0

        for epoch in range(local_epochs):
            train_losses = []

            for universal_feat, targets, node_ids_batch in self.train_loader:
                # Move to device
                universal_feat = universal_feat.to(self.device)
                targets = targets.to(self.device)
                node_ids_batch = node_ids_batch.to(self.device)

                # Forward pass
                self.optimizer.zero_grad()
                predictions = self.model(universal_feat, node_ids_batch, self.edge_index)

                # Compute loss
                loss = self.criterion(predictions, targets)

                # Backward pass
                loss.backward()
                self.optimizer.step()

                train_losses.append(loss.item())

            avg_train_loss = np.mean(train_losses)
            epochs_run = epoch + 1

            if verbose:
                print(f"    [Lab {self.lab_id}] Epoch {epoch+1}/{local_epochs}: "
                      f"Train Loss: {avg_train_loss:.6f}")

            if patience is not None:
                val_loss = self._val_loss()
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_weights = self.get_weights()
                    epochs_no_improve = 0
                else:
                    epochs_no_improve += 1
                    if epochs_no_improve >= patience:
                        if verbose:
                            print(f"    [Lab {self.lab_id}] Early stopping at epoch "
                                  f"{epoch+1} (no local val-loss improvement for "
                                  f"{patience} epochs; best val_loss={best_val_loss:.6f})")
                        self.model.train()
                        break
                self.model.train()

        if patience is not None and best_weights is not None:
            self.set_weights(best_weights)

        # Evaluate on local validation set (using the returned/kept weights)
        val_metrics = self.evaluate()

        if verbose:
            print(f"    [Lab {self.lab_id}] Local Val R2: {val_metrics['r2']:.4f}, "
                  f"MAE: {val_metrics['mae']*100:.2f}%")

        return {
            'weights': self.get_weights(),
            'n_samples': self.n_train,
            'train_loss': avg_train_loss,
            'val_r2': val_metrics['r2'],
            'val_mae': val_metrics['mae'],
            'val_rmse': val_metrics['rmse'],
            'epochs_run': epochs_run
        }

    def _val_loss(self):
        """Local validation loss (same criterion as training), used only for early stopping."""
        self.model.eval()
        losses = []
        with torch.no_grad():
            for universal_feat, targets, node_ids_batch in self.val_loader:
                universal_feat = universal_feat.to(self.device)
                targets = targets.to(self.device)
                node_ids_batch = node_ids_batch.to(self.device)
                predictions = self.model(universal_feat, node_ids_batch, self.edge_index)
                loss = self.criterion(predictions, targets)
                losses.append(loss.item())
        return float(np.mean(losses)) if losses else float('inf')

    def evaluate(self):
        """
        Evaluate the model on the local validation set.

        Returns:
            dict with R2, MAE, RMSE metrics
        """
        self.model.eval()
        all_preds = []
        all_targets = []

        with torch.no_grad():
            for universal_feat, targets, node_ids_batch in self.val_loader:
                universal_feat = universal_feat.to(self.device)
                targets = targets.to(self.device)
                node_ids_batch = node_ids_batch.to(self.device)

                predictions = self.model(universal_feat, node_ids_batch, self.edge_index)

                all_preds.append(predictions.cpu().numpy())
                all_targets.append(targets.cpu().numpy())

        if len(all_preds) == 0:
            return {'r2': 0.0, 'mae': 1.0, 'rmse': 1.0}

        all_preds = np.concatenate(all_preds)
        all_targets = np.concatenate(all_targets)

        r2 = r2_score(all_targets, all_preds)
        mae = mean_absolute_error(all_targets, all_preds)
        rmse = np.sqrt(mean_squared_error(all_targets, all_preds))

        return {'r2': r2, 'mae': mae, 'rmse': rmse}


def create_clients(device, edge_index, node_to_id, num_nodes, lab_ids=None,
                   feature_dim=None,
                   output_dir_base=None):  # root dir that contains lab{N} subdirectories
    """
    Create FL clients for specified labs.

    Args:
        device: torch device
        edge_index: Graph edge index
        node_to_id: Node to ID mapping
        num_nodes: Number of graph nodes
        lab_ids: List of lab IDs to create clients for (default: all 6)
        feature_dim: Feature dimension (auto-detected if None)
        output_dir_base: Base directory containing lab{N} subdirectories. Defaults to
                         fl_outputs/ relative to this file.

    Returns:
        dict of {lab_id: FLClient}
    """
    if lab_ids is None:
        lab_ids = list(range(1, 7))

    # Resolve the base directory once; per-lab dirs are base/lab{N}.
    base = Path(output_dir_base) if output_dir_base else Path(__file__).parent / 'fl_outputs'

    clients = {}
    for lab_id in lab_ids:
        lab_dir = base / f'lab{lab_id}'

        # Check if lab has data
        if not (lab_dir / 'X_train.npy').exists():
            print(f"  WARNING: Lab {lab_id} has no data, skipping...")
            continue

        # Check if lab has enough samples
        X_train = np.load(lab_dir / 'X_train.npy')
        if len(X_train) < 10:  # Minimum samples threshold
            print(f"  WARNING: Lab {lab_id} has only {len(X_train)} samples, skipping...")
            continue

        clients[lab_id] = FLClient(
            lab_id=lab_id,
            device=device,
            edge_index=edge_index,
            node_to_id=node_to_id,
            num_nodes=num_nodes,
            feature_dim=feature_dim,
            output_dir=lab_dir,  # pass the resolved per-lab path through to FLClient
        )

    return clients


if __name__ == "__main__":
    # Test client creation
    print("="*80)
    print("FL CLIENT TEST")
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

    # Create clients
    clients = create_clients(device, edge_index, node_to_id, num_nodes)

    print(f"\nCreated {len(clients)} clients:")
    for lab_id, client in clients.items():
        print(f"  Lab {lab_id}: {client.n_train} train, {client.n_val} val samples")

    # Test local training
    if clients:
        lab_id = list(clients.keys())[0]
        print(f"\nTesting local training on Lab {lab_id}...")
        result = clients[lab_id].train_local(local_epochs=1, verbose=True)
        print(f"Result: {result['n_samples']} samples, Val R2: {result['val_r2']:.4f}")

    print("\n[OK] FL Client test successful!")
    print("="*80)
