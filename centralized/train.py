"""
train.py - Training Pipeline for Hybrid GCN+GRU Model (LHO Ontology Version)

This version uses the ontology-driven graph structure from graph_builder.py
Graph edges are derived from LHO ontology via SPARQL queries:
- LHO:hasGeographicNeighbor → Geographic adjacency edges
- LHO:causesDisease → Pathogen similarity edges

Hyperparameters:
- Adam optimizer, lr=0.001
- Batch size: 32
- Max epochs: 150
- Early stopping: patience=20
"""

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import pickle
import logging
from tqdm import tqdm
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt

from model import HybridGCNGRU

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Set random seeds for reproducibility (SEED environment variable, default 42)
SEED = int(os.environ.get('SEED', '42'))
torch.manual_seed(SEED)
np.random.seed(SEED)

# Train with the GCN (USE_GRAPH=1, default) or without it (USE_GRAPH=0)
USE_GRAPH = os.environ.get('USE_GRAPH', '1') != '0'

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

BASE_DIR = Path(__file__).parent
OUTPUT_DIR = BASE_DIR / 'outputs'

print("="*80)
print("HYBRID GCN+GRU TRAINING PIPELINE (LHO Ontology Version)")
print("="*80)

# ============================================================================
# Step 1: Load Features and Graph Structure
# ============================================================================

print("\n[Step 1] Loading features and ontology-driven graph structure...")

# Load 40D Universal features (NO lag features)
X_train = np.load(OUTPUT_DIR / 'X_train_universal.npy')
X_val = np.load(OUTPUT_DIR / 'X_val_universal.npy')
X_test = np.load(OUTPUT_DIR / 'X_test_universal.npy')

y_train = np.load(OUTPUT_DIR / 'y_train_universal.npy')
y_val = np.load(OUTPUT_DIR / 'y_val_universal.npy')
y_test = np.load(OUTPUT_DIR / 'y_test_universal.npy')

# Load metadata (contains Country, Pathogen for each sample)
meta_train = pd.read_csv(OUTPUT_DIR / 'meta_train_universal.csv')
meta_val = pd.read_csv(OUTPUT_DIR / 'meta_val_universal.csv')
meta_test = pd.read_csv(OUTPUT_DIR / 'meta_test_universal.csv')

print(f"  Train: {len(X_train):,} samples")
print(f"  Val:   {len(X_val):,} samples")
print(f"  Test:  {len(X_test):,} samples")
print(f"  Feature dimension: {X_train.shape[1]}D (12 lookback + 2 seasonal + 25 categorical, NO lag features)")

# Load ontology-driven graph structure
graph_data = torch.load(OUTPUT_DIR / 'graph_structure.pt')
edge_index = graph_data['edge_index'].to(device)
node_to_id = graph_data['node_to_id']
num_nodes = graph_data['num_nodes']

print(f"\n  Ontology-driven graph structure:")
print(f"    Nodes: {num_nodes}")
print(f"    Edges: {edge_index.shape[1]}")
print(f"    Source: {graph_data.get('ontology_source', 'LHO_GraphBuilder_Extension.ttl')}")

# Print ontology-derived relationships
if 'pathogen_groups' in graph_data:
    print(f"\n  Pathogen groups (from LHO:causesDisease):")
    for disease_type, pathogens in graph_data['pathogen_groups'].items():
        print(f"    {disease_type}: {pathogens}")

if 'geographic_neighbors' in graph_data:
    print(f"\n  Geographic neighbors (from LHO:hasGeographicNeighbor):")
    for country, neighbors in graph_data['geographic_neighbors'].items():
        status = neighbors if neighbors else "No land borders"
        print(f"    {country}: {status}")

# ============================================================================
# Step 2: Map Samples to Graph Nodes
# ============================================================================

print("\n[Step 2] Mapping samples to graph nodes...")

def map_to_node_ids(metadata, node_to_id):
    """
    Map (Country, Pathogen) pairs to node IDs

    Args:
        metadata: DataFrame with Country and Pathogen columns
        node_to_id: Dictionary mapping (Country, Pathogen) -> node_id

    Returns:
        node_ids: Array of node IDs
    """
    node_ids = []
    for _, row in metadata.iterrows():
        country = row['Country']
        pathogen = row['Pathogen']
        node_key = (country, pathogen)

        if node_key in node_to_id:
            node_ids.append(node_to_id[node_key])
        else:
            # Shouldn't happen, but handle gracefully
            print(f"  WARNING: Node not found: {node_key}, using node 0")
            node_ids.append(0)

    return np.array(node_ids)

node_ids_train = map_to_node_ids(meta_train, node_to_id)
node_ids_val = map_to_node_ids(meta_val, node_to_id)
node_ids_test = map_to_node_ids(meta_test, node_to_id)

print(f"  Train node IDs: {len(node_ids_train):,} samples")
print(f"  Val node IDs:   {len(node_ids_val):,} samples")
print(f"  Test node IDs:  {len(node_ids_test):,} samples")

# ============================================================================
# Step 3: Create PyTorch Dataset and DataLoaders
# ============================================================================

print("\n[Step 3] Creating PyTorch datasets...")

class HybridDataset(Dataset):
    """Dataset for Hybrid GCN+GRU model."""

    def __init__(self, X, y, node_ids):
        """
        Args:
            X: Universal features (N, 39) - NO lag features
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

# Create datasets
train_dataset = HybridDataset(X_train, y_train, node_ids_train)
val_dataset = HybridDataset(X_val, y_val, node_ids_val)
test_dataset = HybridDataset(X_test, y_test, node_ids_test)

# Create dataloaders (batch_size=32)
batch_size = 32
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

print(f"  Train batches: {len(train_loader)}")
print(f"  Val batches:   {len(val_loader)}")
print(f"  Test batches:  {len(test_loader)}")

# ============================================================================
# Step 4: Initialize Model and Training Components
# ============================================================================

print("\n[Step 4] Initializing model and training components...")

# Create model
model = HybridGCNGRU(
    num_nodes=num_nodes,
    gcn_embed_dim=16,
    gru_units=64,
    dropout=0.5,
    use_graph=USE_GRAPH
).to(device)
print(f"  GCN: {'on' if USE_GRAPH else 'off'}")

# Count parameters
param_counts = model.count_parameters()
print(f"\n  Model parameters:")
print(f"    GCN:   {param_counts['gcn_params']:,}")
print(f"    GRU:   {param_counts['gru_params']:,}")
print(f"    Total: {param_counts['total_params']:,}")

# Loss and optimizer
# HuberLoss(delta=0.1) to match the federated client (fl_client.py) exactly:
# errors < 0.1 use MSE, errors > 0.1 use MAE-like penalty
criterion = nn.HuberLoss(delta=0.1)
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Early stopping
best_val_loss = float('inf')
best_r2 = -float('inf')
patience = 20
patience_counter = 0
best_epoch = 0

# Training history
history = {
    'train_loss': [],
    'val_loss': [],
    'val_r2': [],
    'val_mae': [],
    'val_rmse': []
}

# ============================================================================
# Step 5: Training Loop
# ============================================================================

logger.info(f"\n[Step 5] Training configuration:")
logger.info(f"  Optimizer: Adam (lr=0.001, weight_decay=0.0)")
logger.info(f"  Loss: HuberLoss(delta=0.1)")
logger.info(f"  Batch size: 32")
logger.info(f"  Max epochs: 150")
logger.info(f"  Early stopping patience: {patience}")
logger.info(f"  Device: {device}\n")

print("Training model with ontology-driven graph...")
print(f"  Graph edges derived from LHO ontology")
print()

num_epochs = 150  # Max epochs, will likely stop early

for epoch in range(num_epochs):
    # -------------------------
    # Training Phase
    # -------------------------
    model.train()
    train_losses = []

    for universal_feat, targets, node_ids_batch in train_loader:
        # Move to device
        universal_feat = universal_feat.to(device)
        targets = targets.to(device)
        node_ids_batch = node_ids_batch.to(device)

        # Forward pass
        optimizer.zero_grad()
        predictions = model(universal_feat, node_ids_batch, edge_index)

        # Compute loss
        loss = criterion(predictions, targets)

        # Backward pass
        loss.backward()
        optimizer.step()

        train_losses.append(loss.item())

    avg_train_loss = np.mean(train_losses)

    # -------------------------
    # Validation Phase
    # -------------------------
    model.eval()
    val_losses = []
    all_val_preds = []
    all_val_targets = []

    with torch.no_grad():
        for universal_feat, targets, node_ids_batch in val_loader:
            # Move to device
            universal_feat = universal_feat.to(device)
            targets = targets.to(device)
            node_ids_batch = node_ids_batch.to(device)

            # Forward pass
            predictions = model(universal_feat, node_ids_batch, edge_index)

            # Compute loss
            loss = criterion(predictions, targets)
            val_losses.append(loss.item())

            # Collect predictions
            all_val_preds.append(predictions.cpu().numpy())
            all_val_targets.append(targets.cpu().numpy())

    avg_val_loss = np.mean(val_losses)

    # Compute validation metrics
    all_val_preds = np.concatenate(all_val_preds)
    all_val_targets = np.concatenate(all_val_targets)

    val_r2 = r2_score(all_val_targets, all_val_preds)
    val_mae = mean_absolute_error(all_val_targets, all_val_preds)
    val_rmse = np.sqrt(mean_squared_error(all_val_targets, all_val_preds))

    # Save history
    history['train_loss'].append(avg_train_loss)
    history['val_loss'].append(avg_val_loss)
    history['val_r2'].append(val_r2)
    history['val_mae'].append(val_mae)
    history['val_rmse'].append(val_rmse)

    # Print progress every epoch
    print(f"Epoch {epoch+1:3d}/{num_epochs}: "
              f"Train Loss: {avg_train_loss:.6f}, "
              f"Val Loss: {avg_val_loss:.6f}, "
              f"Val R2: {val_r2:.4f}, "
              f"Val MAE: {val_mae*100:.2f}%, "
              f"Val RMSE: {val_rmse*100:.2f}%")

    # Early stopping (based on R^2 improvement)
    if val_r2 > best_r2:
        best_r2 = val_r2
        best_val_loss = avg_val_loss
        best_epoch = epoch + 1
        patience_counter = 0

        # Save best model
        torch.save({
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_loss': avg_val_loss,
            'val_r2': val_r2,
            'val_mae': val_mae,
            'val_rmse': val_rmse,
            'ontology_source': graph_data.get('ontology_source', 'LHO_GraphBuilder_Extension.ttl')
        }, OUTPUT_DIR / 'best_model_gru.pt')

    else:
        patience_counter += 1
        if patience_counter >= patience:
            print(f"\nEarly stopping at epoch {epoch+1}")
            print(f"Best R^2: {best_r2:.4f} at epoch {best_epoch}")
            break

print("\n[OK] Training complete!")
print(f"  Best validation R^2: {best_r2:.4f} at epoch {best_epoch}")
print(f"  Best validation loss: {best_val_loss:.6f}")

# ============================================================================
# Step 6: Evaluate on Test Set
# ============================================================================

print("\n[Step 6] Evaluating on test set...")

# Load best model
checkpoint = torch.load(OUTPUT_DIR / 'best_model_gru.pt', weights_only=False)
model.load_state_dict(checkpoint['model_state_dict'])

model.eval()
all_test_preds = []
all_test_targets = []

with torch.no_grad():
    for universal_feat, targets, node_ids_batch in test_loader:
        # Move to device
        universal_feat = universal_feat.to(device)
        targets = targets.to(device)
        node_ids_batch = node_ids_batch.to(device)

        # Forward pass
        predictions = model(universal_feat, node_ids_batch, edge_index)

        # Collect predictions
        all_test_preds.append(predictions.cpu().numpy())
        all_test_targets.append(targets.cpu().numpy())

# Compute test metrics
all_test_preds = np.concatenate(all_test_preds)
all_test_targets = np.concatenate(all_test_targets)

test_r2 = r2_score(all_test_targets, all_test_preds)
test_mae = mean_absolute_error(all_test_targets, all_test_preds)
test_rmse = np.sqrt(mean_squared_error(all_test_targets, all_test_preds))

print(f"\n  Test Results:")
print(f"    R^2:  {test_r2:.4f}")
print(f"    MAE:  {test_mae*100:.2f}%")
print(f"    RMSE: {test_rmse*100:.2f}%")

# Save test predictions (include all metadata for plotting)
test_results = pd.DataFrame({
    'true_prevalence': all_test_targets.flatten(),
    'predicted_prevalence': all_test_preds.flatten(),
    'Country': meta_test['Country'].values,
    'Pathogen': meta_test['Pathogen'].values,
    'YearMonth': meta_test['YearMonth'].values,
    'Breed': meta_test['Breed'].values,
    'SampleType': meta_test['SampleType'].values,
    'DiagnosticTest': meta_test['DiagnosticTest'].values
})
test_results.to_csv(OUTPUT_DIR / 'test_predictions_gru.csv', index=False)
print(f"\n  [OK] Saved: {OUTPUT_DIR / 'test_predictions_gru.csv'}")

# ============================================================================
# Step 7: Plot Training History
# ============================================================================

print("\n[Step 7] Plotting training history...")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Plot 1: Loss curves
axes[0].plot(history['train_loss'], label='Train Loss', alpha=0.7)
axes[0].plot(history['val_loss'], label='Val Loss', alpha=0.7)
axes[0].axvline(x=best_epoch-1, color='red', linestyle='--', alpha=0.5, label=f'Best Epoch ({best_epoch})')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Huber Loss')
axes[0].set_title('Training and Validation Loss (LHO Ontology)')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Plot 2: R^2 curve
axes[1].plot(history['val_r2'], label='Val R^2', color='green', alpha=0.7)
axes[1].axvline(x=best_epoch-1, color='red', linestyle='--', alpha=0.5, label=f'Best Epoch ({best_epoch})')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('R^2 Score')
axes[1].set_title('Validation R^2 Score (Ontology-Driven Graph)')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'training_history_gru.png', dpi=150, bbox_inches='tight')
print(f"  [OK] Saved: {OUTPUT_DIR / 'training_history_gru.png'}")

# Save training history for plot_results.py
history_data = {
    'train_loss': history['train_loss'],
    'val_loss': history['val_loss'],
    'val_r2': history['val_r2'],
    'val_mae': history['val_mae'],
    'val_rmse': history['val_rmse'],
    'best_epoch': best_epoch,
    'best_val_r2': best_r2
}
with open(OUTPUT_DIR / 'training_history_data.pkl', 'wb') as f:
    pickle.dump(history_data, f)
print(f"  [OK] Saved: {OUTPUT_DIR / 'training_history_data.pkl'}")

# ============================================================================
# Step 8: Summary
# ============================================================================

print("\n" + "="*80)
print("TRAINING COMPLETE - LHO ONTOLOGY VERSION")
print("="*80)

print(f"\n[Model Results]")
print(f"  Validation R^2: {best_r2:.4f}")
print(f"  Test R^2:       {test_r2:.4f}")
print(f"  Test MAE:       {test_mae*100:.2f}%")
print(f"  Test RMSE:      {test_rmse*100:.2f}%")

print(f"\n[Ontology Integration]")
print(f"  Graph source: LHO_GraphBuilder_Extension.ttl")
print(f"  Pathogen groups: Derived from LHO:causesDisease")
print(f"  Geographic edges: Derived from LHO:hasGeographicNeighbor")

print(f"\n[Model Complexity]")
print(f"  GCN parameters: {param_counts['gcn_params']:,}")
print(f"  GRU parameters: {param_counts['gru_params']:,}")
print(f"  Total:          {param_counts['total_params']:,}")

print(f"\n[Key Benefits of Ontology-Driven Approach]")
print("  1. Semantic consistency - Pathogen groups validated by ontology")
print("  2. Easy maintenance - Change ontology, not Python code")
print("  3. Reusable - Same ontology for other tools")
print("  4. Standard - Uses standard URIs from LHO, AHOL, NCIT")

print(f"\n[Output Files]")
print(f"  Model: best_model_gru.pt")
print(f"  Predictions: test_predictions_gru.csv")
print(f"  Directory: {OUTPUT_DIR}")

print(f"\n[NEXT STEP] Run plot_results.py to create additional visualizations")
print("="*80)
