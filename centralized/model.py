"""
model.py - GCN+GRU Model Architecture (LHO Ontology Version)

Components:
1. LightweightGCN: 1 layer, 16D embeddings
2. HybridGRU: GRU-based temporal model

This model uses the ontology-driven graph structure from graph_builder.py
The graph relationships (pathogen groups, geographic neighbors) are derived
from LHO ontology via SPARQL queries.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


class LightweightGCN(nn.Module):
    """
    Lightweight GCN for spatial embeddings
    Uses graph structure derived from LHO ontology:
    - Geographic edges from LHO:hasGeographicNeighbor
    - Pathogen similarity edges from LHO:causesDisease
    """

    def __init__(self, num_nodes=28, embed_dim=16):
        """
        Args:
            num_nodes: Number of (Country, Pathogen) nodes (default: 28)
            embed_dim: Embedding dimension (default: 16)
        """
        super(LightweightGCN, self).__init__()

        self.num_nodes = num_nodes
        self.embed_dim = embed_dim

        # Learnable node embeddings
        self.node_embeddings = nn.Embedding(num_nodes, embed_dim)

        # Single GCN layer
        self.gcn = GCNConv(embed_dim, embed_dim)

        # Initialize embeddings
        nn.init.xavier_uniform_(self.node_embeddings.weight)

    def forward(self, edge_index):
        """
        Forward pass: Aggregate spatial information via GCN

        Args:
            edge_index: Edge list (2, num_edges) tensor
                       Edges derived from LHO ontology

        Returns:
            node_embeddings: (num_nodes, embed_dim) spatial embeddings
        """
        # Get all node embeddings
        x = self.node_embeddings.weight  # Shape: (num_nodes, embed_dim)

        # Apply GCN layer
        x = self.gcn(x, edge_index)
        x = F.relu(x)

        return x


class HybridGRU(nn.Module):
    """
    Hybrid GRU Model
    - Input: 40D Universal features + 16D GCN embeddings = 56D
    - Architecture: 2-layer GRU, 64 units, dropout 0.3
    """

    def __init__(self, input_dim=56, gru_units=64, dropout=0.3):
        """
        Args:
            input_dim: Input feature dimension (40D + 16D = 56D)
            gru_units: GRU hidden units (default: 64)
            dropout: Dropout rate (default 0.3; the training scripts use 0.5)
        """
        super(HybridGRU, self).__init__()

        self.input_dim = input_dim
        self.gru_units = gru_units

        # GRU layers (2 layers)
        self.gru1 = nn.GRU(input_dim, gru_units, batch_first=True)
        self.dropout1 = nn.Dropout(dropout)

        self.gru2 = nn.GRU(gru_units, gru_units, batch_first=True)
        self.dropout2 = nn.Dropout(dropout)

        # Dense layers
        self.fc1 = nn.Linear(gru_units, 32)
        self.dropout3 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(32, 1)

    def forward(self, x):
        """
        Forward pass: predict the positive sample rate with the GRU

        Args:
            x: Combined features (batch_size, 56) = [40D Universal + 16D GCN]

        Returns:
            predictions: (batch_size, 1) predicted positive sample rate
        """
        # Add sequence dimension
        x = x.unsqueeze(1)  # Shape: (batch_size, 1, 56)

        # GRU layers
        x, _ = self.gru1(x)  # Shape: (batch_size, 1, gru_units)
        x = self.dropout1(x)

        x, _ = self.gru2(x)  # Shape: (batch_size, 1, gru_units)
        x = self.dropout2(x)

        # Take last timestep
        x = x[:, -1, :]  # Shape: (batch_size, gru_units)

        # Dense layers
        x = F.relu(self.fc1(x))  # Shape: (batch_size, 32)
        x = self.dropout3(x)

        x = torch.sigmoid(self.fc2(x))  # Shape: (batch_size, 1)

        return x


class HybridGCNGRU(nn.Module):
    """
    Complete Hybrid GCN+GRU Model (LHO Ontology Version)

    Pipeline:
    1. GCN: Generate 16D spatial embeddings for all nodes
           Uses ontology-derived graph structure
    2. Concatenate: [40D Universal features] + [16D GCN embeddings] = 56D
    3. GRU: Predict positive sample rate from combined 56D features

    Graph edges are derived from LHO ontology:
    - LHO:hasGeographicNeighbor → Geographic adjacency edges
    - LHO:causesDisease → Pathogen similarity edges (same disease type)
    """

    def __init__(self, num_nodes=28, gcn_embed_dim=16, gru_units=64, dropout=0.3, universal_dim=None,
                 use_graph=True):
        """
        Args:
            num_nodes: Number of graph nodes (default: 28)
            gcn_embed_dim: GCN embedding dimension (default: 16)
            gru_units: GRU hidden units (default: 64)
            dropout: Dropout rate (default 0.3; the training scripts use 0.5)
            universal_dim: Feature dimension (auto-detected from data if None)
            use_graph: If False, skip the GCN entirely (ablation mode) - the GRU
                       is fed only the universal categorical/temporal features,
                       with no pathogen-pathogen or country-pathogen graph signal.
        """
        super(HybridGCNGRU, self).__init__()

        self.num_nodes = num_nodes
        self.gcn_embed_dim = gcn_embed_dim
        self.use_graph = use_graph
        # Universal features dimension (auto-detected or default)
        # Default = 12 lookback + 2 seasonal + 4 country + 7 pathogen + 3 test + 6 breed + 6 sample = 40D
        self.universal_dim = universal_dim if universal_dim is not None else 40

        # Component 1: Lightweight GCN - omitted in ablation mode
        self.gcn = LightweightGCN(num_nodes=num_nodes, embed_dim=gcn_embed_dim) if use_graph else None

        # Component 2: Hybrid GRU
        combined_dim = self.universal_dim + (gcn_embed_dim if use_graph else 0)  # 40 + 16 = 56
        self.gru = HybridGRU(input_dim=combined_dim, gru_units=gru_units, dropout=dropout)

    def forward(self, universal_features, node_ids, edge_index):
        """
        Forward pass: GCN embeddings + GRU prediction

        Args:
            universal_features: (batch_size, 40) Universal features
            node_ids: (batch_size,) Node IDs for GCN lookup (unused if use_graph=False)
            edge_index: (2, num_edges) Graph edge list (unused if use_graph=False)

        Returns:
            predictions: (batch_size, 1) Positive sample rate predictions
        """
        if not self.use_graph:
            # Ablation mode: no graph relationships at all, just the flat
            # categorical/temporal features straight into the GRU.
            return self.gru(universal_features)

        # Step 1: Generate GCN embeddings for ALL nodes
        all_gcn_embeddings = self.gcn(edge_index)  # Shape: (num_nodes, gcn_embed_dim)

        # Step 2: Select GCN embeddings for current batch
        gcn_embeddings = all_gcn_embeddings[node_ids]  # Shape: (batch_size, gcn_embed_dim)

        # Step 3: Concatenate Universal features + GCN embeddings
        combined_features = torch.cat([universal_features, gcn_embeddings], dim=1)
        # Shape: (batch_size, 40 + 16) = (batch_size, 56)

        # Step 4: GRU prediction
        predictions = self.gru(combined_features)  # Shape: (batch_size, 1)

        return predictions

    def count_parameters(self):
        """Count total trainable parameters."""
        gcn_params = sum(p.numel() for p in self.gcn.parameters() if p.requires_grad) if self.gcn is not None else 0
        gru_params = sum(p.numel() for p in self.gru.parameters() if p.requires_grad)
        total_params = gcn_params + gru_params

        return {
            'gcn_params': gcn_params,
            'gru_params': gru_params,
            'total_params': total_params
        }


def test_model():
    """Test model architecture with dummy data."""
    print("="*80)
    print("TESTING HYBRID GCN+GRU MODEL (LHO Ontology Version)")
    print("="*80)

    # Model parameters
    num_nodes = 28
    gcn_embed_dim = 16
    gru_units = 64
    batch_size = 32

    # Create model
    model = HybridGCNGRU(
        num_nodes=num_nodes,
        gcn_embed_dim=gcn_embed_dim,
        gru_units=gru_units,
        dropout=0.3
    )

    print("\n[Model Architecture]")
    print(f"  GCN: {num_nodes} nodes -> {gcn_embed_dim}D embeddings")
    print(f"  GRU: {39 + gcn_embed_dim}D input -> {gru_units} units -> 1 output")

    # Count parameters
    param_counts = model.count_parameters()
    print("\n[Parameter Counts]")
    print(f"  GCN parameters: {param_counts['gcn_params']:,}")
    print(f"  GRU parameters: {param_counts['gru_params']:,}")
    print(f"  Total parameters: {param_counts['total_params']:,}")

    # Create dummy inputs
    universal_features = torch.randn(batch_size, 40)  # 40D Universal features
    node_ids = torch.randint(0, num_nodes, (batch_size,))  # Random node IDs

    # Create dummy graph (self-loops only for testing)
    edge_index = torch.stack([torch.arange(num_nodes), torch.arange(num_nodes)], dim=0)

    print("\n[Forward Pass Test]")
    print(f"  Input shapes:")
    print(f"    universal_features: {universal_features.shape}")
    print(f"    node_ids: {node_ids.shape}")
    print(f"    edge_index: {edge_index.shape}")

    # Forward pass
    model.eval()
    with torch.no_grad():
        predictions = model(universal_features, node_ids, edge_index)

    print(f"\n  Output shape: {predictions.shape}")
    print(f"  Prediction range: [{predictions.min():.4f}, {predictions.max():.4f}]")

    print("\n[Ontology Integration Note]")
    print("  In production, edge_index is loaded from graph_structure.pt")
    print("  Graph edges are derived from LHO ontology:")
    print("    - LHO:hasGeographicNeighbor → Geographic edges")
    print("    - LHO:causesDisease → Pathogen similarity edges")

    print("\n[OK] Model test successful!")
    print("="*80)

    return model


if __name__ == "__main__":
    # Test the model
    model = test_model()

    print("\n[NEXT STEP] Run train.py to train the GCN+GRU model")
