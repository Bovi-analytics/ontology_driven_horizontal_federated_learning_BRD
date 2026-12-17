# GCN-GRU Centralized Baseline

Centralized baseline for the Federated Learning system. Trains the same `HybridGCNGRU` architecture on pooled data from all 6 labs, providing the reference point for quantifying the privacy cost of federation.

> **Note**: This module uses the same model, feature space, ontology, and graph construction as the Federated Learning module. See [`../GCN_FederatedLearning/README.md`](../GCN_FederatedLearning/README.md) for the canonical description of the `HybridGCNGRU` architecture, the 40D feature vector, the Livestock Health Ontology (LHO), and the RDF → prediction pipeline. This README only documents what is *different* about the centralized setup.

---

## What's Different from Federated Learning

| Aspect             | Centralized (this module)            | Federated                                  |
| ------------------ | ------------------------------------ | ------------------------------------------ |
| **Data**     | Pooled — 6 TTL files in `data/`   | Per-lab — fetched from Solid Pods         |
| **Training** | Plain Python, single machine         | Docker container + Azure FedAvg            |
| **Split**    | Global 60/20/20 over pooled data     | Per-lab 60/20/20                           |
| **Privacy**  | None (data centralized for training) | Raw data never leaves any lab |

---

## Hyperparameters

| Parameter      | Value                         |
| -------------- | ----------------------------- |
| Optimizer      | Adam                          |
| Learning rate  | 0.001                         |
| Batch size     | 32                            |
| Max epochs     | 150                           |
| Early stopping | Patience 20 on validation R² |
| Dropout        | 0.5                           |
| Loss           | Huber (delta = 0.1)           |

---

## Data Split

Fixed global 60/20/20 split over all pooled data — no temporal gaps between sets:

```
+-----------------------------------------------+
| TRAIN  (60%)  Jan 2017 — Dec 2021             |
+-----------------------------------------------+
| VAL    (20%)  Jan 2022 — Aug 2023             |
+-----------------------------------------------+
| TEST   (20%)  Sep 2023 — May 2025             |
+-----------------------------------------------+
```

Test predictions at `outputs/test_predictions_gru.csv` cover 1,438 samples.

---

## How to Run

```bash
python feature_builder.py      # parse 6 TTL files, build 40D features
python graph_builder.py        # ontology-driven graph (28 nodes, 100 edges)
python train.py                # train HybridGCNGRU on pooled data
python plot_results.py         # training curves + per-model diagnostics
```

One-liner (PowerShell):

```powershell
python feature_builder.py; python graph_builder.py; python train.py; python plot_results.py
```

---

## Outputs

All outputs land in `outputs/`.
