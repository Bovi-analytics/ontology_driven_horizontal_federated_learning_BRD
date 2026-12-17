# SolidFL: Federated Learning for Bovine Respiratory Disease Prediction

## Overview

This repository contains **SolidFL**, an ontology-driven **horizontal federated learning** system that runs over Solid pods. It predicts next month's bovine respiratory disease (BRD) positive sample rate across veterinary laboratories in Europe. The laboratories train one model together without centralizing their diagnostic records: each laboratory keeps its data in its own Solid pod and shares only model weights.

SolidFL combines three parts. A **sidecar** next to each pod adds the computation that a Solid pod cannot perform itself. A shared **Livestock Health Ontology (LHO)** gives all laboratories the same features, which federated averaging requires. A hybrid **GCN-GRU** model uses the ontology as its graph and the monthly history as its time series.

The system is described in the paper listed under [Citation](#citation).

This is part of the DECIDE project for animal health surveillance. https://decideproject.eu/

---

## The Problem: Data Silos in Veterinary Surveillance

Effective disease surveillance requires access to diagnostic data from multiple sources. However, veterinary laboratories face significant barriers to data sharing:

```
┌──────────────────────────────────────────────────────────────────────────┐
│                    THE DATA ISOLATION PROBLEM                            │
├──────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│   Lab 1 (Belgium)     Lab 2 (Netherlands)    Lab 6 (France)              │
│   ┌─────────────┐     ┌─────────────┐        ┌─────────────┐             │
│   │ Cattle Data │     │ Cattle Data │        │ Cattle Data │             │
│   │ (Private)   │     │ (Private)   │        │ (Private)   │             │
│   └─────────────┘     └─────────────┘        └─────────────┘             │
│         │                   │                      │                     │
│         └───────────────────┴──────────────────────┘                     │
│                             │                                            │
│                       Cannot share raw data                              │
│                       Different data formats                             │
│                       Different pathogen coverage                        │
│                       Regulatory constraints                             │
│                                                                          │
│   Result: Each lab trains in isolation, missing patterns of other labs   │
│                                                                          │
└──────────────────────────────────────────────────────────────────────────┘
```

**Alternative Data Access Approaches Evaluated:**

As part of the [DECIDE project data access guidelines](https://github.com/decide-project-eu/data-access-guidelines-best-practices-wp1-decide), we evaluated three alternative approaches for cross-laboratory data access:

| Approach                              | Description                                                                          | Limitation                                       |
| ------------------------------------- | ------------------------------------------------------------------------------------ | ------------------------------------------------ |
| **1. Direct Data Sharing**      | Laboratories share raw data files directly                                                   | Complete loss of data control once shared        |
| **2. Centralized Database**     | All data pooled in central repository (RDF + Ontology)                               | Single point of failure, data ownership disputes |
| **3. Decentralized Solid pods** | Data stays in pods, use[Comunica](https://comunica.dev/) for federated SPARQL queries | Once access granted, user can view/copy raw data |

In the **direct data sharing** approach, each laboratory manages its own data independently without a unified framework, sharing raw files when needed. This results in complete loss of data control once shared and lacks standardization across sources.

The **centralized database** approach improves standardization by converting laboratory data to RDF triples aligned with the Livestock Health Ontology, stored in a central repository with Tableau dashboards for visualization. However, this creates a single point of failure and raises data ownership disputes since all raw data must leave the laboratories.

The **decentralized Solid pods** approach with [Comunica](https://comunica.dev/) federated SPARQL queries provides the best control - data remains in each laboratory's pod and queries are distributed across pods without centralizing data. However, it still has a fundamental limitation: **once access is granted, the end user can see and potentially copy the data**. The data owner loses control after sharing access credentials. For machine learning, we still need to access the data for model training, which means the data must eventually be exposed to the analyst.

**What We Need:** A system where laboratories can collaboratively train ML models **without ever sharing their raw data** - where data never leaves the owner's control, yet collective knowledge is captured in a shared model.

---

## The Solution: Federated Learning with Graph Neural Networks

Federated Learning (FL) is a distributed machine learning paradigm that enables model training across multiple data owners without exchanging raw data [1]. In FL, each participant (called a "client") trains a model locally on its own data and shares only the learned model parameters with a central server, which aggregates them into a global model.

SolidFL implements **horizontal federated learning**, where all clients must share the same feature space for model aggregation to work. In the Cattle Barometer use case, however, each laboratory has different local data - for example, some laboratories may have 5 pathogens while others have 4. To solve this, all laboratories query the Livestock Health Ontology (LHO) to obtain a global vocabulary of categories (pathogens, breeds, sample types, diagnostic test etc.). This ensures every laboratory encodes features identically, enabling collaborative training across laboratories with different local data distributions.

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    FEDERATED LEARNING SOLUTION                          │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│                       Central server (FedAvg)                           │
│                    ┌─────────────────────┐                              │
│                    │   FedAvg Aggregation │                             │
│                    │   w = Σ(nk/n)×wk    │                              │
│                    └──────────┬──────────┘                              │
│                               │                                         │
│              ┌────────────────┼────────────────┐                        │
│              │                │                │                        │
│              ▼                ▼                ▼                        │
│       ┌──────────┐     ┌──────────┐     ┌──────────┐                    │
│       │  Lab 1   │     │  Lab 2   │     │  Lab 6   │                    │
│       │ Belgium  │     │ Netherl. │ ... │  France  │                    │
│       └────┬─────┘     └────┬─────┘     └────┬─────┘                    │
│            │                │                │                          │
│       ┌────▼─────┐     ┌────▼─────┐     ┌────▼─────┐                    │
│       │Solid pod │     │Solid pod │     │Solid pod │                    │
│       │ (RDF/TTL)│     │ (RDF/TTL)│     │ (RDF/TTL)│                    │
│       └──────────┘     └──────────┘     └──────────┘                    │
│                                                                         │
│      Data stays local (never leaves the lab)                            │
│    Only model weights are shared                                        │
│   Patterns shared across labs captured                                  │
│      Data not pooled                                                    │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## System Architecture

<img width="1000" alt="SolidFL federated training setup: each laboratory keeps its data in its own Solid pod, a sidecar trains the GCN-GRU model locally, and only model weights go to the central server" src="solidfl_architecture.png" />

One FedAvg round, animated (the weights 1.0, 1.4 and 1.2 are illustrative values):

<img width="1000" alt="Animation of one FedAvg round in SolidFL: each sidecar trains locally, the weights are written to the pod and sent to the central server, averaged, sent back, and the round repeats" src="solidfl_fedavg_round.gif" />

The system consists of four main components. At each laboratory the data layer is a **Solid pod** paired with a **sidecar**, described as 1a and 1b below.

### 1a. Solid pods (Decentralized Data Storage)

Each laboratory stores its diagnostic data in a **Solid pod** (Social Linked Data Personal Online Datastore) [2]. Solid is a decentralized web specification that gives users control over their data. In our context, each laboratory maintains sovereignty over its cattle health records while enabling controlled access for federated learning.

The data is stored in **RDF/Turtle format**, semantically aligned with the Livestock Health Ontology (LHO). This ensures that data from different sources can be interpreted consistently.

For mapping CSV data to the LHO and converting them to Turtle files, see: https://github.com/decide-project-eu/LivestockHealthOntology

```
Solid pod URLs (one Community Solid Server per lab, started by docker-compose.yml):
├── Lab 1: http://localhost:3001/
├── Lab 2: http://localhost:3002/
├── Lab 3: http://localhost:3003/
├── Lab 4: http://localhost:3004/
├── Lab 5: http://localhost:3005/
└── Lab 6: http://localhost:3006/
```

### 1b. Sidecar

A sidecar is a helper process that runs next to a main service [6]. In SolidFL the main service is a laboratory's Solid pod, and the **sidecar** is the federated learning agent that runs next to it. It lives on the same machine as the laboratory's Community Solid Server (CSS) and talks to the pod over HTTP using the Solid protocol, authenticated as the laboratory's WebID. In each round it **reads** the laboratory's data from the pod to train locally, then **writes back only the model weights** into the pod's `fl/` folder for the central server to pull. It also watches the pod, so when the laboratory's data changes a new training round starts automatically. Because the sidecar is the only component that ever touches the raw data - and it stays on the laboratory's machine - the laboratory keeps full control while still contributing to the shared model.

### 2. Livestock Health Ontology (LHO)

**Overview of LHO Ontology Structure part used for Federated Learning:**

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    LIVESTOCK HEALTH ONTOLOGY (LHO)                          │
│                    Used for Graph Construction in FL                        │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│                           ┌─────────────┐                                   │
│                           │   Species   │                                   │
│                           └──────┬──────┘                                   │
│                    ┌─────────────┼─────────────┬─────────────┐              │
│                    ▼             ▼             ▼             ▼              │
│              ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐         │
│              │  Cattle  │  │   Pig    │  │ Poultry  │  │  Salmon  │         │
│              └────┬─────┘  └──────────┘  └──────────┘  └──────────┘         │
│                   │                                                         │
│      LHO:affectsSpecies LHO:Cattle  ← Species Filter                        │
│                   │                                                         │
│      ┌────────────┼────────────┬────────────┐                               │
│      │            │            │            │                               │
│      ▼            ▼            ▼            ▼                               │
│  ┌────────┐  ┌────────┐  ┌────────┐  ┌──────────┐                           │
│  │Country │  │Pathogen│  │ Breed  │  │SampleType│                           │
│  └───┬────┘  └───┬────┘  └────────┘  └──────────┘                           │
│      │           │                                                          │
│      │           │         ┌───────────────────────────────┐                │
│      │           │         │        Disease                │                │
│      │           │         │   (AHOL:AHOL_0005001)         │                │
│      │           │         └──────────┬────────────────────┘                │
│      │           │                    │                                     │
│      │           │         ┌──────────▼────────────────────┐                │
│      │           │         │   Infectious Disease          │                │
│      │           │         │   (AHOL:AHOL_0005011)         │                │
│      │           │         └──────────┬────────────────────┘                │
│      │           │              ┌─────┴─────┐                               │
│      │           │              ▼           ▼                               │
│      │           │      ┌────────────┐ ┌────────────┐                       │
│      │           │      │Viral       │ │Bacterial   │                       │
│      │           │      │Disease     │ │Disease     │                       │
│      │           │      │AHOL_0005015│ │AHOL_0005012│                       │
│      │           │      └─────┬──────┘ └─────┬──────┘                       │
│      │           │            │              │                              │
│      │           └────────────┼──────────────┘                              │
│      │                        │                                             │
│      │              LHO:causesDisease                                       │
│      │                        │                                             │
│      │           ┌────────────┼────────────┐                                │
│      │           ▼            ▼            ▼                                │
│      │      ┌────────┐   ┌────────┐   ┌────────┐                            │
│      │      │  BCV   │   │  BRSV  │   │  PI3   │  ← Viral Pathogens         │
│      │      └────────┘   └────────┘   └────────┘                            │
│      │      ┌────────┐   ┌────────┐   ┌────────┐   ┌────────┐               │
│      │      │   HS   │   │   MB   │   │   MH   │   │   PM   │← Bacterial    │
│      │      └────────┘   └────────┘   └────────┘   └────────┘               │
│      │                                                                      │
│      │    LHO:hasGeographicNeighbor (SymmetricProperty via OWL)             │
│      │                                                                      │
│      └──────────────┬───────────────────────────────────────┐               │
│                     ▼                                       ▼               │
│              ┌───────────┐                           ┌───────────┐          │
│              │  Belgium  │◄─────────────────────────►│  France   │          │
│              └─────┬─────┘                           └───────────┘          │
│                    │                                       ▲                │
│                    ▼                                       │                │
│              ┌───────────┐                                 │                │
│              │Netherlands│─────────────────────────────────┘                │
│              └───────────┘                                                  │
│                                                                             │
│              ┌───────────┐                                                  │
│              │  Ireland  │  (no land borders with others)                   │
│              └───────────┘                                                  │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

**Disease Hierarchy in LHO Ontology**

```
Disease (AHOL:AHOL_0005001)
└── Infectious Disease (AHOL:AHOL_0005011)
    ├── Viral Disease (AHOL:AHOL_0005015)
    │   ├── BRSV causes this
    │   ├── BCV causes this
    │   └── PI3 causes this
    └── Bacterial Disease (AHOL:AHOL_0005012)
        ├── MH causes this
        ├── PM causes this
        ├── HS causes this
        └── MB causes this
```

**Ontology Classification (in TTL data files)**

```turtle
# Viral Pathogens → cause ViralDisease
LHO:BRSV LHO:causesDisease AHOL:AHOL_0005015 .
LHO:BCV LHO:causesDisease AHOL:AHOL_0005015 .
LHO:PI3 LHO:causesDisease AHOL:AHOL_0005015 .

# Bacterial Pathogens → cause BacterialDisease
LHO:MH LHO:causesDisease AHOL:AHOL_0005012 .
LHO:PM LHO:causesDisease AHOL:AHOL_0005012 .
LHO:HS LHO:causesDisease AHOL:AHOL_0005012 .
LHO:MB LHO:causesDisease AHOL:AHOL_0005012 .
```

A critical challenge in Horizontal Federated Learning is ensuring that all clients use identical feature dimensions. Without this, model aggregation is impossible because weight matrices from different clients would have incompatible shapes.

Consider the problem: Lab 1 might have data for pathogens [BRSV, MH, PM], while Lab 2 has [BCV, PI3, HS]. If each laboratory encodes pathogens based only on its local data, Lab 1 would create 3-dimensional pathogen features while Lab 2 also creates 3-dimensional features, but representing entirely different pathogens. When the server tries to aggregate these models, the weights are meaningless because position 1 means "BRSV" for Lab 1 but "BCV" for Lab 2.

```
┌─────────────────────────────────────────────────────────────────────────┐
│              ONTOLOGY-DRIVEN FEATURE CONSISTENCY                         │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│                    Livestock Health Ontology (LHO)                       │
│                    ┌─────────────────────────┐                           │
│                    │ Cattle Pathogens:       │                           │
│                    │ [BCV,BRSV,HS,MB,MH,PI3,PM]                          │
│                    │ (7 pathogens - GLOBAL)  │                           │
│                    └───────────┬─────────────┘                           │
│                                │                                         │
│              ┌─────────────────┼─────────────────┐                       │
│              │                 │                 │                       │
│              ▼                 ▼                 ▼                       │
│         ┌────────┐        ┌────────┐        ┌────────┐                  │
│         │ Lab 1  │        │ Lab 2  │        │ Lab 3  │                  │
│         │Local:  │        │Local:  │        │Local:  │                  │
│         │BRSV,MH │        │BCV,PI3 │        │All 7   │                  │
│         └────────┘        └────────┘        └────────┘                  │
│              │                 │                 │                       │
│              ▼                 ▼                 ▼                       │
│         7D encoding       7D encoding       7D encoding                  │
│         [0,1,0,0,1,0,0]   [1,0,0,0,0,1,0]   [1,1,1,1,1,1,1]             │
│                                                                          │
│   All labs use the SAME 7D encoding → Model aggregation works!          │
│                                                                          │
└─────────────────────────────────────────────────────────────────────────┘
```

Each laboratory queries the same ontology (a copy in its own pod, `http://localhost:300N/ontology/LiveStockHealthOntology.rdf`) using SPARQL to obtain the global categorical vocabulary. This ensures all laboratories encode features identically, even if their local data contains only a subset of categories.

The ontology provides cattle-specific global categories:

- **7 Pathogens**: BCV, BRSV, HS, MB, MH, PI3, PM
- **4 Countries**: Belgium, France, Ireland, the Netherlands
- **3 Diagnostic Tests**: Culture, NPS, PCR
- **6 Breeds**: Beef, Dairy, Mixed, Suckler, Unknown, Veal
- **6 Sample Types**: Autopsy, BAL, Missing, Swab, TTA, Unknown

**Species-Specific Filtering with `LHO:affectsSpecies`:**

The graph builder uses `LHO:affectsSpecies` to filter all categories for the target species. This is how the ontology enables species-specific data extraction:

```sparql
# SPARQL Query: Get countries with Cattle data only
SELECT ?country WHERE {
    ?country a NCIT:NCIT_C25464 .
    ?country LHO:affectsSpecies LHO:Cattle .
}
```

- **Included for Cattle**: Belgium, France, Ireland, the Netherlands (4 countries)
- **Excluded**: Scotland, Spain (these have `LHO:affectsSpecies LHO:Pig` or `LHO:Salmon` only)

**Extensibility to Pig Barometer:**

This design makes the system directly extensible to other species. To implement [Pig Barometer](https://decide-project-eu.github.io/case-studies-website/case-studies/pig-barometer.html) surveillance, simply change the species filter:

```sparql
# For Pig Barometer: Change LHO:Cattle → LHO:Pig
SELECT ?country WHERE {
    ?country a NCIT:NCIT_C25464 .
    ?country LHO:affectsSpecies LHO:Pig .
}
```

The same FL architecture, ontology structure, and FedAvg aggregation logic would work for pig respiratory disease prediction with pig-specific categories (countries, pathogens, breeds, sample types) automatically filtered from the ontology.

### 3. Hybrid GCN-GRU Model

The prediction model combines two neural network architectures to capture both spatial and temporal patterns in disease data:

**Graph Convolutional Network (GCN)** [3] captures spatial relationships:

GCN is a neural network that works on **graph-structured data**. It learns by **aggregating information from neighbors** (message passing).

- Geographic neighbors (Belgium ↔ France, Belgium ↔ Netherlands)
- Pathogen similarity (viral: BCV, BRSV, PI3 vs bacterial: HS, MB, MH, PM)

**Edge Creation Logic**

**Geographic Edges:**

```python
 # If country1 hasGeographicNeighbor country2
  # → Connect (country1, pathogen) to (country2, pathogen)
  # The OWL reasoner already infers the symmetric reverse triple
  # (country2 hasGeographicNeighbor country1), so both directions
  # appear as separate outer-loop pairs; the code adds one edge per
  # pair without symmetrizing again, to avoid double-counting.

  # Belgium -> France: 7 edges (one per pathogen)
  # France -> Belgium: 7 edges (inferred by OWL reasoner)
  # Belgium -> The Netherlands: 7 edges
  # The Netherlands -> Belgium: 7 edges (inferred by OWL reasoner)
  # Ireland: NO geographic edges (island)
  # Total: 28 geographic edges
```

**Pathogen Similarity Edges:**

```python
# If pathogen1 and pathogen2 causesDisease same_type
# → Connect all (country, pathogen1) to (country, pathogen2)

# Viral group (BRSV, BCV, PI3): 3 pathogens → 3 edges per country
# Bacterial group (MH, PM, HS, MB): 4 pathogens → 6 edges per country
# 4 countries × (3 + 6) = 36 edges × 2 (bidirectional) = 72
```

**Gated Recurrent Unit (GRU)** [4] captures temporal patterns:

- Seasonal trends in the positive sample rate
- Month-over-month changes
- 12-month historical lookback (6 months for laboratories with 7 to 12 months of data)

```
┌─────────────────────────────────────────────────────────────────────────┐
│                      HYBRID GCN-GRU ARCHITECTURE                        │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│   GRAPH STRUCTURE (from Ontology)              FEATURE VECTOR            │
│   ┌─────────────────────────┐                  ┌─────────────────┐       │
│   │  28 Nodes               │                  │ 40D Universal   │       │
│   │  (4 countries × 7 pathogens)               │ Features        │       │
│   │                         │                  │                 │       │
│   │  128 Edges:             │                  │ 12D: Lookback   │       │
│   │  - 28 geographic        │                  │  2D: Seasonal   │       │
│   │  - 72 pathogen similarity                  │  4D: Country    │       │
│   │  - 28 self-loops        │                  │  7D: Pathogen   │       │
│   └───────────┬─────────────┘                  │  3D: Test       │       │
│               │                                │  6D: Breed      │       │
│               ▼                                │  6D: SampleType │       │
│   ┌─────────────────────────┐                  └────────┬────────┘       │
│   │  GCN Layer              │                           │                │
│   │                         │                           │                │
│   │  → 16D spatial embedding│──────────┐                │                │
│   └─────────────────────────┘          │                │                │
│                                        ▼                ▼                │
│                                 ┌─────────────────────────┐              │
│                                 │   CONCATENATE           │              │
│                                 │   40D + 16D = 56D       │              │
│                                 └───────────┬─────────────┘              │
│                                             │                            │
│                                             ▼                            │
│                                 ┌─────────────────────────┐              │
│                                 │   GRU Layers            │              │
│                                 │   56D → 64 → 64 → 32 → 1│              │
│                                 └───────────┬─────────────┘              │
│                                             │                            │
│                                             ▼                            │
│                                 ┌─────────────────────────┐              │
│                                 │ Positive Sample Rate    │              │
│                                 │ Prediction (0-1)        │              │
│                                 └─────────────────────────┘              │
│                                                                          │
└─────────────────────────────────────────────────────────────────────────┘
```

### 4. Central Server (FedAvg)

The central server collects model weights from the laboratories and merges them with the **FedAvg algorithm** [1], a weighted average of client models based on their sample counts:

```


wglobal ← (wglobal × ntotal + wk × nk) / (ntotal + nk)

where:
nk =  the number of samples at laboratory k (a count only; no sample data itself is transmitted).
ntotal = the cumulative number of samples received across all laboratory submissions so far.
wk = that laboratory's trained weights.
```

This weighting ensures that laboratories with more data have proportionally more influence on the global model, which prevents small or noisy datasets from destabilizing training.

Because n_total keeps growing over all submissions, the weight of each new submission, n_k / (n_total + n_k), becomes smaller over time, so later rounds change the global model less than early rounds. The server keeps a copy of the global model with the best federated validation R², and this best model is the one that is evaluated.

In this implementation the central server runs as a lightweight container (`fl_server_app.py`) that starts alongside the laboratories via Docker Compose. It performs **online (asynchronous) FedAvg**: each laboratory submits independently and the server blends weights as they arrive, so no laboratory waits for the others. It also keeps the **best global model** seen so far (early-stopping checkpoint) so the reported result is never a degraded later round. Crucially, the server only ever handles **model weights, never raw data** - it pulls each laboratory's weights from that laboratory's pod over an authenticated, ACL-restricted channel (see the FL process below).

## Federated Learning Process

The FL process is built on the **FL-on-Solid architecture** of Arana et al. [5], where each laboratory keeps its data in its own Solid pod and the server only ever receives model weights. SolidFL implements it in **five parts** (the paper shows one communication round as seven numbered messages between sidecar, pod and server), with every data and weight access authenticated by a WebID and gated by the pod's access-control list (ACL):

**Per-pod opt-in.** A Solid pod is plain storage by default; not every laboratory wants to run FL. A laboratory opts in by publishing `fl/config.ttl` with `fl:active true` inside its own pod. Only then does its sidecar take part - participation is an explicit, revocable, per-pod grant. (Pods that never opt in are simply read the normal way by whoever has access.)

**FL-activation check.** Each laboratory runs a small persistent **sidecar** next to its own Community Solid Server (CSS). The sidecar re-checks the opt-in flag before every round, so a laboratory can join or leave the federation at any time from the control panel - no restart needed.

**Pod-mediated weight exchange.** After training locally, the sidecar writes its updated weights *into its own pod* (`fl/weights.b64`) and notifies the server. The laboratory keeps its weights under its own control until the server pulls them.

**WebID/ACL authentication (the access barrier).** Every access is authenticated with a WebID using [Solid-OIDC client credentials + DPoP](https://communitysolidserver.github.io/CommunitySolidServer/latest/usage/client-credentials/) (`solid_auth.py`). Each pod's ACL grants the laboratory's own agent read/write on the raw data, and grants the central server **read-only access to the `fl/` folder only**. If the server, or anyone else, tries to read the raw data, the pod refuses the request with **HTTP 401 or 403** (not authenticated, or not authorized). Access to the raw data is therefore refused by the pod itself and does not depend on an agreement alone. SolidFL adds no differential privacy or encryption of the weights; the data are protected by staying in the pod.

**Asynchronous convergence + early stopping.** Each laboratory loops independently (fetch global -> train -> publish -> repeat) and the server blends weights online with FedAvg. Each laboratory tracks the global model's validation R2 on its own data and stops early once it plateaus; the server keeps the best global model. After convergence the sidecars keep watching their pods, so **whenever a laboratory updates its data a fresh FL round starts automatically** - the model stays current as new diagnostic data arrives.

Within each communication round, the classic FedAvg exchange looks like this:

```
┌─────────────────────────────────────────────────────────────────────────┐
│                      FL TRAINING ROUND                                   │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│   STEP 1: Server distributes global weights to all clients              │
│   ┌─────────┐                                                            │
│   │ Server  │ ──── w_global ────► Lab1, Lab2, Lab3, Lab4, Lab5, Lab6    │
│   └─────────┘                                                            │
│                                                                          │
│   STEP 2: Each client trains locally for N epochs                        │
│   ┌─────────┐  ┌─────────┐  ┌─────────┐                                 │
│   │  Lab 1  │  │  Lab 2  │  │  Lab 6  │                                 │
│   │ Train   │  │ Train   │  │ Train   │  (up to 10 epochs)              │
│   │ locally │  │ locally │  │ locally │                                 │
│   └─────────┘  └─────────┘  └─────────┘                                 │
│                                                                          │
│   STEP 3: Clients send updated weights to server                         │
│   Lab1 ──► w1 + n1                                                       │
│   Lab2 ──► w2 + n2     ──────►  Central server                           │
│   ...                                                                    │
│   Lab6 ──► w6 + n6                                                       │
│                                                                          │
│   STEP 4: Server aggregates using FedAvg                                 │
│                                                                          │
│   → Repeat until convergence (early stopping on validation R²)           │
│                                                                          │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## Data Description

The system uses the **Cattle Barometer** dataset, containing diagnostic test results for respiratory pathogens in cattle across European laboratories.

For information on the Cattle Barometer, see: https://decide-project-eu.github.io/case-studies-website/case-studies/cattle-barometer.html

For mapping CSV data to the LHO and converting them to Turtle files, see: https://github.com/decide-project-eu/LivestockHealthOntology

**Pathogens and Disease Classification:** we have 7 Pathogens in the Dataset and classified as follow:

| Pathogen       | Full Name                          | Type      | Description                                                                                     |
| -------------- | ---------------------------------- | --------- | ----------------------------------------------------------------------------------------------- |
| **BRSV** | Bovine Respiratory Syncytial Virus | Viral     | Major cause of respiratory disease in young cattle. Highly contagious. Common in winter months. |
| **BCV**  | Bovine Coronavirus                 | Viral     | Causes respiratory and enteric disease. Can cause "winter dysentery" in adult cattle.           |
| **PI3**  | Parainfluenza-3 Virus              | Viral     | Upper respiratory tract infection. Often precedes bacterial infections. Common in feedlots.     |
| **MH**   | Mannheimia haemolytica             | Bacterial | Primary bacterial cause of BRD. Often follows viral infection. Can cause "shipping fever".      |
| **PM**   | Pasteurella multocida              | Bacterial | Common secondary bacterial pathogen. Part of normal respiratory flora, opportunistic.           |
| **HS**   | Histophilus somni                  | Bacterial | Causes respiratory, reproductive, and neurological disease. Can cause sudden death.             |
| **MB**   | Mycoplasma bovis                   | Bacterial | Chronic respiratory disease. Resistant to many antibiotics. Difficult to eliminate from herds.  |

**Dataset Features**

| Feature                  | Description                 | Values                                     |
| ------------------------ | --------------------------- | ------------------------------------------ |
| **Pathogen**       | Respiratory pathogen tested | BRSV, BCV, HS, MB, MH, PI3, PM             |
| **Breed**          | Cattle breed                | Beef, Dairy, Mixed, Suckler, Unknown, Veal |
| **DiagnosticTest** | Test method used            | PCR, Culture, NPS                          |
| **SampleType**     | Type of sample collected    | Autopsy, BAL, Missing, Swab, TTA, Unknown  |
| **Country**        | Country of origin           | Belgium, France, Ireland, the Netherlands  |
| **Province**       | Sub-national level          | Excluded due to sparsity                   |
| **Result**         | Test outcome                | 0 = negative, 1 = positive                 |
| **Date**           | Sample date                 | Month, Year                                |

Split is 60/20/20 by months (not samples).

### Handling Non-IID Data

Real-world federated data is rarely identically distributed across clients. Our system addresses three types of heterogeneity:

**1. Temporal Heterogeneity**: Laboratories have different data collection periods

**2. Feature Heterogeneity**: Laboratories have different pathogen positive rates

**3. Sample Size Heterogeneity**: Laboratories have vastly different dataset sizes

The FedAvg weighted aggregation naturally handles sample size heterogeneity by giving larger laboratories more influence. The ontology-driven feature encoding handles feature heterogeneity by ensuring consistent dimensions. Per-laboratory relative time splits (60/20/20) handle temporal heterogeneity by ensuring all laboratories can participate regardless of their data collection period.

---

### Training Configuration

| Parameter            | Value    | Description                                       |
| -------------------- | -------- | ------------------------------------------------- |
| Communication Rounds | 50 (max) | Early stopping with patience=10                   |
| Local Epochs         | 10 (max) | Per round per laboratory; local early stopping with patience=3 |
| Batch Size           | 32       | Samples per batch                                 |
| Learning Rate        | 0.001    | Adam optimizer                                    |
| Aggregation          | FedAvg   | Weighted by sample count (asynchronous)           |

---

## Prerequisites

| Tool                                   | Version                         | Notes                                                                                         |
| -------------------------------------- | ------------------------------- | --------------------------------------------------------------------------------------------- |
| **Docker Desktop**               | latest (with Docker Compose v2) | Runs the whole stack - pods, sidecars, central server, dashboard                                  |
| **Community Solid Server (CSS)** [7] | 7.1.9                       | Pulled automatically as the `solidproject/community-server:7.1.9` image - no manual install |
| **Python**                       | 3.11+                           | For`setup_identities.py` (and, optionally, the manual pipeline)                             |
| **Git + a Bash shell**           | any recent                      | `setup_data.sh` is a Bash script - use **Git Bash** on Windows                        |

- The sidecar, central server and dashboard images are built from the included Dockerfiles (`docker compose build`); **PyTorch and all Python dependencies are installed inside the containers**, so you do not need them on the host for the federated run.
- Host Python is only needed for `setup_identities.py` (uses `requests` + standard library) and, optionally, the manual pipeline (`requirements.txt`: PyTorch, rdflib, pandas, scikit-learn, etc.).
- Keep a few GB of free disk for the six laboratory `*.ttl` files and the CSS image.

---

## Running the System

### Option A - Federated sidecar system (the live demo)

Each laboratory runs its own Solid pod (CSS) with a sidecar next to it. This is the full ontology-driven, authenticated, pod-mediated FL pipeline (the five parts above).

```bash
# Move into the repository folder first
cd ontology_driven_horizontal_federated_learning_BRD

# --- First-time setup (run once) ---
bash setup_data.sh                                   # 1. stage each lab's pod data into data/lab1..6
docker compose up -d css1 css2 css3 css4 css5 css6   # 2. start the 6 CSS pods (must be up before step 3)
python setup_identities.py                           # 3. create per-lab WebIDs + lock the ACLs (the 403 barrier)
printf "CONTINUOUS_ROUNDS=50\nROUND_DELAY=1\nEARLY_STOP_PATIENCE=10\n" > .env   # 4. run config (.env is gitignored - create once)

# --- Launch the federation (any time) ---
./start-fl.ps1                 # Windows one-click: builds images if needed, runs to convergence
# or, cross-platform:
docker compose build           # first run only (or after code changes)
docker compose up -d

# Stop:
./stop-fl.ps1                  # or: docker compose down
```

Open the control panel at **http://localhost:8090** to toggle each laboratory's participation and watch convergence live.

Run mode is set in `.env` (copy `.env.example` to `.env` to use the settings of the paper):

- `CONTINUOUS_ROUNDS=50` - run asynchronous rounds to convergence (default).
- `CONTINUOUS_ROUNDS=0` - event-driven: train only when a laboratory's pod data changes.
- `SEED=42` - random seed (default 42; the repeated runs in the paper use 42 to 46).
- `ONTOLOGY_URL=https://solidserver.bovi-analytics.com/ontology/LiveStockHealthOntology.rdf` - all sidecars and the evaluator read the published LHO instead of each laboratory's own pod copy (default, unset: `http://localhost:300N/ontology/LiveStockHealthOntology.rdf`, which works offline). Restart the sidecars and clear the cached `categorical_classes.pkl` / `graph_structure.pt` in the `global-outputs` volume after changing it.

To evaluate the best global model on each laboratory's test split after convergence:

```bash
docker compose --profile tools build fl-evaluator   # after any code change ('docker compose build' skips it)
docker compose run --rm fl-evaluator               # writes results/test_predictions_fl.csv and plots
```

In either mode, after convergence the sidecars keep watching their pods, so updating a laboratory's data automatically triggers a fresh round. (Note: `.env` is gitignored - a fresh clone should create it; see the first-time setup above.)

### Option B - Manual pipeline (no-FL / default read, or single-machine test)

For pods that have **not** opted into FL, or for a quick local simulation that reads the pods directly, a single-process pipeline is also available.

**Note on what this actually tests:** `run_fl_simulation.py` provides a lightweight, single-process simulation of the FedAvg training loop (synchronous, all laboratories on one machine) for quick algorithmic validation during development — it does not exercise the Solid pod, access-control, or sidecar infrastructure used in the actual deployed system (see `fl_sidecar.py` / `docker-compose.yml`). It's a development/testing utility, not a benchmark of the deployed SolidFL architecture.

```bash
# Build features per lab, then the ontology-driven graph
python feature_builder.py --lab 1   # ... repeat for all labs
python graph_builder.py

# Local aggregation
python run_fl_simulation.py --local
```

---

## Docker Deployment

The whole system is containerized with **Docker Compose**: one **Community Solid Server (CSS) per laboratory**, one **sidecar per laboratory**, the **central server (FedAvg)**, and a web **dashboard**. In a real deployment each laboratory runs its own CSS + sidecar on its own machine; the sidecar reads only its local pod and shares only model weights.

### Build and run

```bash
docker compose build          # build the sidecar, central server and dashboard images
bash setup_data.sh            # stage each lab's pod data into data/labN
python setup_identities.py    # create per-lab WebIDs + lock the ACLs
docker compose up -d          # start 6 CSS + 6 sidecars + central server + dashboard
```

This brings up the full pipeline, which:

1. Authenticates each sidecar to its laboratory's [Community Solid Server (CSS)](https://github.com/CommunitySolidServer/CommunitySolidServer) pod with a WebID (Solid-OIDC + DPoP)
2. Fetches that laboratory's data from its **own** pod and queries the ontology for consistent feature dimensions
3. Builds the graph structure using OWL reasoning
4. Runs federated training, exchanging weights *through the pods* and aggregating with FedAvg in the central server

## Results

Averaged over five training runs (seeds 42 to 46), on the test months of six laboratories in four countries:

| Model | R² (mean ± SD) |
| ----- | -------------- |
| Centralized baseline (pooled data) | 0.615 ± 0.009 |
| SolidFL (data stay in the pods)    | 0.586 ± 0.007 |

SolidFL reached 95% of the centralized R². The full results, by pathogen, breed, sample type, diagnostic test and country, are in the paper. To reproduce them, run the federation to convergence and then the evaluator (see [Running the System](#running-the-system)).

### Running without the GCN

Both the centralized baseline and SolidFL can be trained without the graph layer, so that the GRU receives only the 40-dimensional feature vector. Set `USE_GRAPH=0` before starting; the default, `USE_GRAPH=1`, uses the GCN.

```powershell
# SolidFL
$env:USE_GRAPH = "0"; .\start-fl.ps1

# Centralized baseline (after feature_builder.py and graph_builder.py in centralized/)
cd centralized; $env:USE_GRAPH = "0"; python train.py
```

### Reproducing the tables of the paper

`reproduce_paper.ps1` (PowerShell, Windows) trains the centralized baseline and SolidFL with seeds 42 to 46, with and without the GCN, and then runs `make_paper_tables.py`, which computes the tables (mean ± SD over the five runs, differences, and paired t-tests). Complete the first-time setup in [Running the System](#running-the-system) first.

```powershell
.\reproduce_paper.ps1 -Python "C:\path\to\python.exe"
```

The output is written to `results\paper\`, which is not tracked by Git. Finished runs are skipped when the script is started again, and `-TablesOnly` computes the tables from finished runs only.

---

## Key Contributions

1. **Federated learning over Solid pods, implemented**: to our knowledge the first working implementation of the FL-on-Solid architecture that Arana et al. [5] described.
2. **A sidecar as the computation layer**: Solid pods store linked data under access control but perform no computation. The sidecar next to each pod detects new data, starts training, and checks the laboratory's consent before every round.
3. **Ontology-driven feature alignment**: the Livestock Health Ontology (LHO) gives laboratories with different local data the same feature vector and the same graph.
4. **Spatial-temporal model**: a GCN over neighbouring countries and over pathogens of the same disease type, followed by a GRU over the monthly history.
5. **Evaluation on real diagnostic data**: six veterinary laboratories in four countries, with different time periods, positive sample rates and data set sizes (non-IID), compared against a centralized model trained on pooled data.

---

## File Structure

```
  .
  ├── Federated sidecar system (live demo)
  │   ├── docker-compose.yml      # 6 CSS pods + 6 sidecars + central server + dashboard
  │   ├── fl_sidecar.py           # Per-lab sidecar: trains locally, exchanges weights via its pod
  │   ├── fl_server_app.py        # Central server: online FedAvg + best-model checkpoint
  │   ├── solid_auth.py           # Solid-OIDC client-credentials + DPoP authentication
  │   ├── setup_identities.py     # Creates per-lab WebIDs and locks the ACLs
  │   ├── setup_data.sh           # Stages each lab's pod data into data/labN
  │   ├── dashboard.py            # Web control panel (toggle labs, watch convergence)
  │   ├── evaluate_fl.py          # Offline test-set evaluation + plots (governance-gated)
  │   ├── start-fl.ps1 / stop-fl.ps1     # One-click launch / teardown
  │   ├── Dockerfile              # Sidecar image
  │   ├── Dockerfile.fl_server    # Central server image
  │   └── Dockerfile.dashboard    # Dashboard image
  │
  ├── Core ML / data (shared by both paths)
  │   ├── feature_builder.py      # Fetches data from a pod, builds 40D features
  │   ├── graph_builder.py        # Builds the ontology-driven graph structure
  │   ├── model.py                # Hybrid GCN-GRU model
  │   ├── fl_client.py            # Local client training logic
  │   ├── fl_config.py            # Configuration / environment loading
  │   └── requirements.txt        # Python dependencies
  │
  ├── Manual pipeline (no-FL / default read)
  │   ├── run_fl_simulation.py    # Single-process FL orchestration (local aggregation)
  │   └── fl_server.py            # In-process FedAvg aggregation
  │
  ├── Centralized baseline (reference comparison)
  │   ├── graph_builder.py        # Same ontology-driven graph, built from a local ontology file
  │   ├── feature_builder.py      # Builds 40D features from the pooled, non-federated dataset
  │   ├── model.py                # Same Hybrid GCN-GRU architecture as the FL client
  │   ├── train.py                # Trains on the union of all six labs' data (no federation)
  │   └── outputs/                # Test predictions, plots, saved model
  │
  ├── Automated test suite
  │   ├── test_phase1.py          # Config and client unit tests
  │   ├── test_phase2.py          # Sidecar unit tests
  │   ├── test_phase3.py          # Containerization tests (3 tests of setup_data.sh need Linux/bash; they fail on Windows)
  │   └── test_phase4.py          # Live integration tests (functional equivalence, privacy boundary, fault tolerance, lab isolation)
  │
  └── ontology.rdf, lab1..6.ttl   # Livestock Health Ontology + each lab's sample data (lab files are local only, not in the repository)
```

---

## Citation

The paper has been submitted for publication (December 2026) and is under review:

> Noor, S., Degroote, J., Pardon, B., van Schaik, G., Hostens, M. Ontology-driven federated learning for cross-laboratory livestock disease surveillance: a bovine respiratory disease case study. Manuscript submitted for publication.

---

## References

[1] McMahan, B., Moore, E., Ramage, D., Hampson, S., & y Arcas, B. A. (2017). Communication-efficient learning of deep networks from decentralized data. *Artificial Intelligence and Statistics (AISTATS)*, PMLR, 1273-1282.

[2] Sambra, A. V., Mansour, E., Hawke, S., Zereba, M., Greco, N., Ghanem, A., Zagidulin, D., Aboulnaga, A., & Berners-Lee, T. (2016). Solid: a platform for decentralized social applications based on linked data. *MIT CSAIL & Qatar Computing Research Institute*.

[3] Kipf, T. N., & Welling, M. (2016). Semi-supervised classification with graph convolutional networks. arXiv:1609.02907. https://doi.org/10.48550/arXiv.1609.02907

[4] Cho, K., Van Merriënboer, B., Gulçehre, Ç., Bahdanau, D., Bougares, F., Schwenk, H., & Bengio, Y. (2014). Learning phrase representations using RNN encoder-decoder for statistical machine translation. *Proceedings of EMNLP 2014*, 1724-1734. https://doi.org/10.3115/v1/d14-1179

[5] Arana, N., Ragab, M., & Tiropanis, T. (2024). An investigation into the feasibility of performing federated learning on social linked data servers. *Companion Proceedings of the ACM Web Conference 2024*, 1712-1714. https://doi.org/10.1145/3589335.3651950

[6] Burns, B., & Oppenheimer, D. (2016). Design patterns for container-based distributed systems. *8th USENIX Workshop on Hot Topics in Cloud Computing (HotCloud 16)*.

[7] Van Herwegen, J., & Verborgh, R. (2024). The Community Solid Server: Supporting research & development in an evolving ecosystem. *Semantic Web*, 15, 2597-2611. https://doi.org/10.3233/sw-243726

---

## Authors

**Saba Noor**
Department of Animal Sciences and Aquatic Ecology, Ghent University, Belgium
 Email : saba.noor@ugent.be / sabanoor8867@gmail.com

---

## License

The code is released under the MIT License (see the `LICENSE` file). The file `ontology.rdf` is the Livestock Health Ontology and keeps its own license.

If you use this code, or build your own system on the SolidFL setup, please give credit by referring to this repository (see "Citation").

This project is part of the DECIDE project for animal health surveillance.  https://decideproject.eu/
