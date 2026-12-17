"""
graph_builder.py - Ontology-Driven Graph Structure Builder for Hybrid GCN+GRU

This version uses the LHO (LiveStock Health Ontology) extension to derive:
1. Pathogen groups (Viral/Bacterial) via LHO:causesDisease property
2. Geographic neighbors via LHO:hasGeographicNeighbor property

Instead of hard-coded values, relationships are queried from the ontology.

Graph Structure:
- Nodes: 28 (4 Countries × 7 Pathogens)
- Edge Types:
  1. Geographic adjacency (from LHO:hasGeographicNeighbor)
  2. Pathogen similarity (from LHO:causesDisease grouping)
  3. Self-loops (all nodes)
"""

import numpy as np
import pandas as pd
import torch
from pathlib import Path
import pickle
from rdflib import Graph, Namespace, RDF, RDFS, OWL
from owlrl import DeductiveClosure, RDFS_OWLRL_Semantics

# Set random seed
np.random.seed(42)

BASE_DIR = Path(__file__).parent
OUTPUT_DIR = BASE_DIR / 'outputs'


def normalize_country_name(name):
    """Normalize country names between ontology and data formats."""
    # Ontology uses "TheNetherlands", data uses "The Netherlands"
    if name == 'TheNetherlands':
        return 'The Netherlands'
    return name

print("="*80)
print("ONTOLOGY-DRIVEN GRAPH BUILDER (LHO Extension)")
print("="*80)

# =============================================================================
# Step 1: Load LHO Ontology Extension
# =============================================================================

print("\n[Step 1] Loading LHO ontology extension...")

# Define namespaces (matching LHO)
LHO = Namespace("http://www.purl.org/decide/LiveStockHealthOnto/LHO#")
AHOL = Namespace("http://opendata.inra.fr/AHOL/")
DECIDE = Namespace("http://www.purl.org/decide#")
NCIT = Namespace("http://purl.obolibrary.org/obo/")

# Load full ontology (LHO_GraphBuilder_Extension.ttl lacks country/species definitions,
# which silently produced 0 geographic edges instead of 56 — use the same file
# feature_builder.py already uses successfully)
ontology_file = BASE_DIR.parent / 'ontology.rdf'   # the repo's LHO (same file the FL pods serve)
g = Graph()
g.parse(str(ontology_file))

# Apply OWL reasoning to infer symmetric relations
# This expands the graph with inferred triples (e.g., symmetric hasGeographicNeighbor)
print(f"  Loaded: {ontology_file}")
print(f"  Triples before reasoning: {len(g)}")
DeductiveClosure(RDFS_OWLRL_Semantics).expand(g)
print(f"  Triples after reasoning: {len(g)} (includes inferred symmetric relations)")

# =============================================================================
# Step 2: Query Pathogen Groups from Ontology (LHO:causesDisease)
# =============================================================================

print("\n[Step 2] Querying pathogen groups from ontology...")

# Query viral pathogens (causesDisease -> ViralDisease AHOL:AHOL_0005015)
viral_query = """
    PREFIX LHO: <http://www.purl.org/decide/LiveStockHealthOnto/LHO#>
    PREFIX AHOL: <http://opendata.inra.fr/AHOL/>

    SELECT ?pathogen WHERE {
        ?pathogen LHO:causesDisease AHOL:AHOL_0005015 .
    }
"""
viral_results = g.query(viral_query)
viral_pathogens = [str(row[0]).split('#')[-1] for row in viral_results]

# Query bacterial pathogens (causesDisease -> BacterialDisease AHOL:AHOL_0005012)
bacterial_query = """
    PREFIX LHO: <http://www.purl.org/decide/LiveStockHealthOnto/LHO#>
    PREFIX AHOL: <http://opendata.inra.fr/AHOL/>

    SELECT ?pathogen WHERE {
        ?pathogen LHO:causesDisease AHOL:AHOL_0005012 .
    }
"""
bacterial_results = g.query(bacterial_query)
bacterial_pathogens = [str(row[0]).split('#')[-1] for row in bacterial_results]

# Build pathogen_groups from ontology (replaces hard-coded!)
pathogen_groups = {
    'Viral': sorted(viral_pathogens),
    'Bacterial': sorted(bacterial_pathogens)
}

print(f"\n  Pathogen groups (from LHO:causesDisease):")
print(f"    Viral -> ViralDisease (AHOL:AHOL_0005015): {pathogen_groups['Viral']}")
print(f"    Bacterial -> BacterialDisease (AHOL:AHOL_0005012): {pathogen_groups['Bacterial']}")

# =============================================================================
# Step 3: Query Countries from Ontology (Cattle-specific only)
# =============================================================================

print("\n[Step 3] Querying CATTLE-specific countries from ontology...")

# Query countries that affect Cattle (using LHO:affectsSpecies filter)
# This excludes Scotland and Spain which are for pig/salmon species
countries_query = """
    PREFIX NCIT: <http://purl.obolibrary.org/obo/>
    PREFIX LHO: <http://www.purl.org/decide/LiveStockHealthOnto/LHO#>
    PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>

    SELECT ?country ?label WHERE {
        ?country a NCIT:NCIT_C25464 .
        ?country LHO:affectsSpecies LHO:Cattle .
        OPTIONAL { ?country rdfs:label ?label }
    }
"""
countries_results = g.query(countries_query)
countries_raw = sorted([str(row[0]).split('#')[-1] for row in countries_results])
# Normalize country names (TheNetherlands -> The Netherlands)
countries = sorted(list(set([normalize_country_name(c) for c in countries_raw])))

print(f"  Countries (Cattle-specific, raw): {countries_raw}")
print(f"  Countries (normalized): {countries}")

# =============================================================================
# Step 4: Query Geographic Neighbors from Ontology (LHO:hasGeographicNeighbor)
# =============================================================================

print("\n[Step 4] Querying geographic neighbors from ontology...")

# Query geographic neighbors (symmetric property)
geo_query = """
    PREFIX LHO: <http://www.purl.org/decide/LiveStockHealthOnto/LHO#>

    SELECT ?country1 ?country2 WHERE {
        ?country1 LHO:hasGeographicNeighbor ?country2 .
    }
"""
geo_results = g.query(geo_query)

# Build geographic_neighbors dict from ontology (replaces hard-coded!)
# Normalize country names to match data format
geographic_neighbors = {c: [] for c in countries}
for row in geo_results:
    c1_raw = str(row[0]).split('#')[-1]
    c2_raw = str(row[1]).split('#')[-1]
    c1 = normalize_country_name(c1_raw)
    c2 = normalize_country_name(c2_raw)
    if c1 in geographic_neighbors and c2 not in geographic_neighbors[c1]:
        geographic_neighbors[c1].append(c2)

print(f"\n  Geographic neighbors (from LHO:hasGeographicNeighbor):")
for country, neighbors in geographic_neighbors.items():
    if neighbors:
        print(f"    {country} -> {neighbors}")
    else:
        print(f"    {country} -> [] (no land borders)")

# =============================================================================
# Step 5: Load Categorical Classes from Feature Builder
# =============================================================================

print("\n[Step 5] Loading categorical classes from feature builder...")

with open(OUTPUT_DIR / 'categorical_classes.pkl', 'rb') as f:
    categorical_classes = pickle.load(f)

# Get pathogens from data (should match ontology)
pathogens = categorical_classes['pathogen_classes']
data_countries = categorical_classes['country_classes']

print(f"  Pathogens from data: {pathogens}")
print(f"  Countries from data: {data_countries}")

# Verify alignment with ontology
all_ontology_pathogens = pathogen_groups['Viral'] + pathogen_groups['Bacterial']
missing_pathogens = set(pathogens) - set(all_ontology_pathogens)
if missing_pathogens:
    print(f"\n  WARNING: Pathogens in data but not in ontology: {missing_pathogens}")
else:
    print(f"\n  [OK] All pathogens in data are defined in ontology")

missing_countries = set(data_countries) - set(countries)
if missing_countries:
    print(f"  WARNING: Countries in data but not in ontology: {missing_countries}")
else:
    print(f"  [OK] All countries in data are defined in ontology")

# =============================================================================
# Step 6: Create Node Mapping (Country, Pathogen) -> Node ID
# =============================================================================

print("\n[Step 6] Creating node mapping...")

# Create nodes for all (Country, Pathogen) combinations
node_list = []
node_to_id = {}
id_to_node = {}

node_id = 0
for country in data_countries:
    for pathogen in pathogens:
        node_key = (country, pathogen)
        node_list.append(node_key)
        node_to_id[node_key] = node_id
        id_to_node[node_id] = node_key
        node_id += 1

num_nodes = len(node_list)

print(f"  Total nodes: {num_nodes}")
print(f"  Node structure: (Country, Pathogen)")
print(f"\n  Sample nodes:")
for i in range(min(5, num_nodes)):
    print(f"    Node {i}: {id_to_node[i]}")

# =============================================================================
# Step 7: Build Edge List (Ontology-Driven)
# =============================================================================

print("\n[Step 7] Building edge list from ontology relationships...")

edge_list = []

# -------------------------
# Edge Type 1: Geographic Adjacency (from LHO:hasGeographicNeighbor)
# -------------------------
print("\n  [7a] Geographic adjacency edges (LHO:hasGeographicNeighbor)...")

geo_edge_count = 0
for country1, neighbors in geographic_neighbors.items():
    for country2 in neighbors:
        # Only process if both countries are in data
        if country1 not in data_countries or country2 not in data_countries:
            continue

        # Connect same pathogen across neighboring countries
        for pathogen in pathogens:
            node1_key = (country1, pathogen)
            node2_key = (country2, pathogen)

            if node1_key in node_to_id and node2_key in node_to_id:
                node1 = node_to_id[node1_key]
                node2 = node_to_id[node2_key]

                # Bidirectional edges
                edge_list.append([node1, node2])
                #edge_list.append([node2, node1]) #Owl reasoning used now
                geo_edge_count += 1

print(f"      Geographic edges: {geo_edge_count}")

# -------------------------
# Edge Type 2: Pathogen Similarity (from LHO:causesDisease grouping)
# -------------------------
print("\n  [7b] Pathogen similarity edges (LHO:causesDisease grouping)...")

pathogen_edge_count = 0
for disease_type, group_pathogens in pathogen_groups.items():
    # Connect pathogens that cause the SAME disease type within each country
    for country in data_countries:
        # Get pathogens in this group that are also in data
        valid_pathogens = [p for p in group_pathogens if p in pathogens]

        for i, pathogen1 in enumerate(valid_pathogens):
            for pathogen2 in valid_pathogens[i+1:]:
                node1_key = (country, pathogen1)
                node2_key = (country, pathogen2)

                if node1_key in node_to_id and node2_key in node_to_id:
                    node1 = node_to_id[node1_key]
                    node2 = node_to_id[node2_key]

                    # Bidirectional edges
                    edge_list.append([node1, node2])
                    edge_list.append([node2, node1])
                    pathogen_edge_count += 2

print(f"      Pathogen similarity edges: {pathogen_edge_count}")
print(f"        Viral group: {pathogen_groups['Viral']}")
print(f"        Bacterial group: {pathogen_groups['Bacterial']}")

# -------------------------
# Edge Type 3: Self-Loops
# -------------------------
print("\n  [7c] Self-loop edges...")

self_loop_count = 0
for node_id in range(num_nodes):
    edge_list.append([node_id, node_id])
    self_loop_count += 1

print(f"      Self-loop edges: {self_loop_count}")

# -------------------------
# Convert to tensor
# -------------------------
edge_index = np.array(edge_list, dtype=np.int64).T
edge_index_tensor = torch.tensor(edge_index, dtype=torch.long)

total_edges = edge_index.shape[1]
print(f"\n  Total edges: {total_edges}")
print(f"    Geographic: {geo_edge_count}")
print(f"    Pathogen similarity: {pathogen_edge_count}")
print(f"    Self-loops: {self_loop_count}")

# =============================================================================
# Step 8: Save Graph Structure
# =============================================================================

print("\n[Step 8] Saving graph structure...")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Save as PyTorch tensor
graph_data = {
    # Basic structure
    'num_nodes': num_nodes,
    'edge_index': edge_index_tensor,

    # Node mappings
    'node_list': node_list,
    'node_to_id': node_to_id,
    'id_to_node': id_to_node,

    # Categories
    'countries': data_countries,
    'pathogens': pathogens,

    # Ontology metadata
    'ontology_source': 'LHO_GraphBuilder_Extension.ttl',
    'pathogen_groups': pathogen_groups,
    'geographic_neighbors': geographic_neighbors,

    # Disease type mapping (from ontology)
    'disease_types': {
        'ViralDisease': pathogen_groups['Viral'],
        'BacterialDisease': pathogen_groups['Bacterial']
    }
}

torch.save(graph_data, OUTPUT_DIR / 'graph_structure.pt')
print(f"  [OK] Saved: {OUTPUT_DIR / 'graph_structure.pt'}")

# Save node list as CSV
nodes_df = pd.DataFrame([
    {'node_id': i, 'country': id_to_node[i][0], 'pathogen': id_to_node[i][1]}
    for i in range(num_nodes)
])
nodes_df.to_csv(OUTPUT_DIR / 'graph_nodes.csv', index=False)
print(f"  [OK] Saved: {OUTPUT_DIR / 'graph_nodes.csv'}")

# Save edge list as CSV
edges_df = pd.DataFrame({
    'source': edge_index[0],
    'target': edge_index[1]
})
edges_df.to_csv(OUTPUT_DIR / 'graph_edges.csv', index=False)
print(f"  [OK] Saved: {OUTPUT_DIR / 'graph_edges.csv'}")

# =============================================================================
# Step 9: Print Summary
# =============================================================================

print("\n" + "="*80)
print("ONTOLOGY-DRIVEN GRAPH STRUCTURE COMPLETE")
print("="*80)

print(f"\n[Graph Summary]")
print(f"  Nodes: {num_nodes} (Country × Pathogen)")
print(f"  Edges: {total_edges}")
print(f"    - Geographic (LHO:hasGeographicNeighbor): {geo_edge_count}")
print(f"    - Pathogen Similarity (LHO:causesDisease): {pathogen_edge_count}")
print(f"    - Self-loops: {self_loop_count}")

print(f"\n[Ontology Source]")
print(f"  File: LHO_GraphBuilder_Extension.ttl")
print(f"  Pathogen groups derived from: LHO:causesDisease property")
print(f"  Geographic neighbors derived from: LHO:hasGeographicNeighbor property")

print(f"\n[Disease Classification (from Ontology)]")
print(f"  ViralDisease (AHOL:AHOL_0005015):")
for p in pathogen_groups['Viral']:
    print(f"    - {p}")
print(f"  BacterialDisease (AHOL:AHOL_0005012):")
for p in pathogen_groups['Bacterial']:
    print(f"    - {p}")

print(f"\n[Geographic Relationships (from Ontology)]")
for country, neighbors in geographic_neighbors.items():
    status = neighbors if neighbors else "No land borders (island)"
    print(f"  {country}: {status}")

print(f"\nFiles saved in: {OUTPUT_DIR}")
print("\n[NEXT STEP] Run train.py to train the GCN+GRU model")
print("="*80)
