"""
graph_builder.py - Ontology-Driven Graph Structure Builder (FL VERSION)

Fetches ontology from Solid Pod and derives:
1. Pathogen groups (Viral/Bacterial) via LHO:causesDisease property
2. Geographic neighbors via LHO:hasGeographicNeighbor property

Graph Structure:
- Nodes: Countries x Pathogens
- Edge Types:
  1. Geographic adjacency (from LHO:hasGeographicNeighbor)
  2. Pathogen similarity (from LHO:causesDisease grouping)
  3. Self-loops (all nodes)

Usage:
    python graph_builder.py
    python graph_builder.py --ontology-url https://...
"""

import numpy as np
import pandas as pd
import torch
from pathlib import Path
import pickle
import argparse
import requests
from rdflib import Graph, Namespace, RDF, RDFS, OWL
from owlrl import DeductiveClosure, RDFS_OWLRL_Semantics

np.random.seed(42)

BASE_DIR = Path(__file__).parent
FL_OUTPUT_DIR = BASE_DIR / 'fl_outputs'
OUTPUT_DIR = FL_OUTPUT_DIR / 'global'

# Default ontology URL on Solid Pod
DEFAULT_ONTOLOGY_URL = 'https://solidserver.bovi-analytics.com/ontology/LiveStockHealthOntology.rdf'


def normalize_country_name(name):
    """Normalize country names between ontology and data formats."""
    if name == 'TheNetherlands':
        return 'The Netherlands'
    return name


def build_graph(ontology_url=None,
                output_dir=None,  # override where graph files are read/written
                http=None):       # authenticated session for pod access
    """
    Build graph structure by fetching ontology from Solid Pod.

    Args:
        ontology_url: URL for the ontology RDF file. Defaults to DEFAULT_ONTOLOGY_URL.
        output_dir: Directory to read categorical_classes.pkl from and write graph files
                    to. Defaults to fl_outputs/global relative to this file.
        http: Optional requests-like session (e.g. solid_auth.SolidSession) that
              attaches WebID authentication. Defaults to plain requests.
    """
    ontology_url = ontology_url or DEFAULT_ONTOLOGY_URL
    # Local alias so the rest of the function uses save_dir instead of
    # the module-level OUTPUT_DIR, without breaking the module-level default.
    save_dir = Path(output_dir) if output_dir else OUTPUT_DIR
    # Anonymous fallback keeps the manual pipeline working unchanged.
    http = http or requests

    print("="*80)
    print("ONTOLOGY-DRIVEN GRAPH BUILDER (FL VERSION)")
    print(f"Ontology URL: {ontology_url}")
    print("="*80)

    # =========================================================================
    # Step 1: Fetch Ontology from Solid Pod
    # =========================================================================

    print("\n[Step 1] Fetching ontology from Solid Pod...")

    response = http.get(ontology_url, timeout=60)
    response.raise_for_status()
    print(f"  Fetched: {len(response.text):,} bytes")

    # Define namespaces
    LHO = Namespace("http://www.purl.org/decide/LiveStockHealthOnto/LHO#")
    AHOL = Namespace("http://opendata.inra.fr/AHOL/")

    g = Graph()
    g.parse(data=response.text, format='xml')

    print(f"  Triples before reasoning: {len(g)}")
    DeductiveClosure(RDFS_OWLRL_Semantics).expand(g)
    print(f"  Triples after reasoning: {len(g)}")

    # =========================================================================
    # Step 2: Query Pathogen Groups (LHO:causesDisease)
    # =========================================================================

    print("\n[Step 2] Querying pathogen groups...")

    # Viral pathogens
    viral_query = """
        PREFIX LHO: <http://www.purl.org/decide/LiveStockHealthOnto/LHO#>
        PREFIX AHOL: <http://opendata.inra.fr/AHOL/>
        SELECT ?pathogen WHERE {
            ?pathogen LHO:causesDisease AHOL:AHOL_0005015 .
        }
    """
    viral_results = g.query(viral_query)
    viral_pathogens = [str(row[0]).split('#')[-1] for row in viral_results]

    # Bacterial pathogens
    bacterial_query = """
        PREFIX LHO: <http://www.purl.org/decide/LiveStockHealthOnto/LHO#>
        PREFIX AHOL: <http://opendata.inra.fr/AHOL/>
        SELECT ?pathogen WHERE {
            ?pathogen LHO:causesDisease AHOL:AHOL_0005012 .
        }
    """
    bacterial_results = g.query(bacterial_query)
    bacterial_pathogens = [str(row[0]).split('#')[-1] for row in bacterial_results]

    pathogen_groups = {
        'Viral': sorted(viral_pathogens),
        'Bacterial': sorted(bacterial_pathogens)
    }

    print(f"  Viral: {pathogen_groups['Viral']}")
    print(f"  Bacterial: {pathogen_groups['Bacterial']}")

    # =========================================================================
    # Step 3: Query Cattle-specific Countries
    # =========================================================================

    print("\n[Step 3] Querying Cattle-specific countries...")

    countries_query = """
        PREFIX NCIT: <http://purl.obolibrary.org/obo/>
        PREFIX LHO: <http://www.purl.org/decide/LiveStockHealthOnto/LHO#>
        SELECT ?country WHERE {
            ?country a NCIT:NCIT_C25464 .
            ?country LHO:affectsSpecies LHO:Cattle .
        }
    """
    countries_results = g.query(countries_query)
    countries_raw = [str(row[0]).split('#')[-1] for row in countries_results]
    countries = sorted(list(set([normalize_country_name(c) for c in countries_raw])))

    print(f"  Countries: {countries}")

    # =========================================================================
    # Step 4: Query Geographic Neighbors
    # =========================================================================

    print("\n[Step 4] Querying geographic neighbors...")

    geo_query = """
        PREFIX LHO: <http://www.purl.org/decide/LiveStockHealthOnto/LHO#>
        SELECT ?country1 ?country2 WHERE {
            ?country1 LHO:hasGeographicNeighbor ?country2 .
        }
    """
    geo_results = g.query(geo_query)

    geographic_neighbors = {c: [] for c in countries}
    for row in geo_results:
        c1 = normalize_country_name(str(row[0]).split('#')[-1])
        c2 = normalize_country_name(str(row[1]).split('#')[-1])
        if c1 in geographic_neighbors and c2 not in geographic_neighbors[c1]:
            geographic_neighbors[c1].append(c2)

    for country, neighbors in geographic_neighbors.items():
        print(f"  {country} -> {neighbors if neighbors else '(no land borders)'}")

    # =========================================================================
    # Step 5: Load Categorical Classes from Feature Builder
    # =========================================================================

    print("\n[Step 5] Loading categorical classes...")

    save_dir.mkdir(parents=True, exist_ok=True)
    categorical_classes_file = save_dir / 'categorical_classes.pkl'

    if categorical_classes_file.exists():
        with open(categorical_classes_file, 'rb') as f:
            categorical_classes = pickle.load(f)
        print(f"  Loaded from: {categorical_classes_file}")
    else:
        print(f"  ERROR: {categorical_classes_file} not found!")
        print(f"  Run feature_builder.py first.")
        return None

    pathogens = categorical_classes['pathogen_classes']
    data_countries = categorical_classes['country_classes']

    print(f"  Pathogens: {pathogens}")
    print(f"  Countries: {data_countries}")

    # =========================================================================
    # Step 6: Create Node Mapping
    # =========================================================================

    print("\n[Step 6] Creating node mapping...")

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

    # =========================================================================
    # Step 7: Build Edge List
    # =========================================================================

    print("\n[Step 7] Building edge list...")

    edge_list = []

    # Geographic adjacency edges
    geo_edge_count = 0
    for country1, neighbors in geographic_neighbors.items():
        for country2 in neighbors:
            if country1 not in data_countries or country2 not in data_countries:
                continue
            for pathogen in pathogens:
                node1 = node_to_id.get((country1, pathogen))
                node2 = node_to_id.get((country2, pathogen))
                if node1 is not None and node2 is not None:
                    edge_list.append([node1, node2])
                    #edge_list.append([node2, node1])
                    geo_edge_count += 1  

    print(f"  Geographic edges: {geo_edge_count}")

    # Pathogen similarity edges
    pathogen_edge_count = 0
    for disease_type, group_pathogens in pathogen_groups.items():
        for country in data_countries:
            valid_pathogens = [p for p in group_pathogens if p in pathogens]
            for i, p1 in enumerate(valid_pathogens):
                for p2 in valid_pathogens[i+1:]:
                    node1 = node_to_id.get((country, p1))
                    node2 = node_to_id.get((country, p2))
                    if node1 is not None and node2 is not None:
                        edge_list.append([node1, node2])
                        edge_list.append([node2, node1])
                        pathogen_edge_count += 2

    print(f"  Pathogen similarity edges: {pathogen_edge_count}")

    # Self-loops
    for nid in range(num_nodes):
        edge_list.append([nid, nid])

    print(f"  Self-loop edges: {num_nodes}")

    # Convert to tensor
    edge_index = np.array(edge_list, dtype=np.int64).T
    edge_index_tensor = torch.tensor(edge_index, dtype=torch.long)

    total_edges = edge_index.shape[1]
    print(f"  Total edges: {total_edges}")

    # =========================================================================
    # Step 8: Save Graph Structure
    # =========================================================================

    graph_data = {
        'num_nodes': num_nodes,
        'edge_index': edge_index_tensor,
        'node_list': node_list,
        'node_to_id': node_to_id,
        'id_to_node': id_to_node,
        'countries': data_countries,
        'pathogens': pathogens,
        'ontology_source': ontology_url,
        'pathogen_groups': pathogen_groups,
        'geographic_neighbors': geographic_neighbors,
    }

    torch.save(graph_data, save_dir / 'graph_structure.pt')

    # Save as CSV
    nodes_df = pd.DataFrame([
        {'node_id': i, 'country': id_to_node[i][0], 'pathogen': id_to_node[i][1]}
        for i in range(num_nodes)
    ])
    nodes_df.to_csv(save_dir / 'graph_nodes.csv', index=False)

    edges_df = pd.DataFrame({'source': edge_index[0], 'target': edge_index[1]})
    edges_df.to_csv(save_dir / 'graph_edges.csv', index=False)

    # =========================================================================
    # Summary
    # =========================================================================

    print("\n" + "="*80)
    print("GRAPH STRUCTURE COMPLETE")
    print("="*80)
    print(f"  Nodes: {num_nodes}")
    print(f"  Edges: {total_edges}")
    print(f"    - {geo_edge_count} geographic edges (bidirectional from OWL reasoner)")
    print(f"    - {pathogen_edge_count} pathogen similarity edges")
    print(f"    - {num_nodes} self-loops")
    print(f"  Ontology: {ontology_url}")
    print(f"\n[NEXT] Starting FL simulation...")
    print("="*80)

    return graph_data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Graph Builder - Fetches ontology from Solid Pod')
    parser.add_argument('--ontology-url', type=str, default=DEFAULT_ONTOLOGY_URL,
                       help=f'Ontology URL (default: {DEFAULT_ONTOLOGY_URL})')
    args = parser.parse_args()

    build_graph(ontology_url=args.ontology_url)
