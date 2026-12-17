"""
feature_builder.py - Feature Engineering for Hybrid GCN+GRU Model (FL VERSION)

Fetches TTL data from Solid Pods, aggregates data, creates features with ONTOLOGY-BASED dimension
Aggregation: Country + Pathogen + Breed + SampleType + DiagnosticTest
Filter: Tested >= 5

Usage:
    python feature_builder.py --lab 1
    python feature_builder.py --lab 2 --pod-url https://... --ontology-url https://...

Data Source: Solid Pods (fetched via HTTP)
Ontology Source: Solid Pod (fetched via HTTP)
"""

import pandas as pd
import numpy as np
from pathlib import Path
from rdflib import Graph, Namespace, RDF, RDFS
import pickle
from datetime import datetime
from tqdm import tqdm
import argparse
import requests

# Set random seed for reproducibility
np.random.seed(42)

BASE_DIR = Path(__file__).parent
FL_OUTPUT_DIR = BASE_DIR / 'fl_outputs'
GLOBAL_OUTPUT_DIR = FL_OUTPUT_DIR / 'global'

# =============================================================================
# SOLID POD CONFIGURATION
# =============================================================================

# Solid Pod Authentication (for private pods)
# The sidecar fetches pod data through an authenticated session (solid_auth.py).
SOLID_AUTH_HEADERS = {
    # For authenticated Solid Pods, use OAuth2/OIDC tokens:
    # "Authorization": "Bearer <ACCESS_TOKEN_FROM_SOLID_IDP>",
    # "Content-Type": "application/ld+json"
    #
    # Token can be obtained from Solid Identity Provider (IDP):
    # - https://solidcommunity.net/.well-known/openid-configuration
    # - https://login.inrupt.com/.well-known/openid-configuration
    #
    # These static headers are only used when no session is passed.
}

# Solid Pod URLs for each lab's TTL data
LAB_POD_URLS = {
    1: 'https://solidserver.bovi-analytics.com/decide_fl_lab1/RDFoutputCattleSampleLab1.ttl',
    2: 'https://solidserver.bovi-analytics.com/decide_fl_lab2/RDFoutputCattleSampleLab2.ttl',
    3: 'https://solidserver.bovi-analytics.com/decide_fl_lab3/RDFoutputCattleSampleLab3.ttl',
    4: 'https://solidserver.bovi-analytics.com/decide_fl_lab4/RDFoutputCattleSampleLab4.ttl',
    5: 'https://solidserver.bovi-analytics.com/decide_fl_lab5/RDFoutputCattleSampleLab5.ttl',
    6: 'https://solidserver.bovi-analytics.com/decide_fl_lab6/RDFoutputCattleSampleLab6.ttl',
}

# Ontology URL on Solid Pod
DEFAULT_ONTOLOGY_URL = 'https://solidserver.bovi-analytics.com/ontology/LiveStockHealthOntology.rdf'

LAB_COUNTRIES = {
    1: 'Belgium',
    2: 'Netherlands',
    3: 'Belgium',
    4: 'Belgium',
    5: 'Ireland',
    6: 'France',
}

# =============================================================================
# Country Name Normalization
# =============================================================================

def normalize_country_name(name):
    """Normalize country names to standard format with space."""
    if name == 'TheNetherlands':
        return 'The Netherlands'
    return name


# Global categories (populated from ontology)
GLOBAL_COUNTRIES = None
GLOBAL_PATHOGENS = None
GLOBAL_TESTS = None
GLOBAL_BREEDS = None
GLOBAL_SAMPLE_TYPES = None
FEATURE_DIM = None

# =============================================================================
# ADAPTIVE LOOKBACK CONFIGURATION
# =============================================================================
STANDARD_LOOKBACK = 12
MIN_MONTHS_FOR_STANDARD = 13
REDUCED_LOOKBACK = 6
MIN_MONTHS_FOR_REDUCED = 7
ABSOLUTE_MIN_MONTHS = 7


def fetch_ttl_from_pod(pod_url, auth_token=None,
                       http=None):  # authenticated session (Solid-OIDC/DPoP)
    """
    Fetch TTL data from Solid Pod and parse it.
    Returns DataFrame with columns: Date, Country, Pathogen, Breed, SampleType, DiagnosticTest, Result

    Args:
        pod_url: Solid Pod URL for TTL data
        auth_token: Optional OAuth2 bearer token for authenticated pods
        http: Optional requests-like session (e.g. solid_auth.SolidSession) that
              attaches WebID authentication to the request. Defaults to plain requests.
    """
    # The session carries the agent's WebID credentials; plain
    # requests is the anonymous fallback for unprotected pods.
    http = http or requests

    print(f"    Fetching from: {pod_url}")

    # Prepare headers for Solid Pod authentication
    headers = {"Accept": "text/turtle"}
    if auth_token:
        headers["Authorization"] = f"Bearer {auth_token}"
        print(f"    [Auth] Using authenticated access (Bearer token)")
    elif http is not requests:
        print(f"    [Auth] Using authenticated access (WebID/DPoP session)")
    else:
        print(f"    [Auth] Anonymous access")

    response = http.get(pod_url, headers=headers, timeout=120)
    response.raise_for_status()
    print(f"    Fetched: {len(response.text):,} bytes")

    LHO = Namespace("http://www.purl.org/decide/LiveStockHealthOnto/LHO#")
    RDF_NS = Namespace("http://www.w3.org/1999/02/22-rdf-syntax-ns#")

    g = Graph()
    g.parse(data=response.text, format='turtle')

    all_samples = []

    for sample in g.subjects(RDF_NS.type, LHO.CattleSample):
        sample_data = {}

        for pred, obj in g.predicate_objects(subject=sample):
            prop_name = str(pred).split('#')[-1]
            value = str(obj).split('#')[-1]

            if 'date' in prop_name.lower() or prop_name == 'hasDate':
                value = value.split('^')[0]

            sample_data[prop_name] = value

        if all(k in sample_data for k in ['hasDate', 'hasCountry', 'hasPathogen', 'hasResult']):
            all_samples.append(sample_data)

    df = pd.DataFrame(all_samples)

    if len(df) == 0:
        return df

    df = df.rename(columns={
        'hasDate': 'Date',
        'hasCountry': 'Country',
        'hasPathogen': 'Pathogen',
        'hasBreed': 'Breed',
        'hasSampleType': 'SampleType',
        'hasDiagnosticTest': 'DiagnosticTest',
        'hasResult': 'Result'
    })

    df['Date'] = pd.to_datetime(df['Date'], format='%d/%m/%Y', errors='coerce')
    df['Result'] = pd.to_numeric(df['Result'], errors='coerce')
    df = df.dropna(subset=['Date', 'Result'])
    df['Result'] = df['Result'].astype(int)

    # Fill missing
    df['Breed'] = df['Breed'].fillna('Missing')
    df['SampleType'] = df['SampleType'].fillna('Missing')
    df['DiagnosticTest'] = df['DiagnosticTest'].fillna('Missing')

    # Normalize country names
    df['Country'] = df['Country'].apply(normalize_country_name)

    return df


def fetch_categories_from_ontology(ontology_url, species="Cattle", auth_token=None,
                                   http=None):  # authenticated session
    """
    Fetch ontology from Solid Pod and query species-specific categorical values.

    Args:
        ontology_url: Solid Pod URL for ontology RDF file
        species: Species to filter categories for (default: "Cattle")
        auth_token: Optional OAuth2 bearer token for authenticated pods
    """
    global GLOBAL_COUNTRIES, GLOBAL_PATHOGENS, GLOBAL_TESTS, GLOBAL_BREEDS, GLOBAL_SAMPLE_TYPES, FEATURE_DIM

    print("="*80)
    print(f"FETCHING ONTOLOGY FOR {species.upper()}-SPECIFIC CATEGORIES")
    print("="*80)
    print(f"\n  [WHY?] In Horizontal Federated Learning, all labs must have IDENTICAL")
    print(f"         feature dimensions. Without ontology, each lab would have different")
    print(f"         categories (e.g., Lab1 has 5 pathogens, Lab2 has 4), making model")
    print(f"         aggregation impossible. The ontology provides a GLOBAL vocabulary.")

    print(f"\n  Fetching ontology from: {ontology_url}")

    # Optional authenticated session, same pattern as fetch_ttl_from_pod.
    http = http or requests

    # Prepare headers for Solid Pod authentication
    headers = {"Accept": "application/rdf+xml"}
    if auth_token:
        headers["Authorization"] = f"Bearer {auth_token}"
        print(f"  [Auth] Using authenticated access (Bearer token)")
    elif http is not requests:
        print(f"  [Auth] Using authenticated access (WebID/DPoP session)")
    else:
        print(f"  [Auth] Anonymous access")

    response = http.get(ontology_url, headers=headers, timeout=60)
    response.raise_for_status()

    g = Graph()
    g.parse(data=response.text, format='xml')
    print(f"  Ontology fetched: {len(g)} triples")

    # Define namespaces
    LHO = Namespace("http://www.purl.org/decide/LiveStockHealthOnto/LHO#")

    def query_category(category_class_uri, category_name):
        """Query ontology for individuals of a category that affect the specified species."""
        query = f"""
        PREFIX LHO: <http://www.purl.org/decide/LiveStockHealthOnto/LHO#>
        PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
        PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>

        SELECT DISTINCT ?individual ?label WHERE {{
            ?individual rdf:type <{category_class_uri}> .
            ?individual LHO:affectsSpecies LHO:{species} .
            OPTIONAL {{ ?individual rdfs:label ?label }}
        }}
        """
        results = g.query(query)

        individual_names = {}
        for row in results:
            individual_uri = str(row.individual)
            if individual_uri in individual_names:
                continue

            if '#' in individual_uri:
                local_name = individual_uri.split('#')[-1]
            else:
                local_name = individual_uri.split('/')[-1]

            if row.label and str(row.label).strip():
                name = str(row.label).strip()
            else:
                name = local_name

            name = name.title() if name.islower() else name
            name = normalize_country_name(name)
            individual_names[individual_uri] = name

        individuals = list(individual_names.values())
        print(f"  {category_name}: {len(individuals)} found - {individuals}")
        return individuals

    print(f"\n  Querying {species}-specific categories via SPARQL...")

    CLASS_URIS = {
        'Pathogen': 'http://www.purl.org/decide#Pathogen',
        'SampleType': 'http://www.purl.org/decide#SampleType',
        'Breed': 'http://www.purl.org/decide/LiveStockHealthOnto/LHO#Breed',
        'DiagnosticTest': 'http://www.purl.org/decide/LiveStockHealthOnto/LHO#DiagnosticTest',
        'Country': 'http://purl.obolibrary.org/obo/NCIT_C25464'
    }

    all_pathogens = query_category(CLASS_URIS['Pathogen'], "Pathogens")
    all_breeds = query_category(CLASS_URIS['Breed'], "Breeds")
    all_sample_types = query_category(CLASS_URIS['SampleType'], "SampleTypes")
    all_tests = query_category(CLASS_URIS['DiagnosticTest'], "DiagnosticTests")
    all_countries = query_category(CLASS_URIS['Country'], "Countries")

    GLOBAL_COUNTRIES = sorted(list(set(all_countries)))
    GLOBAL_PATHOGENS = sorted(list(set(all_pathogens)))
    GLOBAL_TESTS = sorted(list(set(all_tests)))
    GLOBAL_BREEDS = sorted(list(set(all_breeds)))
    GLOBAL_SAMPLE_TYPES = sorted(list(set(all_sample_types)))

    FEATURE_DIM = 12 + 2 + len(GLOBAL_COUNTRIES) + len(GLOBAL_PATHOGENS) + len(GLOBAL_TESTS) + len(GLOBAL_BREEDS) + len(GLOBAL_SAMPLE_TYPES)

    print(f"\n" + "-"*60)
    print(f"ONTOLOGY-BASED GLOBAL CATEGORIES ({species}):")
    print(f"-"*60)
    print(f"  Countries ({len(GLOBAL_COUNTRIES)}):    {GLOBAL_COUNTRIES}")
    print(f"  Pathogens ({len(GLOBAL_PATHOGENS)}):    {GLOBAL_PATHOGENS}")
    print(f"  Tests ({len(GLOBAL_TESTS)}):        {GLOBAL_TESTS}")
    print(f"  Breeds ({len(GLOBAL_BREEDS)}):       {GLOBAL_BREEDS}")
    print(f"  SampleTypes ({len(GLOBAL_SAMPLE_TYPES)}):  {GLOBAL_SAMPLE_TYPES}")
    print(f"-"*60)
    ontology_dim = len(GLOBAL_COUNTRIES) + len(GLOBAL_PATHOGENS) + len(GLOBAL_TESTS) + len(GLOBAL_BREEDS) + len(GLOBAL_SAMPLE_TYPES)
    print(f"  FEATURE DIMENSION: {FEATURE_DIM}D")
    print(f"    = 12D (lookback) + 2D (seasonal) + {ontology_dim}D (ontology)")
    print(f"    = 12D + 2D + {len(GLOBAL_COUNTRIES)}+{len(GLOBAL_PATHOGENS)}+{len(GLOBAL_TESTS)}+{len(GLOBAL_BREEDS)}+{len(GLOBAL_SAMPLE_TYPES)} (Country+Pathogen+Test+Breed+SampleType)")
    print("="*80)

    return {
        'country_classes': GLOBAL_COUNTRIES,
        'pathogen_classes': GLOBAL_PATHOGENS,
        'test_classes': GLOBAL_TESTS,
        'breed_classes': GLOBAL_BREEDS,
        'sample_classes': GLOBAL_SAMPLE_TYPES,
        'feature_dim': FEATURE_DIM
    }


def build_features_for_lab(lab_id, pod_url=None, ontology_url=None,
                           output_dir=None,  # override where feature arrays are written
                           http=None):       # authenticated session for pod access
    """
    Build features for a single lab by fetching data from Solid Pod.

    Args:
        lab_id: Lab ID (1-6)
        pod_url: Solid Pod URL for TTL data (uses default if None)
        ontology_url: Ontology URL (uses default if None)
        output_dir: Override output directory. Defaults to fl_outputs/lab{lab_id}.
    """
    # Use the provided directory, or the default fl_outputs/lab{lab_id}.
    OUTPUT_DIR = Path(output_dir) if output_dir else FL_OUTPUT_DIR / f'lab{lab_id}'
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Use default URLs if not provided
    pod_url = pod_url or LAB_POD_URLS.get(lab_id)
    ontology_url = ontology_url or DEFAULT_ONTOLOGY_URL

    print("="*80)
    print(f"FEATURE BUILDER - LAB {lab_id}")
    print(f"Pod URL: {pod_url}")
    print("="*80)

    # ============================================================================
    # Step 1: Fetch TTL from Solid Pod
    # ============================================================================

    print("\n[Step 1] Fetching TTL data from Solid Pod...")

    df = fetch_ttl_from_pod(pod_url, http=http)

    if len(df) == 0:
        print(f"  WARNING: No samples found for Lab {lab_id}")
        return None

    print(f"\n  Total samples parsed: {len(df):,}")
    print(f"  Date range: {df['Date'].min()} to {df['Date'].max()}")
    print(f"  Positive samples: {df['Result'].sum():,} ({df['Result'].mean():.1%})")

    # ============================================================================
    # Step 2: Aggregate by Month + Country + Pathogen + Breed + SampleType + Test
    # ============================================================================

    print("\n[Step 2] Aggregating data...")

    df['YearMonth'] = df['Date'].dt.to_period('M').dt.to_timestamp()

    aggregated = df.groupby([
        'YearMonth', 'Country', 'Pathogen', 'Breed', 'SampleType', 'DiagnosticTest'
    ]).agg({
        'Result': ['sum', 'count']
    }).reset_index()

    aggregated.columns = ['YearMonth', 'Country', 'Pathogen', 'Breed', 'SampleType',
                         'DiagnosticTest', 'Positive', 'Tested']

    aggregated['Prevalence'] = aggregated['Positive'] / aggregated['Tested']

    print(f"  Aggregated records: {len(aggregated):,}")

    # Filter: Tested >= 5
    print("\n  Applying filter: Tested >= 5")
    before_filter = len(aggregated)
    aggregated = aggregated[aggregated['Tested'] >= 5].copy()
    print(f"  Before: {before_filter:,} -> After: {len(aggregated):,}")

    if len(aggregated) == 0:
        print(f"  WARNING: No samples remain after filtering for Lab {lab_id}")
        return None

    # Save aggregated data
    aggregated.to_csv(OUTPUT_DIR / 'aggregated_data.csv', index=False)

    # ============================================================================
    # Step 3: Determine ADAPTIVE LOOKBACK
    # ============================================================================

    unique_months = sorted(aggregated['YearMonth'].unique())
    n_months = len(unique_months)

    print(f"\n[Step 3] Checking data availability...")
    print(f"  Unique months: {n_months}")

    if n_months >= MIN_MONTHS_FOR_STANDARD:
        lookback = STANDARD_LOOKBACK
        print(f"  Using STANDARD {lookback}-month lookback")
    elif n_months >= MIN_MONTHS_FOR_REDUCED:
        lookback = REDUCED_LOOKBACK
        print(f"  Using REDUCED {lookback}-month lookback")
    else:
        print(f"  [SKIP] Only {n_months} months - need at least {ABSOLUTE_MIN_MONTHS}")
        return {'lab_id': lab_id, 'n_train': 0, 'n_val': 0, 'n_test': 0, 'lookback': 0}

    # ============================================================================
    # Step 4: Build Features
    # ============================================================================

    print(f"\n[Step 4] Building {FEATURE_DIM}D features...")

    aggregated = aggregated.sort_values('YearMonth').reset_index(drop=True)

    countries = GLOBAL_COUNTRIES
    pathogens = GLOBAL_PATHOGENS
    tests = GLOBAL_TESTS
    breeds = GLOBAL_BREEDS
    sample_types = GLOBAL_SAMPLE_TYPES

    def one_hot_encode(value, categories):
        onehot = np.zeros(len(categories))
        if value in categories:
            onehot[categories.index(value)] = 1.0
        return onehot

    group_cols = ['Country', 'Pathogen', 'Breed', 'SampleType', 'DiagnosticTest']
    aggregated = aggregated.sort_values(group_cols + ['YearMonth'])

    sequences = []
    targets = []
    metadata = []

    for group_key, group_df in tqdm(aggregated.groupby(group_cols), desc="  Processing groups"):
        group_df = group_df.sort_values('YearMonth').reset_index(drop=True)

        if len(group_df) < lookback + 1:
            continue

        for i in range(lookback, len(group_df)):
            lookback_values = group_df.iloc[i-lookback:i]['Prevalence'].values

            if len(lookback_values) < STANDARD_LOOKBACK:
                padding = np.zeros(STANDARD_LOOKBACK - len(lookback_values))
                lookback_values = np.concatenate([padding, lookback_values])

            target = group_df.iloc[i]['Prevalence']
            current_row = group_df.iloc[i]
            month = current_row['YearMonth'].month

            sin_month = np.sin(2 * np.pi * month / 12)
            cos_month = np.cos(2 * np.pi * month / 12)

            features = np.concatenate([
                lookback_values,
                [sin_month, cos_month],
                one_hot_encode(current_row['Country'], countries),
                one_hot_encode(current_row['Pathogen'], pathogens),
                one_hot_encode(current_row['DiagnosticTest'], tests),
                one_hot_encode(current_row['Breed'], breeds),
                one_hot_encode(current_row['SampleType'], sample_types)
            ])

            sequences.append(features)
            targets.append(target)
            metadata.append({
                'YearMonth': current_row['YearMonth'],
                'Country': current_row['Country'],
                'Pathogen': current_row['Pathogen'],
                'Breed': current_row['Breed'],
                'SampleType': current_row['SampleType'],
                'DiagnosticTest': current_row['DiagnosticTest'],
                'Tested': current_row['Tested'],
                'Positive': current_row['Positive'],
                'Lookback': lookback
            })

    if len(sequences) == 0:
        print(f"  WARNING: No valid sequences for Lab {lab_id}")
        return {'lab_id': lab_id, 'n_train': 0, 'n_val': 0, 'n_test': 0, 'lookback': lookback}

    sequences = np.array(sequences, dtype=np.float32)
    targets = np.array(targets, dtype=np.float32)
    metadata_df = pd.DataFrame(metadata)

    print(f"  Total sequences: {len(sequences):,}")
    print(f"  Feature dimension: {sequences.shape[1]}D")

    # ============================================================================
    # Step 5: Train/Val/Test Split (60/20/20)
    # ============================================================================

    print(f"\n[Step 5] Creating 60/20/20 split...")

    target_months = sorted(metadata_df['YearMonth'].unique())
    n_target_months = len(target_months)

    train_end_idx = int(n_target_months * 0.6)
    val_end_idx = int(n_target_months * 0.8)

    train_months = target_months[:train_end_idx]
    val_months = target_months[train_end_idx:val_end_idx]
    test_months = target_months[val_end_idx:]

    train_mask = metadata_df['YearMonth'].isin(train_months)
    val_mask = metadata_df['YearMonth'].isin(val_months)
    test_mask = metadata_df['YearMonth'].isin(test_months)

    X_train, y_train = sequences[train_mask], targets[train_mask]
    X_val, y_val = sequences[val_mask], targets[val_mask]
    X_test, y_test = sequences[test_mask], targets[test_mask]

    meta_train = metadata_df[train_mask].reset_index(drop=True)
    meta_val = metadata_df[val_mask].reset_index(drop=True)
    meta_test = metadata_df[test_mask].reset_index(drop=True)

    print(f"  Train: {len(X_train):,} | Val: {len(X_val):,} | Test: {len(X_test):,}")

    # ============================================================================
    # Step 6: Save Data
    # ============================================================================

    np.save(OUTPUT_DIR / 'X_train.npy', X_train)
    np.save(OUTPUT_DIR / 'X_val.npy', X_val)
    np.save(OUTPUT_DIR / 'X_test.npy', X_test)
    np.save(OUTPUT_DIR / 'y_train.npy', y_train)
    np.save(OUTPUT_DIR / 'y_val.npy', y_val)
    np.save(OUTPUT_DIR / 'y_test.npy', y_test)

    meta_train.to_csv(OUTPUT_DIR / 'meta_train.csv', index=False)
    meta_val.to_csv(OUTPUT_DIR / 'meta_val.csv', index=False)
    meta_test.to_csv(OUTPUT_DIR / 'meta_test.csv', index=False)

    categorical_classes = {
        'country_classes': countries,
        'pathogen_classes': pathogens,
        'test_classes': tests,
        'breed_classes': breeds,
        'sample_classes': sample_types
    }
    with open(OUTPUT_DIR / 'categorical_classes.pkl', 'wb') as f:
        pickle.dump(categorical_classes, f)

    print("\n" + "="*80)
    print(f"LAB {lab_id} COMPLETE - {len(sequences):,} sequences, {FEATURE_DIM}D features")
    print("="*80)

    return {
        'lab_id': lab_id,
        'n_train': len(X_train),
        'n_val': len(X_val),
        'n_test': len(X_test),
        'lookback': lookback
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='FL Feature Builder - Fetches from Solid Pods')
    parser.add_argument('--lab', type=int, choices=range(1, 7), required=True,
                       help='Lab ID (1-6) to build features for')
    parser.add_argument('--pod-url', type=str,
                       help='Custom Solid Pod URL for TTL data')
    parser.add_argument('--ontology-url', type=str, default=DEFAULT_ONTOLOGY_URL,
                       help=f'Ontology URL (default: {DEFAULT_ONTOLOGY_URL})')
    args = parser.parse_args()

    # Setup global categories from ontology
    GLOBAL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fetch_categories_from_ontology(args.ontology_url)

    # Save global categories
    categorical_classes = {
        'country_classes': GLOBAL_COUNTRIES,
        'pathogen_classes': GLOBAL_PATHOGENS,
        'test_classes': GLOBAL_TESTS,
        'breed_classes': GLOBAL_BREEDS,
        'sample_classes': GLOBAL_SAMPLE_TYPES,
        'feature_dim': FEATURE_DIM
    }
    with open(GLOBAL_OUTPUT_DIR / 'categorical_classes.pkl', 'wb') as f:
        pickle.dump(categorical_classes, f)

    # Build features for specified lab
    build_features_for_lab(args.lab, pod_url=args.pod_url, ontology_url=args.ontology_url)
