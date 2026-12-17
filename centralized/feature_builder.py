"""
feature_builder.py - Feature Engineering for Hybrid GCN+GRU Model (LHO Ontology Version)

Parses TTL files, aggregates data, creates 40D features
Aggregation: Country + Pathogen + Breed + SampleType + DiagnosticTest
Filter: Tested >= 5

NOTE: Lag features REMOVED to prevent data leakage!

UPDATED: Now queries LiveStockHealthOntology.rdf for categories (same as FL module)
         This ensures consistent category encoding across all modules.

This version is compatible with the ontology-driven graph_builder.py
"""

import pandas as pd
import numpy as np
from pathlib import Path
from rdflib import Graph, Namespace, RDF, RDFS
import pickle
from datetime import datetime
from tqdm import tqdm

# Set random seed for reproducibility
np.random.seed(42)

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / 'data'
OUTPUT_DIR = BASE_DIR / 'outputs'
ONTOLOGY_FILE = BASE_DIR.parent / 'ontology.rdf'   # the repo's LHO (same file the FL pods serve)


# ============================================================================
# Ontology-Based Category Detection (Same as FL Module)
# ============================================================================

def normalize_country_name(name):
    """Normalize country names to standard format with space."""
    if name == 'TheNetherlands':
        return 'The Netherlands'
    return name


def query_ontology_for_categories(species="Cattle"):
    """
    Query the Livestock Health Ontology (LHO) to get species-specific categorical values.
    This ensures consistent encoding across all modules (LSTM, GCN, FL).

    Same implementation as FL module for consistency.

    CENTRALIZED vs FEDERATED LEARNING - KEY DIFFERENCE:
    =====================================================
    - CENTRALIZED (this module): All data is pooled together, so we could technically
      detect categories from data. However, we use ONTOLOGY to ensure:
      1. Consistent encoding across all modules (LSTM, GCN, FL)
      2. Future-proof: new categories added to ontology are automatically included
      3. Semantic validation: only valid categories defined in ontology are used

    - FEDERATED LEARNING: Each lab only sees its own local data, so they CANNOT
      detect global categories from data. They MUST query the shared ontology to:
      1. Ensure all labs use the SAME feature encoding (critical for FedAvg)
      2. Handle missing categories in local data (zero-padded in feature vector)
      3. Enable labs to join/leave federation without breaking model compatibility

    Args:
        species: Species to filter categories for (default: "Cattle")

    Returns:
        Dictionary with categorical classes and feature dimension.
    """
    print("="*80)
    print(f"QUERYING ONTOLOGY FOR {species.upper()}-SPECIFIC CATEGORIES")
    print("="*80)

    print(f"\n  Loading ontology: {ONTOLOGY_FILE.name}...")

    g = Graph()
    g.parse(str(ONTOLOGY_FILE), format='xml')

    print(f"  Ontology loaded: {len(g)} triples")

    # SPARQL query template to get individuals of a class that affect a specific species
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

        # Extract individual names - prefer label over local name (URI fragment)
        individual_names = {}

        for row in results:
            individual_uri = str(row.individual)

            if individual_uri in individual_names:
                continue

            # Get local name (after # or last /)
            if '#' in individual_uri:
                local_name = individual_uri.split('#')[-1]
            else:
                local_name = individual_uri.split('/')[-1]

            # Prefer label if available, otherwise use local name
            if row.label and str(row.label).strip():
                name = str(row.label).strip()
            else:
                name = local_name

            # Standardize: Title case for consistency
            name = name.title() if name.islower() else name

            # Normalize country names
            name = normalize_country_name(name)

            individual_names[individual_uri] = name

        individuals = list(individual_names.values())
        print(f"  {category_name}: {len(individuals)} found - {individuals}")
        return individuals

    print(f"\n  Querying {species}-specific categories via SPARQL...")

    # Class URIs for each category (based on ontology structure)
    CLASS_URIS = {
        'Pathogen': 'http://www.purl.org/decide#Pathogen',
        'SampleType': 'http://www.purl.org/decide#SampleType',
        'Breed': 'http://www.purl.org/decide/LiveStockHealthOnto/LHO#Breed',
        'DiagnosticTest': 'http://www.purl.org/decide/LiveStockHealthOnto/LHO#DiagnosticTest',
        'Country': 'http://purl.obolibrary.org/obo/NCIT_C25464'
    }

    # Query each category from ontology
    all_pathogens = query_category(CLASS_URIS['Pathogen'], "Pathogens")
    all_breeds = query_category(CLASS_URIS['Breed'], "Breeds")
    all_sample_types = query_category(CLASS_URIS['SampleType'], "SampleTypes")
    all_tests = query_category(CLASS_URIS['DiagnosticTest'], "DiagnosticTests")
    all_countries = query_category(CLASS_URIS['Country'], "Countries")

    # Sort for consistent ordering
    countries = sorted(list(set(all_countries)))
    pathogens = sorted(list(set(all_pathogens)))
    tests = sorted(list(set(all_tests)))
    breeds = sorted(list(set(all_breeds)))
    sample_types = sorted(list(set(all_sample_types)))

    # Calculate feature dimension
    feature_dim = 12 + 2 + len(countries) + len(pathogens) + len(tests) + len(breeds) + len(sample_types)

    print(f"\n" + "-"*60)
    print(f"ONTOLOGY-BASED CATEGORIES ({species}):")
    print(f"-"*60)
    print(f"  Countries ({len(countries)}):    {countries}")
    print(f"  Pathogens ({len(pathogens)}):    {pathogens}")
    print(f"  Tests ({len(tests)}):        {tests}")
    print(f"  Breeds ({len(breeds)}):       {breeds}")
    print(f"  SampleTypes ({len(sample_types)}):  {sample_types}")
    print(f"-"*60)
    print(f"  FEATURE DIMENSION: {feature_dim}D")
    print("="*80)

    return {
        'country_classes': countries,
        'pathogen_classes': pathogens,
        'test_classes': tests,
        'breed_classes': breeds,
        'sample_classes': sample_types,
        'feature_dim': feature_dim
    }


print("="*80)
print("HYBRID GCN+GRU FEATURE BUILDER (LHO Ontology Version)")
print("="*80)

# ============================================================================
# Step 1: Parse TTL Files
# ============================================================================

print("\n[Step 1] Parsing TTL files...")

def parse_ttl_files(data_dir):
    """
    Parse all TTL files and extract sample data

    Returns:
        DataFrame with columns: Date, Country, Pathogen, Breed,
                               SampleType, DiagnosticTest, Result
    """
    all_samples = []

    ttl_files = list(data_dir.glob('*.ttl'))
    print(f"  Found {len(ttl_files)} TTL files")

    # Define correct namespace
    LHO = Namespace("http://www.purl.org/decide/LiveStockHealthOnto/LHO#")
    RDF_NS = Namespace("http://www.w3.org/1999/02/22-rdf-syntax-ns#")

    for ttl_file in tqdm(ttl_files, desc="  Parsing"):
        g = Graph()
        g.parse(str(ttl_file), format='turtle')

        # Find all CattleSample instances
        for sample in g.subjects(RDF_NS.type, LHO.CattleSample):
            sample_data = {}

            # Extract all properties
            for pred, obj in g.predicate_objects(subject=sample):
                # Get property name (last part after #)
                prop_name = str(pred).split('#')[-1]

                # Get value (last part after #)
                value = str(obj).split('#')[-1]

                # Handle dates - remove datatype suffix if present
                if 'date' in prop_name.lower() or prop_name == 'hasDate':
                    value = value.split('^')[0]

                sample_data[prop_name] = value

            # Only keep if has essential fields
            if all(k in sample_data for k in ['hasDate', 'hasCountry', 'hasPathogen', 'hasResult']):
                all_samples.append(sample_data)

    # Convert to DataFrame
    df = pd.DataFrame(all_samples)

    # Rename columns
    df = df.rename(columns={
        'hasDate': 'Date',
        'hasCountry': 'Country',
        'hasPathogen': 'Pathogen',
        'hasBreed': 'Breed',
        'hasSampleType': 'SampleType',
        'hasDiagnosticTest': 'DiagnosticTest',
        'hasResult': 'Result'
    })

    # Parse date (TTL dates are in DD/MM/YYYY format!)
    df['Date'] = pd.to_datetime(df['Date'], format='%d/%m/%Y', errors='coerce')

    # Convert Result to numeric
    df['Result'] = pd.to_numeric(df['Result'], errors='coerce')

    # Remove rows with missing Date or Result
    df = df.dropna(subset=['Date', 'Result'])

    # Convert Result to int
    df['Result'] = df['Result'].astype(int)

    # Standardize categorical fields
    df['DiagnosticTest'] = df['DiagnosticTest'].str.title()  # 'culture' → 'Culture', 'pcr' → 'Pcr', 'nps' → 'Nps'
    df['Breed'] = df['Breed'].str.title()
    df['SampleType'] = df['SampleType'].str.title()

    # Standardize DiagnosticTest: 'Pcr' → 'PCR', 'Nps' → 'NPS' (keep Culture proper case)
    df['DiagnosticTest'] = df['DiagnosticTest'].replace({'Pcr': 'PCR', 'Nps': 'NPS'})

    # Standardize SampleType: 'Bal' → 'BAL' (acronym should be uppercase)
    df['SampleType'] = df['SampleType'].replace({'Bal': 'BAL'})

    # Standardize Country names: 'TheNetherlands' → 'The Netherlands'
    df['Country'] = df['Country'].apply(normalize_country_name)

    # Fill missing categorical fields
    df['Breed'] = df['Breed'].fillna('Missing')
    df['SampleType'] = df['SampleType'].fillna('Missing')
    df['DiagnosticTest'] = df['DiagnosticTest'].fillna('Missing')

    print(f"\n  Standardized DiagnosticTest: Culture, NPS, PCR (3 classes)")

    print(f"\n  Total samples parsed: {len(df):,}")
    print(f"  Date range: {df['Date'].min()} to {df['Date'].max()}")
    print(f"  Positive samples: {df['Result'].sum():,} ({df['Result'].mean():.1%})")

    return df

# Parse TTL files
df = parse_ttl_files(DATA_DIR)

# ============================================================================
# Step 2: Aggregate by Month + Country + Pathogen + Breed + SampleType + Test
# ============================================================================

print("\n[Step 2] Aggregating data...")

# Extract YearMonth
df['YearMonth'] = df['Date'].dt.to_period('M').dt.to_timestamp()

# Aggregate
print("  Aggregating by: Country + Pathogen + Breed + SampleType + DiagnosticTest")
aggregated = df.groupby([
    'YearMonth', 'Country', 'Pathogen', 'Breed', 'SampleType', 'DiagnosticTest'
]).agg({
    'Result': ['sum', 'count']
}).reset_index()

aggregated.columns = ['YearMonth', 'Country', 'Pathogen', 'Breed', 'SampleType',
                     'DiagnosticTest', 'Positive', 'Tested']

# Calculate Positive Sample Rate (stored in the 'Prevalence' column)
# Positive Sample Rate = Positive / Tested (represents test positivity, not true population prevalence)
aggregated['Prevalence'] = aggregated['Positive'] / aggregated['Tested']

print(f"  Aggregated records: {len(aggregated):,}")

# Filter: Tested >= 5
print("\n  Applying filter: Tested >= 5")
before_filter = len(aggregated)
aggregated = aggregated[aggregated['Tested'] >= 5].copy()
after_filter = len(aggregated)
print(f"  Before filter: {before_filter:,}")
print(f"  After filter: {after_filter:,}")
print(f"  Filtered out: {before_filter - after_filter:,} ({(before_filter - after_filter)/before_filter:.1%})")

# Save aggregated data
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
aggregated.to_csv(OUTPUT_DIR / 'aggregated_data.csv', index=False)
print(f"\n  [OK] Saved: {OUTPUT_DIR / 'aggregated_data.csv'}")

# ============================================================================
# Step 3: Build 40D Features (NO LAG FEATURES - Prevents Data Leakage)
# ============================================================================

print("\n[Step 3] Building 40D features (NO lag features)...")

# Sort by date
aggregated = aggregated.sort_values('YearMonth').reset_index(drop=True)

# Get categories from ONTOLOGY (same as FL module for consistency)
ontology_categories = query_ontology_for_categories(species="Cattle")
countries = ontology_categories['country_classes']
pathogens = ontology_categories['pathogen_classes']
tests = ontology_categories['test_classes']
breeds = ontology_categories['breed_classes']
sample_types = ontology_categories['sample_classes']
FEATURE_DIM = ontology_categories['feature_dim']

print(f"\n  Categories (from ontology):")
print(f"    Countries: {len(countries)} - {countries}")
print(f"    Pathogens: {len(pathogens)} - {pathogens}")
print(f"    Tests: {len(tests)} - {tests}")
print(f"    Breeds: {len(breeds)} - {breeds}")
print(f"    SampleTypes: {len(sample_types)} - {sample_types}")
print(f"    Feature Dimension: {FEATURE_DIM}D")

# Build sequences with 12-month lookback (NO lag features)
print("\n  Building sequences (12-month lookback, NO lag features)...")
group_cols = ['Country', 'Pathogen', 'Breed', 'SampleType', 'DiagnosticTest']

aggregated = aggregated.sort_values(['Country', 'Pathogen', 'Breed', 'SampleType',
                                     'DiagnosticTest', 'YearMonth'])

sequence_length = 12
sequences = []
targets = []
metadata = []

for group_key, group_df in tqdm(aggregated.groupby(group_cols), desc="  Processing groups"):
    group_df = group_df.sort_values('YearMonth').reset_index(drop=True)

    # Need at least 13 months (12 for lookback + 1 for target)
    if len(group_df) < sequence_length + 1:
        continue

    for i in range(sequence_length, len(group_df)):
        # 12-month lookback
        lookback = group_df.iloc[i-sequence_length:i]['Prevalence'].values

        # Target (next month)
        target = group_df.iloc[i]['Prevalence']

        # Current month info
        current_row = group_df.iloc[i]
        month = current_row['YearMonth'].month

        # Seasonal features
        sin_month = np.sin(2 * np.pi * month / 12)
        cos_month = np.cos(2 * np.pi * month / 12)

        # One-hot encoding
        def one_hot_encode(value, categories):
            onehot = np.zeros(len(categories))
            if value in categories:
                idx = categories.index(value)
                onehot[idx] = 1.0
            return onehot

        country_onehot = one_hot_encode(current_row['Country'], countries)
        pathogen_onehot = one_hot_encode(current_row['Pathogen'], pathogens)
        test_onehot = one_hot_encode(current_row['DiagnosticTest'], tests)
        breed_onehot = one_hot_encode(current_row['Breed'], breeds)
        sample_onehot = one_hot_encode(current_row['SampleType'], sample_types)

        # Build 40D feature vector (NO lag features)
        features = np.concatenate([
            lookback,  # 12D
            [sin_month, cos_month],  # 2D
            country_onehot,  # 4D
            pathogen_onehot,  # 7D
            test_onehot,  # 3D
            breed_onehot,  # 6D
            sample_onehot  # 5D
        ])  # Total: 40D (12+2+4+7+3+6+5)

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
            'Positive': current_row['Positive']
        })

sequences = np.array(sequences, dtype=np.float32)
targets = np.array(targets, dtype=np.float32)
metadata_df = pd.DataFrame(metadata)

print(f"\n  Total sequences: {len(sequences):,}")
print(f"  Feature dimension: {sequences.shape[1]}D (12 lookback + 2 seasonal + 26 categorical, NO lag features)")

# ============================================================================
# Step 4: Time-based Train/Val/Test Split (60/20/20, NO GAPS)
# ============================================================================
#
# Data Range: Jan 2016 - May 2025 (2016 used for lookback only)
# Sequences: Jan 2017 - May 2025 (~100 months)
#
# Split Strategy (60/20/20):
#   - Train (60%): Jan 2017 - Dec 2021 (60 months)
#   - Val (20%):   Jan 2022 - Aug 2023 (20 months)
#   - Test (20%):  Sep 2023 - May 2025 (20 months)
#
# NO GAPS between splits - algorithm only uses past data (12-month lookback)
# NO lag features - prevents data leakage
#
# ============================================================================

print("\n[Step 4] Creating 60/20/20 train/val/test split (NO GAPS)...")

train_end = pd.Timestamp("2021-12-31")
val_end = pd.Timestamp("2023-08-31")

train_mask = metadata_df['YearMonth'] <= train_end
val_mask = (metadata_df['YearMonth'] > train_end) & (metadata_df['YearMonth'] <= val_end)
test_mask = metadata_df['YearMonth'] > val_end

X_train = sequences[train_mask]
y_train = targets[train_mask]
meta_train = metadata_df[train_mask].reset_index(drop=True)

X_val = sequences[val_mask]
y_val = targets[val_mask]
meta_val = metadata_df[val_mask].reset_index(drop=True)

X_test = sequences[test_mask]
y_test = targets[test_mask]
meta_test = metadata_df[test_mask].reset_index(drop=True)

print(f"\n  Train: {len(X_train):,} samples (Jan 2017 - Dec 2021)")
print(f"    Date range: {meta_train['YearMonth'].min()} to {meta_train['YearMonth'].max()}")
print(f"  Val:   {len(X_val):,} samples (Jan 2022 - Aug 2023, NO GAP!)")
print(f"    Date range: {meta_val['YearMonth'].min()} to {meta_val['YearMonth'].max()}")
print(f"  Test:  {len(X_test):,} samples (Sep 2023 - May 2025)")
print(f"    Date range: {meta_test['YearMonth'].min()} to {meta_test['YearMonth'].max()}")

# ============================================================================
# Step 5: Save All Data
# ============================================================================

print("\n[Step 5] Saving data...")

# Save features and targets
np.save(OUTPUT_DIR / 'X_train_universal.npy', X_train)
np.save(OUTPUT_DIR / 'X_val_universal.npy', X_val)
np.save(OUTPUT_DIR / 'X_test_universal.npy', X_test)

np.save(OUTPUT_DIR / 'y_train_universal.npy', y_train)
np.save(OUTPUT_DIR / 'y_val_universal.npy', y_val)
np.save(OUTPUT_DIR / 'y_test_universal.npy', y_test)

# Save metadata
meta_train.to_csv(OUTPUT_DIR / 'meta_train_universal.csv', index=False)
meta_val.to_csv(OUTPUT_DIR / 'meta_val_universal.csv', index=False)
meta_test.to_csv(OUTPUT_DIR / 'meta_test_universal.csv', index=False)

# Save categorical classes
categorical_classes = {
    'country_classes': countries,
    'pathogen_classes': pathogens,
    'test_classes': tests,
    'breed_classes': breeds,
    'sample_classes': sample_types
}

with open(OUTPUT_DIR / 'categorical_classes.pkl', 'wb') as f:
    pickle.dump(categorical_classes, f)

print(f"\n  [OK] Saved features: X_train/val/test_universal.npy")
print(f"  [OK] Saved targets: y_train/val/test_universal.npy")
print(f"  [OK] Saved metadata: meta_train/val/test_universal.csv")
print(f"  [OK] Saved classes: categorical_classes.pkl")

# Print summary
print("\n" + "="*80)
print("FEATURE ENGINEERING COMPLETE")
print("="*80)
print(f"\nData Summary:")
print(f"  Total sequences: {len(sequences):,}")
print(f"  Feature dimension: 40D (12 lookback + 2 seasonal + 26 categorical, NO lag features)")
print(f"  Train/Val/Test: {len(X_train)}/{len(X_val)}/{len(X_test)}")
print(f"\nCategories:")
print(f"  Countries: {len(countries)}")
print(f"  Pathogens: {len(pathogens)}")
print(f"  Tests: {len(tests)}")
print(f"  Breeds: {len(breeds)}")
print(f"  SampleTypes: {len(sample_types)}")
print(f"\nFiles saved in: {OUTPUT_DIR}")
print("\n[NEXT STEP] Run graph_builder.py to create ontology-driven graph structure")
print("="*80)
