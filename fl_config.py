"""
fl_config.py - Federated Learning Configuration

Configuration for FL experiments with 6 labs.
Same model architecture, same hyperparameters as centralized version.
"""

from pathlib import Path

# =============================================================================
# Directory Configuration
# =============================================================================

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / 'data'
ONTOLOGY_DIR = BASE_DIR / 'ontology'
FL_OUTPUT_DIR = BASE_DIR / 'fl_outputs'

# Lab-specific output directories
LAB_OUTPUT_DIRS = {
    lab_id: FL_OUTPUT_DIR / f'lab{lab_id}'
    for lab_id in range(1, 7)
}
GLOBAL_OUTPUT_DIR = FL_OUTPUT_DIR / 'global'

# =============================================================================
# Lab Configuration
# =============================================================================

# Lab to TTL file mapping
LAB_TTL_FILES = {
    1: 'RDFoutputCattleSampleLab1.ttl',
    2: 'RDFoutputCattleSampleLab2.ttl',
    3: 'RDFoutputCattleSampleLab3.ttl',
    4: 'RDFoutputCattleSampleLab4.ttl',
    5: 'RDFoutputCattleSampleLab5.ttl',
    6: 'RDFoutputCattleSampleLab6.ttl',
}

# Lab to country mapping (for reference)
LAB_COUNTRIES = {
    1: 'Belgium',
    2: 'Netherlands',
    3: 'Belgium',
    4: 'Belgium',
    5: 'Ireland',
    6: 'France',
}

# Number of labs
NUM_LABS = 6

# =============================================================================
# Federated Learning Hyperparameters
# =============================================================================

# Communication rounds (global iterations)
NUM_ROUNDS = 50

# Local training epochs per round
LOCAL_EPOCHS = 10

# Early stopping patience (based on global validation R2, tracked across communication rounds)
PATIENCE = 10

# Local early stopping patience (based on each lab's own local validation loss,
# tracked across local epochs within a single round). None disables it, so
# every round runs all local epochs.
LOCAL_PATIENCE = 3

# Minimum samples per lab to participate (skip labs with fewer samples)
MIN_SAMPLES_PER_LAB = 10

# =============================================================================
# Model Hyperparameters (Same as Centralized)
# =============================================================================

# GCN configuration
NUM_NODES = 28  # 4 countries x 7 pathogens
GCN_EMBED_DIM = 16

# GRU configuration
GRU_UNITS = 64
DROPOUT = 0.5

# Training configuration
BATCH_SIZE = 32
LEARNING_RATE = 0.001

# =============================================================================
# Feature Configuration (Same as Centralized)
# =============================================================================

# Sequence length for lookback
SEQUENCE_LENGTH = 12

# Minimum samples tested per aggregation group
MIN_TESTED = 5

# Feature dimension: AUTO-DETECTED from all labs
# 12 lookback + 2 seasonal + 4 country + 7 pathogen + 3 test + 6 breed + 6 sampletype = 40D
# NOTE: This value is now loaded dynamically from fl_outputs/global/categorical_classes.pkl
UNIVERSAL_DIM = None  # Will be set by load_global_categories()

# =============================================================================
# Global Categorical Classes (AUTO-DETECTED from all labs)
# =============================================================================

# NOTE: In Phase 1, categories are auto-detected by scanning all labs
# In Phase 2 (Solid Pods), the FL Server pre-defines these and shares with all Pods
# The actual values are loaded from fl_outputs/global/categorical_classes.pkl

GLOBAL_COUNTRIES = None
GLOBAL_PATHOGENS = None
GLOBAL_TESTS = None
GLOBAL_BREEDS = None
GLOBAL_SAMPLE_TYPES = None

# Global categorical classes dictionary (loaded dynamically)
GLOBAL_CATEGORICAL_CLASSES = None


def load_global_categories(pkl_path=None):
    """
    Load global categorical classes from the auto-detected pickle file.
    This ensures consistency between feature builder and FL training.

    Args:
        pkl_path: Optional override path to categorical_classes.pkl. Defaults to
                  fl_outputs/global/categorical_classes.pkl relative to this file.
    """
    global UNIVERSAL_DIM, GLOBAL_COUNTRIES, GLOBAL_PATHOGENS, GLOBAL_TESTS
    global GLOBAL_BREEDS, GLOBAL_SAMPLE_TYPES, GLOBAL_CATEGORICAL_CLASSES

    import pickle

    # Allow callers to supply a custom pkl path so the sidecar can
    # point this at its own output directory instead of the global directory.
    if pkl_path is None:
        pkl_path = GLOBAL_OUTPUT_DIR / 'categorical_classes.pkl'
    else:
        pkl_path = Path(pkl_path)

    if not pkl_path.exists():
        raise FileNotFoundError(
            f"Global categorical classes not found at {pkl_path}. "
            "Run feature_builder.py first to auto-detect categories."
        )

    with open(pkl_path, 'rb') as f:
        GLOBAL_CATEGORICAL_CLASSES = pickle.load(f)

    GLOBAL_COUNTRIES = GLOBAL_CATEGORICAL_CLASSES['country_classes']
    GLOBAL_PATHOGENS = GLOBAL_CATEGORICAL_CLASSES['pathogen_classes']
    GLOBAL_TESTS = GLOBAL_CATEGORICAL_CLASSES['test_classes']
    GLOBAL_BREEDS = GLOBAL_CATEGORICAL_CLASSES['breed_classes']
    GLOBAL_SAMPLE_TYPES = GLOBAL_CATEGORICAL_CLASSES['sample_classes']

    # Calculate feature dimension
    UNIVERSAL_DIM = (
        12 +  # lookback
        2 +   # seasonal
        len(GLOBAL_COUNTRIES) +
        len(GLOBAL_PATHOGENS) +
        len(GLOBAL_TESTS) +
        len(GLOBAL_BREEDS) +
        len(GLOBAL_SAMPLE_TYPES)
    )

    return UNIVERSAL_DIM


# =============================================================================
# Train/Val/Test Split Configuration
# =============================================================================

# Each lab uses a 60/20/20 split of its own available months.

# =============================================================================
# Solid Pod Configuration (Phase 2 - Future)
# =============================================================================

SOLID_POD_BASE_URL = "https://solidserver.bovi-analytics.com"

SOLID_POD_URLS = {
    1: f"{SOLID_POD_BASE_URL}/decide_lab1/",
    2: f"{SOLID_POD_BASE_URL}/decide_lab2/",
    3: f"{SOLID_POD_BASE_URL}/decide_lab3/",
    4: f"{SOLID_POD_BASE_URL}/decide_lab4/",
    5: f"{SOLID_POD_BASE_URL}/decide_lab5/",
    6: f"{SOLID_POD_BASE_URL}/decide_lab6/",
}

# =============================================================================
# Logging and Reproducibility
# =============================================================================

RANDOM_SEED = 42

# Verbose output during training
VERBOSE = True

# Save intermediate models
SAVE_CHECKPOINTS = True


def create_directories():
    """Create all output directories."""
    FL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    GLOBAL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for lab_dir in LAB_OUTPUT_DIRS.values():
        lab_dir.mkdir(parents=True, exist_ok=True)

    print(f"Created FL output directories in: {FL_OUTPUT_DIR}")


def from_env():
    """
    Load all FL config from environment variables with sensible defaults.

    Defaults are set for local per-lab simulation mode (each lab's own CSS on
    localhost:300{LAB_ID}, FL server on localhost:7071). Override any value by
    setting the corresponding environment variable before running.

    Environment variables:
        LAB_ID          Lab ID (default: 1)
        POD_URL         CSS resource URL for this lab's TTL data
                        (default: http://localhost:300{LAB_ID}/RDFoutputCattleSampleLab{LAB_ID}.ttl)
        ONTOLOGY_URL    Ontology RDF URL
                        (default: http://localhost:300{LAB_ID}/ontology/LiveStockHealthOntology.rdf)
        FL_SERVER_URL   Azure FL server base URL
                        (default: http://localhost:7071/api/fl_server)
        OUTPUT_DIR      Per-lab output directory
                        (default: fl_outputs/lab{LAB_ID} relative to this file)
        LOCAL_EPOCHS    Local training epochs per round (default: 10)
        POLL_INTERVAL   Polling interval in seconds when WebSocket unavailable (default: 300)
        FL_CONFIG_URL   Pod resource that signals FL participation (opt-in)
                        (default: <pod base URL>/fl/config.ttl)
        WEIGHT_EXCHANGE How trained weights reach the aggregator:
                        'pod'    - write weights into the pod, notify the server,
                                   server pulls them from the pod (default;
                                   pod-mediated, doi.org/10.1145/3589335.3651950)
                        'direct' - POST weights straight to the server
                                   (direct push, for comparison)
        CONTINUOUS_ROUNDS  0 (default) = event-driven: train once per data change.
                        N > 0 = async convergence mode: loop N rounds
                        (fetch global -> train -> submit) so the federation
                        converges, as in classic FedAvg (McMahan et al. 2017).
        ROUND_DELAY     Seconds to wait between async rounds (default 3).
        EARLY_STOP_PATIENCE  In convergence mode, stop a lab's loop when the
                        global model's val R2 (on this lab's data) has not
                        improved for this many consecutive rounds. Matches the
                        baseline's early stopping and prevents over-training.
                        0 = disabled (run all CONTINUOUS_ROUNDS). Default 10.

    Returns:
        dict with keys: lab_id, pod_url, ontology_url, fl_server_url, output_dir,
                        global_output_dir, local_epochs, poll_interval,
                        fl_config_url, pod_base_url, weight_exchange
    """
    import os
    from urllib.parse import urlparse

    lab_id = int(os.environ.get('LAB_ID', '1'))

    # LAB_ID drives the pod URL default so only one env var is needed per lab.
    default_pod_url = (
        f'http://localhost:300{lab_id}'
        f'/RDFoutputCattleSampleLab{lab_id}.ttl'
    )
    pod_url = os.environ.get('POD_URL', default_pod_url)

    # The pod owner's opt-in signal lives IN the pod
    # at <pod base>/fl/config.ttl (pods are storage by default; the FL agent
    # only runs for pods whose owner published this resource). Override with
    # FL_CONFIG_URL if the activation resource lives elsewhere.
    parsed = urlparse(pod_url)
    pod_base_url = f'{parsed.scheme}://{parsed.netloc}'
    default_fl_config_url = f'{pod_base_url}/fl/config.ttl'

    # OUTPUT_DIR defaults to fl_outputs/lab{N} next to this file, so scripts
    # work without environment variables.
    output_dir = Path(
        os.environ.get('OUTPUT_DIR', str(FL_OUTPUT_DIR / f'lab{lab_id}'))
    )

    return {
        'lab_id': lab_id,
        'pod_url': pod_url,
        'fl_config_url': os.environ.get('FL_CONFIG_URL', default_fl_config_url),
        'pod_base_url': pod_base_url,
        # 'pod' = pod-mediated exchange (default), 'direct' = push straight to the server.
        'weight_exchange': os.environ.get('WEIGHT_EXCHANGE', 'pod').lower(),
        # 0 = event-driven (train on data change); N>0 = run N async
        # convergence rounds so the global model converges (classic FedAvg).
        'continuous_rounds': int(os.environ.get('CONTINUOUS_ROUNDS', '0')),
        'round_delay': float(os.environ.get('ROUND_DELAY', '3')),
        'early_stop_patience': int(os.environ.get('EARLY_STOP_PATIENCE', '10')),
        'ontology_url': os.environ.get(
            'ONTOLOGY_URL',
            f'http://localhost:300{lab_id}/ontology/LiveStockHealthOntology.rdf',
        ),
        'fl_server_url': os.environ.get(
            'FL_SERVER_URL',
            'http://localhost:7071/api/fl_server',
        ),
        'output_dir': output_dir,
        # global_output_dir is always one level above output_dir - shared across labs.
        'global_output_dir': output_dir.parent / 'global',
        'local_epochs': int(os.environ.get('LOCAL_EPOCHS', str(LOCAL_EPOCHS))),
        'local_early_stop_patience': (
            None if os.environ.get('LOCAL_PATIENCE', str(LOCAL_PATIENCE)).lower() in ('none', '0', '')
            else int(os.environ.get('LOCAL_PATIENCE', str(LOCAL_PATIENCE)))
        ),
        'poll_interval': int(os.environ.get('POLL_INTERVAL', '300')),
        # Accept '1', 'true', or 'yes' (case-insensitive) as truthy.
    }


if __name__ == "__main__":
    print("="*60)
    print("FEDERATED LEARNING CONFIGURATION")
    print("="*60)

    print(f"\n[Directories]")
    print(f"  Base: {BASE_DIR}")
    print(f"  Data: {DATA_DIR}")
    print(f"  FL Output: {FL_OUTPUT_DIR}")

    print(f"\n[Labs]")
    for lab_id, ttl_file in LAB_TTL_FILES.items():
        print(f"  Lab {lab_id}: {ttl_file} ({LAB_COUNTRIES[lab_id]})")

    print(f"\n[FL Hyperparameters]")
    print(f"  Communication Rounds: {NUM_ROUNDS}")
    print(f"  Local Epochs: {LOCAL_EPOCHS}")
    print(f"  Patience: {PATIENCE}")

    print(f"\n[Model Hyperparameters]")
    print(f"  GCN: {NUM_NODES} nodes -> {GCN_EMBED_DIM}D embeddings")
    print(f"  GRU: {GRU_UNITS} units, dropout={DROPOUT}")
    print(f"  Batch size: {BATCH_SIZE}")
    print(f"  Learning rate: {LEARNING_RATE}")

    print(f"\n[Global Categories]")
    print(f"  Countries: {GLOBAL_COUNTRIES}")
    print(f"  Pathogens: {GLOBAL_PATHOGENS}")
    print(f"  Tests: {GLOBAL_TESTS}")
    print(f"  Breeds: {GLOBAL_BREEDS}")
    print(f"  SampleTypes: {GLOBAL_SAMPLE_TYPES}")

    # Create directories
    create_directories()

    print("="*60)
