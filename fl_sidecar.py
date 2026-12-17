"""
fl_sidecar.py - Persistent Sidecar Process for Ontology-Driven FL

Runs colocated with a CSS (Solid Community Server) instance on each lab's
machine. On startup and on each data change notification it:
  1. Rebuilds local features from the lab's pod (data never leaves the machine)
  2. Fetches the current global model weights from the Azure FL server
  3. Trains the local model
  4. Submits only the updated weights back to the Azure FL server

Notification modes (tried in order):
  1. CSS WebSocket (Solid Notifications Protocol) - event-driven, preferred
  2. HTTP polling with ETag change detection - fallback if WebSocket unavailable

Configuration via environment variables (see fl_config.from_env() for full list):
  LAB_ID, POD_URL, ONTOLOGY_URL, FL_SERVER_URL, OUTPUT_DIR,
  LOCAL_EPOCHS, POLL_INTERVAL

Usage:
  python fl_sidecar.py
  LAB_ID=3 POD_URL=http://localhost:3003/... python fl_sidecar.py
"""

import asyncio
import base64
import io
import json
import logging
import os
import pickle
import re
import time
from pathlib import Path

import numpy as np
import requests
import torch

# Cap PyTorch CPU threads per sidecar. When several labs run on one
# host (local testing), unbounded threads make every lab grab all cores and
# thrash, starving the larger labs. Bounding threads per container lets all
# labs progress at an even pace - closer to the real deployment where each
# lab has its own machine. No effect on single-lab or GPU runs.
_threads = int(os.environ.get('TORCH_THREADS', '0'))
if _threads > 0:
    torch.set_num_threads(_threads)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [sidecar] %(levelname)s %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
)
log = logging.getLogger('sidecar')

# ANSI colors for headline log lines (Docker/PowerShell terminals render
# these; set NO_COLOR=1 to disable). Green = success, yellow = state change,
# cyan = identity/round events, red = leaving the federation,
# magenta = joining/rejoining the federation (kept distinct from green so the
# join event pops out instead of blending with the other success logs).
if os.environ.get('NO_COLOR'):
    GRN = YLW = CYN = RED = MAG = RST = ''
else:
    GRN, YLW, CYN, RED, MAG, RST = ('\033[92m', '\033[93m', '\033[96m',
                                    '\033[91m', '\033[95m', '\033[0m')


# ---------------------------------------------------------------------------
# Weight serialisation helpers
# Matches the encoding used by fl_server.py so weights are interchangeable.
# ---------------------------------------------------------------------------

def _encode_weights(state_dict):
    """Pack a PyTorch state dict into a base64 string for HTTP transport."""
    buf = io.BytesIO()
    np.savez_compressed(buf, **{k: v.cpu().numpy() for k, v in state_dict.items()})
    return base64.b64encode(buf.getvalue()).decode()


def _decode_weights(b64):
    """Unpack a base64 string received from the FL server into a state dict."""
    buf = io.BytesIO(base64.b64decode(b64))
    data = np.load(buf, allow_pickle=True)
    return {k: torch.from_numpy(data[k]) for k in data.files}


# ---------------------------------------------------------------------------
# Sidecar
# ---------------------------------------------------------------------------

class Sidecar:

    def __init__(self):
        # Load all config from environment variables via from_env().
        # This is the only place config is read - no hardcoded paths or URLs.
        from fl_config import from_env
        cfg = from_env()

        self.lab_id            = cfg['lab_id']
        self.pod_url           = cfg['pod_url']
        self.fl_config_url     = cfg['fl_config_url']  # opt-in signal resource
        self.pod_base_url      = cfg['pod_base_url']
        self.weight_exchange   = cfg['weight_exchange']  # 'pod' or 'direct'
        # Where this lab publishes its trained weights inside its pod.
        self.weights_url       = f"{self.pod_base_url}/fl/weights.b64"
        self.weights_meta_url  = f"{self.pod_base_url}/fl/status.ttl"
        self.ontology_url      = cfg['ontology_url']
        self.fl_server_url     = cfg['fl_server_url']
        self.output_dir        = cfg['output_dir']        # per-lab feature arrays
        self.global_output_dir = cfg['global_output_dir'] # shared graph + categories
        self.local_epochs      = cfg['local_epochs']
        self.local_early_stop_patience = cfg.get('local_early_stop_patience')  # None = off (always run all local epochs)
        self.poll_interval     = cfg['poll_interval']
        self.continuous_rounds = cfg['continuous_rounds']  # 0 = event-driven
        self.round_delay       = cfg['round_delay']        # delay between rounds
        self.early_stop_patience = cfg['early_stop_patience']  # 0 = off

        self._last_etag  = None  # baseline ETag for polling change detection
        self._graph_data = None  # in-memory cache so ontology is only fetched once
        self._fl_active  = None  # last known activation state (None = unknown)
        self._round      = 0     # local round counter (this lab's completed rounds)

        # Authenticate as this lab's agent WebID if credentials are
        # available (FL_IDENTITIES_FILE, written by setup_identities.py).
        # self.http exposes get/head/put/post like the requests module, but
        # attaches a Solid-OIDC access token + DPoP proof to every call.
        # Without credentials it falls back to plain anonymous requests so
        # the sidecar still runs against an unprotected CSS (and unit tests
        # that patch fl_sidecar.requests keep working).
        self.http = requests
        self.agent_webid = None
        ident_file = os.environ.get('FL_IDENTITIES_FILE', '')
        if ident_file and Path(ident_file).exists():
            try:
                with open(ident_file) as f:
                    ids = json.load(f)
                me = ids['labs'][str(self.lab_id)]
                from solid_auth import SolidSession
                self.http = SolidSession(me['idp'], me['id'], me['secret'])
                self.agent_webid = me['webId']
            except Exception as e:
                log.warning(f"Identities file unusable ({e}) - running anonymous")

        log.info(f"Lab {self.lab_id} sidecar starting")
        log.info(f"  Pod URL:       {self.pod_url}")
        log.info(f"  FL config URL: {self.fl_config_url}")
        log.info(f"  Ontology URL:  {self.ontology_url}")
        log.info(f"  FL server:     {self.fl_server_url}")
        log.info(f"  Output dir:    {self.output_dir}")
        log.info(f"  Local epochs:  {self.local_epochs}"
                 + (f" (local early stop patience={self.local_early_stop_patience})" if self.local_early_stop_patience else ""))
        log.info(f"  Poll interval: {self.poll_interval}s")
        log.info(f"  Weight mode:   {self.weight_exchange} "
                 f"({'pod-mediated, server pulls from pod' if self.weight_exchange == 'pod' else 'direct push to server'})")
        log.info(f"  Auth:          "
                 f"{'WebID ' + self.agent_webid if self.agent_webid else 'anonymous (no identities file)'}")

    # -----------------------------------------------------------------------
    # Setup helpers
    # -----------------------------------------------------------------------

    def _ensure_categories(self):
        """
        Populate feature_builder's module-level category globals.

        The globals (GLOBAL_COUNTRIES, GLOBAL_PATHOGENS, ...) must be set before
        build_features_for_lab() runs - it reads them to build one-hot vectors.
        On first run we fetch from the ontology and cache to disk; subsequent
        calls just load the cache.
        """
        import feature_builder as fb
        from feature_builder import fetch_categories_from_ontology

        cat_pkl = self.global_output_dir / 'categorical_classes.pkl'

        if cat_pkl.exists():
            # Fast path: load from the on-disk cache written on first run.
            with open(cat_pkl, 'rb') as f:
                cats = pickle.load(f)
            fb.GLOBAL_COUNTRIES    = cats['country_classes']
            fb.GLOBAL_PATHOGENS    = cats['pathogen_classes']
            fb.GLOBAL_TESTS        = cats['test_classes']
            fb.GLOBAL_BREEDS       = cats['breed_classes']
            fb.GLOBAL_SAMPLE_TYPES = cats['sample_classes']
            fb.FEATURE_DIM         = cats.get('feature_dim')
            log.info("Categories loaded from cache")
        else:
            # First run: fetch from ontology, then save so future runs skip this.
            log.info("Fetching categories from ontology (first run)...")
            self.global_output_dir.mkdir(parents=True, exist_ok=True)
            cats = fetch_categories_from_ontology(self.ontology_url, http=self.http)
            with open(cat_pkl, 'wb') as f:
                pickle.dump(cats, f)
            log.info("Categories fetched and cached")

    def _ensure_graph(self):
        """
        Return the graph structure, building it from the ontology if needed.

        Cached in self._graph_data so the ontology is only fetched once per
        process lifetime. Delete graph_structure.pt to force a rebuild.
        """
        if self._graph_data is not None:
            # Already loaded this session - skip disk and network entirely.
            return self._graph_data

        graph_path = self.global_output_dir / 'graph_structure.pt'
        if graph_path.exists():
            self._graph_data = torch.load(graph_path, weights_only=False)
            log.info(
                f"Graph loaded from cache: "
                f"{self._graph_data['num_nodes']} nodes, "
                f"{self._graph_data['edge_index'].shape[1]} edges"
            )
        else:
            # First run: build the graph from the ontology, then cache it.
            log.info("Building graph from ontology...")
            from graph_builder import build_graph
            self._graph_data = build_graph(
                ontology_url=self.ontology_url,
                output_dir=self.global_output_dir,  # write graph files here, not next to the source
                http=self.http,  # fetch the ontology as the agent's WebID
            )

        return self._graph_data

    def _rebuild_features(self):
        """
        Fetch fresh TTL data from the local pod and write feature arrays to disk.

        Raw cattle data never leaves this machine - only the feature arrays
        written to output_dir are used downstream, and those stay local too.
        """
        from feature_builder import build_features_for_lab

        log.info(f"[Lab {self.lab_id}] Fetching data from pod and rebuilding features...")
        return build_features_for_lab(
            lab_id=self.lab_id,
            pod_url=self.pod_url,
            ontology_url=self.ontology_url,
            output_dir=self.output_dir,  # write to the sidecar's own directory, not the default
            http=self.http,  # fetch pod data as the agent's WebID
        )

    # -----------------------------------------------------------------------
    # FL server communication
    # -----------------------------------------------------------------------

    def _fetch_global_weights(self):
        """
        Download the current global model weights from the Azure FL server.
        Returns None silently if the server is unreachable or has no weights yet;
        the caller falls back to random initialisation in that case.
        """
        try:
            resp = requests.get(
                f"{self.fl_server_url}?action=get_global", timeout=60
            )
            resp.raise_for_status()
            result = resp.json()
            if result.get('success') and result.get('weights'):
                return _decode_weights(result['weights'])
        except Exception as e:
            log.warning(f"Could not fetch global weights: {e}")
        return None

    def _submit_weights(self, weights, n_samples, metrics):
        """
        Send locally trained weights to the FL server.

        Retries up to three times with increasing back-off (10s, 20s) so a
        transient network blip doesn't silently discard a completed training round.
        """
        payload = {
            'lab_id':    self.lab_id,
            'weights':   _encode_weights(weights),  # base64 numpy - only weights, no raw data
            'n_samples': n_samples,
            'metrics':   metrics,
        }
        for attempt in range(3):
            try:
                resp = requests.post(
                    f"{self.fl_server_url}?action=submit_weights",
                    json=payload,
                    timeout=60,
                )
                resp.raise_for_status()
                return resp.json()
            except Exception as e:
                log.warning(f"Submit attempt {attempt + 1}/3 failed: {e}")
                if attempt < 2:
                    time.sleep(10 * (attempt + 1))  # 10s then 20s back-off

        log.error("All weight submission attempts failed - weights lost for this round")
        return None

    # -----------------------------------------------------------------------
    # Pod-mediated weight exchange
    # Paper steps 3-5 (doi.org/10.1145/3589335.3651950): the client stores
    # its local updates IN the pod, notifies the server, and the server pulls
    # the weights from the pod. Raw data and weights both live under the pod
    # owner's control; the ACL decides who may read what.
    # -----------------------------------------------------------------------

    def _publish_weights_to_pod(self, weights, n_samples, metrics):
        """
        Paper step 3: write the trained weights into this lab's own pod
        (fl/weights.b64) together with round metadata (fl/status.ttl), then
        notify the FL server so it can pull them (paper step 4).

        Returns the server's notify response, or None if publishing failed.
        """
        b64 = _encode_weights(weights)

        # Weights into the pod (base64 text resource).
        # self.http authenticates as the agent's WebID - required now that
        # the pod's /fl/ ACL only grants the agent write access.
        try:
            resp = self.http.put(
                self.weights_url,
                data=b64,
                headers={'Content-Type': 'text/plain'},
                timeout=60,
            )
            resp.raise_for_status()
        except Exception as e:
            log.error(f"[Lab {self.lab_id}] Could not write weights to pod: {e}")
            return None

        # Round metadata next to the weights, as RDF.
        meta_ttl = (
            '@prefix fl: <https://w3id.org/decide/fl#>.\n'
            '@prefix xsd: <http://www.w3.org/2001/XMLSchema#>.\n'
            '\n'
            '<> a fl:WeightSubmission ;\n'
            f'    fl:lab {self.lab_id} ;\n'
            f'    fl:samples {n_samples} ;\n'
            f'    fl:valR2 "{metrics.get("val_r2", 0):.4f}"^^xsd:decimal ;\n'
            f'    fl:weights <weights.b64> .\n'
        )
        try:
            self.http.put(
                self.weights_meta_url,
                data=meta_ttl,
                headers={'Content-Type': 'text/turtle'},
                timeout=30,
            ).raise_for_status()
        except Exception as e:
            # Metadata is informative, not critical - log and continue.
            log.warning(f"[Lab {self.lab_id}] Could not write weight metadata: {e}")

        log.info(f"{CYN}[Lab {self.lab_id}] Weights published to pod: {self.weights_url}{RST}")

        # Notify the server to pull from the pod. Same retry policy
        # as the direct path so a server blip doesn't lose the round.
        payload = {
            'lab_id':      self.lab_id,
            'n_samples':   n_samples,
            'weights_url': self.weights_url,
            'metrics':     metrics,
        }
        for attempt in range(3):
            try:
                resp = requests.post(
                    f"{self.fl_server_url}?action=notify_weights",
                    json=payload,
                    timeout=60,
                )
                resp.raise_for_status()
                return resp.json()
            except Exception as e:
                log.warning(f"Notify attempt {attempt + 1}/3 failed: {e}")
                if attempt < 2:
                    time.sleep(10 * (attempt + 1))

        log.error("All notify attempts failed - server never pulled this round's weights")
        return None

    # -----------------------------------------------------------------------
    # FL activation check
    # -----------------------------------------------------------------------

    def _is_fl_activated(self):
        """
        Check whether the pod owner has opted in to federated learning.

        Pods are storage by default - not every use case runs FL. The owner
        signals participation by publishing an RDF resource in the pod
        (default: <pod base>/fl/config.ttl) containing `fl:active true`.
        This mirrors step 1 of the FL-on-Solid architecture
        (doi.org/10.1145/3589335.3651950), where participation is an explicit,
        revocable, per-pod grant.

        Returns True only if the resource exists (HTTP 200) AND declares
        active=true. A missing resource (404), an inactive flag, or any
        network error all mean "not activated" - the sidecar then idles and
        the pod behaves as plain storage. (The default path for non-activated
        pods is the manual pipeline: an external consumer reads the pod over
        HTTP and runs FL itself, e.g. run_fl_simulation.py.)
        """
        try:
            resp = self.http.get(self.fl_config_url, timeout=30)
        except Exception as e:
            log.warning(
                f"[Lab {self.lab_id}] FL config check failed ({e}) "
                f"- treating as not activated"
            )
            return False

        if resp.status_code != 200:
            return False

        # Accept `fl:active true`, `fl:active "true"`, or property-IRI forms -
        # tolerant matching so the opt-in file doesn't need a strict vocabulary.
        return bool(re.search(r'active[>"\'\s]+true', resp.text, re.IGNORECASE))

    # -----------------------------------------------------------------------
    # Training pipeline
    # -----------------------------------------------------------------------

    async def on_data_changed(self):
        """
        Full local training pipeline, triggered on each data change event.

        This is the core of the sidecar: an automatic, per-lab pipeline
        (features, graph, local training, weight exchange) that runs whenever
        new data appears in the pod.

        Steps:
          1. Load ontology categories (cached after first run)
          2. Rebuild feature arrays from pod data
          3. Load graph structure (cached after first build)
          4. Create FLClient pointed at our output_dir
          5. Load global weights from FL server (random init if unavailable)
          6. Train locally for LOCAL_EPOCHS
          7. Submit weights to FL server
        """
        # Defense in depth: never train for a pod that hasn't opted in,
        # regardless of which notification path (WebSocket/poll) got us here.
        if not self._is_fl_activated():
            log.info(
                f"[Lab {self.lab_id}] FL not activated - skipping pipeline "
                f"(pod is storage only)"
            )
            return

        log.info("-" * 62)
        log.info(f"[Lab {self.lab_id}] Data change detected - starting pipeline")

        try:
            client = self._build_client()
            if client is None:
                return
            self._train_round(client, verbose=True)
        except Exception as exc:
            # Catch-all so a single bad training round never kills the sidecar process.
            log.error(
                f"[Lab {self.lab_id}] Pipeline error: {exc}",
                exc_info=True,
            )

    def _build_client(self):
        """
        Steps 1-4 of the pipeline: populate categories, rebuild features from
        the pod, load the graph, and construct the FLClient. Returns the client,
        or None if there is no usable data. Heavy work (TTL parse, graph build)
        happens here, so callers that loop many rounds build the client once.
        """
        # Step 1 - categories must be populated before feature building runs
        self._ensure_categories()

        # Step 2 - fetch TTL from the pod, write fresh feature arrays
        result = self._rebuild_features()
        if not result or result.get('n_train', 0) == 0:
            log.warning(f"[Lab {self.lab_id}] No training samples after rebuild - skipping")
            return None

        # Step 3 - graph is cached; only built once per sidecar lifetime
        graph_data = self._ensure_graph()
        if graph_data is None:
            log.error(f"[Lab {self.lab_id}] Graph build failed - skipping")
            return None

        # Step 4 - resolve feature dimension then create the client
        from fl_config import load_global_categories
        from fl_client import FLClient

        feature_dim = load_global_categories(
            pkl_path=self.global_output_dir / 'categorical_classes.pkl'
        )
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        client = FLClient(
            lab_id=self.lab_id,
            device=device,
            edge_index=graph_data['edge_index'],
            node_to_id=graph_data['node_to_id'],
            num_nodes=graph_data['num_nodes'],
            feature_dim=feature_dim,
            output_dir=self.output_dir,
        )
        return client

    def _train_round(self, client, verbose=True):
        """
        One FL round on an existing client (steps 5-7):
          5. Fetch the current global model and measure ITS quality on our local
             val set (global_val_r2) - this is the federated convergence signal.
          6. Train locally on top of the global model.
          7. Submit the updated weights (pod-mediated or direct).
        Returns global_val_r2 (None on the very first round when no global exists).
        """
        # Step 5 - seed with the current global model; measure how good it is
        # BEFORE local training. Aggregated across labs, this is the number that
        # climbs toward the baseline as the federation converges.
        global_weights = self._fetch_global_weights()
        global_val_r2 = global_val_mae = global_val_rmse = None
        if global_weights:
            client.set_weights(global_weights)
            
            gm = client.evaluate()  # global model quality on our local val set
            global_val_r2, global_val_mae, global_val_rmse = (
                float(gm['r2']), float(gm['mae']), float(gm['rmse'])
            )
            log.info(f"[Lab {self.lab_id}] Global model val R2 (before local train): "
                     f"{global_val_r2:.4f}")
        else:
            log.info(f"[Lab {self.lab_id}] No global weights yet - random init")

        # Step 6 - local training (same logic as run_fl_simulation.py, one round)
        train_result = client.train_local(
            local_epochs=self.local_epochs,
            verbose=verbose,
            patience=self.local_early_stop_patience,
        )
        log.info(
            f"{GRN}[Lab {self.lab_id}] Training complete - "
            f"Val R2: {train_result['val_r2']:.4f}, "
            f"samples: {train_result['n_samples']:,}{RST}"
        )

        # Step 7 - hand off only the weights; raw data stays on this machine.
        metrics = {
            'round':          self._round + 1,  # this lab's round number being submitted
            'val_r2':         train_result['val_r2'],
            'val_mae':        train_result['val_mae'],
            'val_rmse':       train_result['val_rmse'],
            'global_val_r2':   global_val_r2,   # how good the shared model was this round
            'global_val_mae':  global_val_mae,
            'global_val_rmse': global_val_rmse,
        }
        if self.weight_exchange == 'pod':
            submit_result = self._publish_weights_to_pod(
                weights=train_result['weights'],
                n_samples=train_result['n_samples'],
                metrics=metrics,
            )
            if submit_result:
                log.info(f"{GRN}[Lab {self.lab_id}] Server pulled weights from pod successfully{RST}")
        else:
            submit_result = self._submit_weights(
                weights=train_result['weights'],
                n_samples=train_result['n_samples'],
                metrics=metrics,
            )
            if submit_result:
                log.info(f"[Lab {self.lab_id}] Weights submitted successfully")

        self._round += 1
        log.info(f"{GRN}[Lab {self.lab_id}] Round {self._round} finished "
                 f"(this lab's local round count){RST}")
        log.info("-" * 62)
        return global_val_r2

    # -----------------------------------------------------------------------
    # Async convergence loop
    # -----------------------------------------------------------------------

    async def _wait_until_active(self):
        """
        Block until the pod owner opts in (fl:active true), re-checking every
        poll_interval. Logs the FL ACTIVATED transition when the flag flips on.
        Returns immediately if already active. The caller is responsible for
        logging WHY we are waiting (startup-idle, or a mid-run DEACTIVATED).
        """
        while not self._fl_active:
            await asyncio.sleep(self.poll_interval)
            self._fl_active = self._is_fl_activated()
            if self._fl_active:
                log.info(MAG + "=" * 62 + RST)
                log.info(f"{MAG}>>> [Lab {self.lab_id}] FL ACTIVATED - JOINED THE "
                         f"FEDERATION <<<{RST}")
                log.info(MAG + "=" * 62 + RST)

    async def _convergence_loop(self):
        """
        Run CONTINUOUS_ROUNDS asynchronous FL rounds so the global model
        converges, as in classic FedAvg (McMahan et al. 2017) - but ASYNC:
        each lab loops independently (fetch global -> train -> submit -> wait)
        and the server blends weights online as they arrive. No lab waits for
        another. The client is built once; only the train/submit step repeats.

        Participation is re-checked before EVERY round (not just at startup), so
        the pod owner can join or leave the federation mid-run from the
        dashboard: leaving pauses training and logs FL DEACTIVATED; rejoining
        resumes it and logs FL ACTIVATED - no rounds are consumed while paused
        and no restart is needed. This matches the event-driven mode's behaviour.
        """
        # Wait here until the pod owner opts in (logs ACTIVATED on join).
        self._fl_active = self._is_fl_activated()
        if not self._fl_active:
            log.info(YLW + "=" * 62 + RST)
            log.info(f"{YLW}[Lab {self.lab_id}] FL not activated - pod is storage "
                     f"only (waiting for opt-in; checking {self.fl_config_url} "
                     f"every {self.poll_interval}s){RST}")
            log.info(YLW + "=" * 62 + RST)
            await self._wait_until_active()

        log.info(GRN + "=" * 62 + RST)
        log.info(f"{GRN}[Lab {self.lab_id}] FL ACTIVATED - convergence mode: "
                 f"{self.continuous_rounds} async rounds{RST}")
        log.info(GRN + "=" * 62 + RST)

        client = self._build_client()
        if client is None:
            log.error(f"[Lab {self.lab_id}] No data - cannot run convergence loop")
            return

        # Early stopping on the global model: track the best global
        # model val R2 this lab has seen and stop when it stops improving, so we
        # never train past the peak into overfitting. The server separately keeps
        # the best global model checkpoint, so the reported result is the best -
        # never a degraded later one.
        best_seen = -float('inf')
        no_improve = 0
        completed = 0

        for i in range(1, self.continuous_rounds + 1):
            # Re-check the opt-in flag before each round so a Leave clicked on
            # the dashboard takes effect mid-run (pauses + logs DEACTIVATED) and
            # a later Join resumes (logs ACTIVATED) - matching event-driven mode.
            if not self._is_fl_activated():
                self._fl_active = False
                log.info(RED + "=" * 62 + RST)
                log.info(f"{RED}>>> [Lab {self.lab_id}] FL DEACTIVATED - LEFT THE "
                         f"FEDERATION <<<{RST}")
                log.info(f"{RED}    Pod is storage only now; training PAUSED "
                         f"(no rounds consumed).{RST}")
                log.info(RED + "=" * 62 + RST)
                await self._wait_until_active()  # blocks; logs ACTIVATED on rejoin
                log.info(f"{GRN}[Lab {self.lab_id}] Resuming convergence at round "
                         f"{i}/{self.continuous_rounds}{RST}")

            try:
                log.info(f"{CYN}[Lab {self.lab_id}] === Async round {i}/"
                         f"{self.continuous_rounds} ==={RST}")
                # verbose=False: 50 rounds x 10 epochs of prints would flood the log.
                g = self._train_round(client, verbose=False)
                completed = i
                if g is not None:
                    log.info(f"{CYN}[Lab {self.lab_id}] Round {i}: global model "
                             f"val R2 was {g:.4f} before this lab's update{RST}")
                    # Early-stopping bookkeeping on the global model's quality.
                    if self.early_stop_patience > 0:
                        if g > best_seen + 1e-4:
                            best_seen = g
                            no_improve = 0
                        else:
                            no_improve += 1
                            if no_improve >= self.early_stop_patience:
                                log.info(YLW + "=" * 62 + RST)
                                log.info(f"{YLW}[Lab {self.lab_id}] EARLY STOP - global "
                                         f"val R2 has not improved for "
                                         f"{self.early_stop_patience} rounds "
                                         f"(best seen {best_seen:.4f}){RST}")
                                log.info(YLW + "=" * 62 + RST)
                                break
            except Exception as exc:
                log.error(f"[Lab {self.lab_id}] Round {i} error: {exc}", exc_info=True)
            await asyncio.sleep(self.round_delay)

        log.info(GRN + "=" * 62 + RST)
        log.info(f"{GRN}[Lab {self.lab_id}] CONVERGENCE COMPLETE - "
                 f"{completed} rounds done (best global val R2 seen "
                 f"{best_seen:.4f}){RST}")
        log.info(GRN + "=" * 62 + RST)
        # Stay alive after converging: keep honouring Join/Leave so the
        # dashboard still reflects this lab's participation (logs transitions),
        # AND keep watching the pod for data changes. A changed ETag means the
        # lab updated its data, so we run a fresh round on the new data - the
        # event-driven behaviour, now available after convergence too (no
        # restart, no mode switch). Raw data still never leaves the machine.
        try:
            resp = self.http.head(self.pod_url, timeout=30)
            self._last_etag = resp.headers.get('ETag')
            log.info(f"[Lab {self.lab_id}] Post-convergence watch armed "
                     f"(baseline ETag {self._last_etag!r})")
        except Exception as e:
            log.warning(f"[Lab {self.lab_id}] Could not get baseline ETag for "
                        f"post-convergence watch: {e}")
        while True:
            await asyncio.sleep(self.poll_interval)
            active = self._is_fl_activated()
            if active != self._fl_active:
                self._fl_active = active
                if active:
                    log.info(MAG + "=" * 62 + RST)
                    log.info(f"{MAG}>>> [Lab {self.lab_id}] FL ACTIVATED - REJOINED "
                             f"THE FEDERATION <<<{RST}")
                    log.info(f"{MAG}    (converged; watching for data changes){RST}")
                    log.info(MAG + "=" * 62 + RST)
                else:
                    log.info(RED + "=" * 62 + RST)
                    log.info(f"{RED}>>> [Lab {self.lab_id}] FL DEACTIVATED - LEFT "
                             f"THE FEDERATION <<<{RST}")
                    log.info(f"{RED}    Pod is storage only now.{RST}")
                    log.info(RED + "=" * 62 + RST)
            if not active:
                continue  # not participating - skip change detection entirely

            # A changed ETag = the lab updated its pod after convergence, so run
            # a fresh round on the new data (on_data_changed re-checks the opt-in
            # and rebuilds features from the pod before training).
            try:
                resp = self.http.head(self.pod_url, timeout=30)
                current_etag = resp.headers.get('ETag')
                if current_etag and current_etag != self._last_etag:
                    log.info(
                        f"{CYN}[Lab {self.lab_id}] Data change detected after "
                        f"convergence (ETag {self._last_etag!r} -> "
                        f"{current_etag!r}) - running a new round{RST}"
                    )
                    self._last_etag = current_etag
                    await self.on_data_changed()
            except Exception as e:
                log.warning(f"Post-convergence poll error: {e}")  # blip - retry next interval

    # -----------------------------------------------------------------------
    # Notification modes
    # -----------------------------------------------------------------------

    async def _subscribe_websocket(self):
        """
        Subscribe to CSS WebSocket notifications (Solid Notifications Protocol).

        CSS advertises its notification channel in the Link response header.
        We parse that header to find the WebSocket URL, connect, and listen for
        Update events. Raises RuntimeError if no channel is found so the caller
        can fall back to polling.
        """
        try:
            import websockets
        except ImportError:
            raise RuntimeError(
                "websockets package not installed - "
                "run: pip install websockets"
            )

        # Discover the WebSocket channel URL from the resource's Link headers.
        resp = self.http.head(self.pod_url, timeout=30)
        links = resp.headers.get('Link', '')

        ws_url = None
        for segment in links.split(','):
            segment = segment.strip()
            if 'websocket' in segment.lower() or 'WebSocketChannel' in segment:
                try:
                    ws_url = segment.split('<')[1].split('>')[0]
                    break
                except IndexError:
                    continue

        if not ws_url:
            raise RuntimeError(
                f"No WebSocket notification channel found in Link headers for "
                f"{self.pod_url}. Check CSS notification configuration."
            )

        log.info(f"Connecting to WebSocket: {ws_url}")

        async with websockets.connect(ws_url) as ws:
            # Send subscription message per Solid Notifications Protocol spec.
            await ws.send(json.dumps({
                'type': 'Subscribe',
                'topic': self.pod_url,
            }))
            log.info(f"Subscribed to {self.pod_url}")

            # Run once on startup to catch data that arrived while the sidecar was down.
            await self.on_data_changed()

            async for raw in ws:
                try:
                    event = json.loads(raw)
                    if event.get('type') in ('Update', 'update', 'resourceChanged', 'Activity'):
                        log.info(f"WebSocket event: {event['type']}")
                        await self.on_data_changed()
                except (json.JSONDecodeError, KeyError):
                    pass  # ignore non-JSON heartbeat frames

    async def _poll_loop(self):
        """
        Poll the pod for changes using HTTP ETag-based change detection.

        ETags are opaque tokens CSS sets on each resource; a changed ETag means
        the file was updated. We record the ETag on startup (without triggering
        training) so we have a baseline, then check every POLL_INTERVAL seconds.
        """
        log.info(f"Starting polling loop (interval: {self.poll_interval}s)")

        # Record the initial ETag as a baseline - don't train yet.
        try:
            resp = self.http.head(self.pod_url, timeout=30)
            self._last_etag = resp.headers.get('ETag')
            log.info(f"Initial ETag: {self._last_etag!r}")
        except Exception as e:
            log.warning(f"Could not get initial ETag: {e}")

        # Check the pod owner's opt-in before doing anything.
        self._fl_active = self._is_fl_activated()
        if self._fl_active:
            log.info(GRN + "=" * 62 + RST)
            log.info(f"{GRN}[Lab {self.lab_id}] FL ACTIVATED - joining federation{RST}")
            log.info(GRN + "=" * 62 + RST)
            # Run once on startup - catches data that arrived while offline.
            await self.on_data_changed()
        else:
            log.info(YLW + "=" * 62 + RST)
            log.info(
                f"{YLW}[Lab {self.lab_id}] FL not activated - pod is storage only "
                f"(idle; will keep checking {self.fl_config_url} every "
                f"{self.poll_interval}s){RST}"
            )
            log.info(YLW + "=" * 62 + RST)

        while True:
            await asyncio.sleep(self.poll_interval)

            # Re-check activation every cycle so the pod owner can
            # join or leave the federation at any time - no restart needed.
            active = self._is_fl_activated()
            if active != self._fl_active:
                self._fl_active = active
                if active:
                    log.info(MAG + "=" * 62 + RST)
                    log.info(
                        f"{MAG}>>> [Lab {self.lab_id}] FL ACTIVATED - JOINED THE "
                        f"FEDERATION <<< (training on current pod data){RST}"
                    )
                    log.info(MAG + "=" * 62 + RST)
                    await self.on_data_changed()  # train immediately on (re)join
                else:
                    log.info(RED + "=" * 62 + RST)
                    log.info(
                        f"{RED}>>> [Lab {self.lab_id}] FL DEACTIVATED - LEFT THE "
                        f"FEDERATION <<< (pod back to storage only){RST}"
                    )
                    log.info(RED + "=" * 62 + RST)
            if not active:
                continue  # not participating - skip change detection entirely

            try:
                resp = self.http.head(self.pod_url, timeout=30)
                current_etag = resp.headers.get('ETag')
                if current_etag and current_etag != self._last_etag:
                    log.info(
                        f"ETag changed ({self._last_etag!r} -> {current_etag!r}) "
                        f"- new data detected"
                    )
                    self._last_etag = current_etag
                    await self.on_data_changed()
            except Exception as e:
                log.warning(f"Poll error: {e}")  # network blip - try again next interval

    async def _run_async(self):
        """
        If CONTINUOUS_ROUNDS > 0, run the async convergence loop.
        Otherwise behave as before: WebSocket notifications, falling back to
        ETag polling (event-driven, train on data change).
        """
        if self.continuous_rounds > 0:
            await self._convergence_loop()
            return
        try:
            await self._subscribe_websocket()
        except Exception as e:
            log.warning(f"WebSocket unavailable ({e}) - falling back to polling")
            await self._poll_loop()

    def run(self):
        log.info("Sidecar running - press Ctrl+C to stop")
        asyncio.run(self._run_async())


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    Sidecar().run()
