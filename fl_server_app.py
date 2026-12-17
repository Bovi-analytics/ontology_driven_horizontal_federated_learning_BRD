"""
fl_server_app.py - Internal FL Server (IFS)

Runs as a Docker container
(fl-server) that starts before any sidecar via docker-compose depends_on.

Sidecars call these endpoints:
  GET  ?action=get_global     - fetch current global weights before training
  POST ?action=notify_weights - "my weights are ready in my pod" (pod-mediated
                                mode, default): the server then PULLS the
                                weights from the pod URL and aggregates them
                                (steps 4-5 of doi.org/10.1145/3589335.3651950)
  POST ?action=submit_weights - push weights directly (comparison mode)

The server merges incoming weights into the global model using online FedAvg:
  w_global = (w_global * n_old + w_incoming * n_new) / (n_old + n_new)

This lets labs submit asynchronously without waiting for all six to finish.
"""

import base64
import io
import json
import logging
import os
import threading

import numpy as np
import requests
from flask import Flask, jsonify, request

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

# Silence Flask/werkzeug per-request access lines ("GET /api/... 200 -").
# Healthchecks (10s) and the dashboard poll (5s) otherwise flood the log and
# bury the meaningful events (weight pulls, resets). Real events are logged
# explicitly below; errors still surface at WARNING level.
logging.getLogger("werkzeug").setLevel(logging.WARNING)

# ANSI colors for headline log lines (set NO_COLOR=1 to disable).
if os.environ.get("NO_COLOR"):
    GRN = YLW = CYN = RED = RST = ""
else:
    GRN, YLW, CYN, RED, RST = "\033[92m", "\033[93m", "\033[96m", "\033[91m", "\033[0m"

app = Flask(__name__)

# Global model state - all three variables share one lock.
# _global_weights is None until the first lab submits; sidecars treat a
# None response (success=False) as "use random initialisation".
_lock = threading.Lock()
_global_weights = None  # dict of {layer_name: np.ndarray}
_total_samples = 0
_submission_count = 0

# Federated convergence tracking. Each lab reports, per round, how
# good the CURRENT global model is on its local val set (global_val_r2). We
# keep the latest value per lab and report a sample-weighted average - the
# federated validation R2 that climbs toward the baseline as the model
# converges. The server itself never sees any data; it only averages numbers
# the labs computed locally (federated evaluation, sovereignty preserved).
_fed_metrics = {}          # lab_id -> {'r2','mae','rmse','w'} (latest global-model val metrics)
_best_fed_val_r2 = None    # best federated val R2 seen so far
_best_global_weights = None  # snapshot of the global model at the best fed val R2
_max_round = 0             # furthest round any lab has reached (async: labs differ)


def _federated():
    """Sample-weighted mean of the labs' latest global-model val metrics.
    Caller must hold _lock. Returns {'r2','mae','rmse'} or None if no reports."""
    if not _fed_metrics:
        return None
    den = sum(m['w'] for m in _fed_metrics.values())
    if not den:
        return None
    return {
        'r2':   sum(m['r2']   * m['w'] for m in _fed_metrics.values()) / den,
        'mae':  sum(m['mae']  * m['w'] for m in _fed_metrics.values()) / den,
        'rmse': sum(m['rmse'] * m['w'] for m in _fed_metrics.values()) / den,
    }


# Authenticated pod access. Each lab's CSS issues this server its
# own credential (see setup_identities.py); sessions are created lazily and
# cached per lab. Falls back to anonymous requests when no identities file
# is mounted, so the server still works against unprotected pods.
_pod_sessions = {}
_pod_sessions_lock = threading.Lock()


def _pod_session(lab_id):
    """requests-like session authenticated as this server's WebID at lab N."""
    path = os.environ.get("FL_IDENTITIES_FILE", "")
    if not path or not os.path.exists(path):
        return requests
    key = str(lab_id)
    with _pod_sessions_lock:
        if key not in _pod_sessions:
            try:
                with open(path) as f:
                    ids = json.load(f)
                cred = ids["server"][key]
                from solid_auth import SolidSession
                _pod_sessions[key] = SolidSession(cred["idp"], cred["id"], cred["secret"])
                log.info(f"{CYN}[AUTH] Authenticated to lab {key} as {cred['webId']}{RST}")
            except Exception as e:
                log.warning(f"No server identity for lab {key} ({e}) - anonymous")
                _pod_sessions[key] = requests
        return _pod_sessions[key]


def _decode(b64):
    # base64 string -> compressed numpy archive -> {layer_name: ndarray}
    # Must match _encode_weights in fl_sidecar.py so weights are interchangeable.
    buf = io.BytesIO(base64.b64decode(b64))
    data = np.load(buf, allow_pickle=True)
    return {k: data[k] for k in data.files}


def _encode(weights):
    # {layer_name: ndarray} -> compressed numpy archive -> base64 string
    buf = io.BytesIO()
    np.savez_compressed(buf, **weights)
    return base64.b64encode(buf.getvalue()).decode()


def _merge(incoming, n):
    """Online FedAvg: blend incoming weights into the global model.
    Caller must hold _lock. Returns (submission_count, total_samples)."""
    global _global_weights, _total_samples, _submission_count
    if _global_weights is None:
        # First submission - nothing to blend with yet.
        _global_weights = {k: v.copy() for k, v in incoming.items()}
        _total_samples = n
    else:
        new_total = _total_samples + n
        for k in _global_weights:
            _global_weights[k] = (
                _global_weights[k] * _total_samples + incoming[k] * n
            ) / new_total
        _total_samples = new_total
    _submission_count += 1
    return _submission_count, _total_samples


def _record_fed_val(lab_id, metrics, n):
    """Store a lab's latest global-model val R2 and update the best
    federated val R2. When a new best is reached, snapshot the current global
    model so the reported result is always the BEST model, never a degraded
    later one. Caller must hold _lock.
    Returns (current_fed, best_fed)."""
    global _best_fed_val_r2, _best_global_weights, _max_round
    metrics = metrics or {}
    rnd = metrics.get("round")
    if rnd:
        _max_round = max(_max_round, int(rnd))
    gv = metrics.get("global_val_r2")
    # First round has no global model yet -> None/NaN; ignore those.
    if gv is None or gv != gv:
        cur = _federated()
        return (cur['r2'] if cur else None), _best_fed_val_r2
    _fed_metrics[str(lab_id)] = {
        'r2':   float(gv),
        'mae':  float(metrics.get("global_val_mae")  or 0.0),
        'rmse': float(metrics.get("global_val_rmse") or 0.0),
        'w':    n,
    }
    fed = _federated()
    cur = fed['r2'] if fed else None
    if cur is not None:
        if _best_fed_val_r2 is None or cur > _best_fed_val_r2:
            _best_fed_val_r2 = cur
            # Checkpoint the best global model (overfitting guard).
            if _global_weights is not None:
                _best_global_weights = {k: v.copy() for k, v in _global_weights.items()}
    return cur, _best_fed_val_r2


@app.route("/api/fl_server", methods=["GET", "POST"])
def fl_server():
    # Declared once at the top of the function - Python requires the global
    # statement to appear before any read or write of these names anywhere in
    # the function body, even inside a branch that hasn't executed yet.
    global _global_weights, _total_samples, _submission_count, _best_fed_val_r2
    global _best_global_weights, _max_round

    action = request.args.get("action", "")

    if action == "status":
        # Polled by the docker-compose healthcheck every 10 s.
        # Must return 200 before any sidecar is allowed to start.
        with _lock:
            fed = _federated()
            return jsonify({
                "status": "running",
                "submissions": _submission_count,
                # cumulative FedAvg weighting tally (grows every round)
                "total_samples": _total_samples,
                # actual dataset size used per round (sum of each lab's train samples)
                "training_samples": sum(m['w'] for m in _fed_metrics.values()),
                "max_round": _max_round,   # furthest round any lab has reached
                "has_global": _global_weights is not None,
                # federated convergence signal (None until labs report)
                "federated_val_r2":   fed['r2']   if fed else None,
                "federated_val_mae":  fed['mae']  if fed else None,
                "federated_val_rmse": fed['rmse'] if fed else None,
                "best_federated_val_r2": _best_fed_val_r2,
                "labs_reporting": len(_fed_metrics),
                "algorithm": "Ontology-Driven Horizontal Federated Learning (GCN + FedAvg)",
            })

    if action == "reset":
        # Called between demo runs to clear accumulated state so the next
        # round starts from a fresh global model.
        with _lock:
            _global_weights = None
            _total_samples = 0
            _submission_count = 0
            _fed_metrics.clear()
            _best_fed_val_r2 = None
            _best_global_weights = None
            _max_round = 0
        log.info(f"{RED}State reset - fresh global model{RST}")
        return jsonify({"message": "Server reset"})

    if action == "get_global":
        # Sidecars call this before each local training round.
        # Returns success=False when no lab has submitted yet; the sidecar
        # falls back to random weight initialisation in that case.
        with _lock:
            if _global_weights is None:
                return jsonify({"success": False, "weights": None})
            return jsonify({"success": True, "weights": _encode(_global_weights)})

    if action == "get_best":
        # Return the BEST global model (highest federated val R2),
        # not the latest - this is the model to deploy/evaluate, matching the
        # baseline's best_fl_model.pt. Falls back to the current global model.
        with _lock:
            best = _best_global_weights if _best_global_weights is not None else _global_weights
            if best is None:
                return jsonify({"success": False, "weights": None})
            return jsonify({
                "success": True,
                "weights": _encode(best),
                "best_federated_val_r2": _best_fed_val_r2,
            })

    if action == "notify_weights":
        # Pod-mediated exchange (default). The sidecar has written its weights
        # INTO its own pod and tells us where they are; we PULL them from the
        # pod over the Solid Protocol and aggregate. The pod's ACL controls
        # what this server may read - by design it should only ever be the
        # fl/ container, never the raw data.
        body = request.get_json(force=True)
        lab_id = body.get("lab_id", "?")
        n = int(body.get("n_samples", 0))
        weights_url = body.get("weights_url", "")
        if n == 0 or not weights_url:
            return jsonify({"success": False, "error": "missing n_samples or weights_url"}), 400

        try:
            # Pull as this server's WebID - the pod's ACL grants it
            # read on /fl/ ONLY; raw data requests would get 403.
            resp = _pod_session(lab_id).get(weights_url, timeout=60)
            resp.raise_for_status()
            incoming = _decode(resp.text)
        except Exception as e:
            log.error(f"Lab {lab_id}: could not pull weights from pod {weights_url}: {e}")
            return jsonify({"success": False, "error": f"pull failed: {e}"}), 502

        with _lock:
            count, total = _merge(incoming, n)
            cur, best = _record_fed_val(lab_id, body.get("metrics"), n)

        conv = f" | fed val R2={cur:.4f} (best {best:.4f})" if cur is not None else ""
        log.info(
            f"{GRN}Lab {lab_id}: pulled weights from pod ({weights_url}) "
            f"+{n} samples | submissions={count} total_samples={total}{conv}{RST}"
        )
        return jsonify({"success": True, "pulled_from": weights_url})

    if action == "submit_weights":
        # Direct-push endpoint (comparison mode). Online FedAvg
        # blends the incoming weights into the running global average weighted
        # by sample count:
        #   w_global_new = (w_global_old * n_old + w_incoming * n_new) / (n_old + n_new)
        body = request.get_json(force=True)
        lab_id = body.get("lab_id", "?")
        n = int(body.get("n_samples", 0))
        if n == 0 or "weights" not in body:
            return jsonify({"success": False, "error": "missing n_samples or weights"}), 400

        incoming = _decode(body["weights"])

        with _lock:
            count, total = _merge(incoming, n)
            _record_fed_val(lab_id, body.get("metrics"), n)

        log.info(f"Lab {lab_id}: +{n} samples | submissions={count} total_samples={total}")
        return jsonify({"success": True})

    return jsonify({"error": f"unknown action: {action}"}), 400


if __name__ == "__main__":
    log.info("Internal FL Server starting on port 7071")
    app.run(host="0.0.0.0", port=7071)
