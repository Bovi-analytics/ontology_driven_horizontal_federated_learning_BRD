"""
dashboard.py - FL Federation Control Panel (Step 2 UI)

A small web UI for the pod owners' opt-in switch. Shows, for each of the six
labs, whether FL participation is ACTIVE (fl/config.ttl in the pod says
fl:active true) and lets the user toggle it with one click. Also shows the
aggregator's live status.

The toggle writes the activation resource INTO the lab's pod over the Solid
Protocol (HTTP PUT) - the same mechanism as fl-toggle.ps1, so the sidecars
react within one poll cycle. The dashboard holds no state of its own: the
pods ARE the source of truth.

Runs as the fl-dashboard container; open http://localhost:8090
"""

import json
import logging
import os
import re
import threading

import requests
from flask import Flask, jsonify, render_template_string, send_file

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

# Silence werkzeug per-request access lines - the UI polls /api/status every
# 5 s, which would otherwise fill the log. Toggle actions are logged explicitly.
logging.getLogger("werkzeug").setLevel(logging.WARNING)

app = Flask(__name__)

LABS = [1, 2, 3, 4, 5, 6]

# CSS pods are reached via host-mapped localhost (extra_hosts: host-gateway),
# matching how the sidecars address them, so resource identifiers line up
# with each CSS's -b http://localhost:300N/ base URL.
CONFIG_URL = "http://localhost:300{n}/fl/config.ttl"
POD_DATA_URL = "http://localhost:300{n}/RDFoutputCattleSampleLab{n}.ttl"
# The aggregator is on the same Docker network - use its service name.
AGGREGATOR_URL = "http://fl-server:7071/api/fl_server?action=status"

CONFIG_BODY = """@prefix fl: <https://w3id.org/decide/fl#>.

<> a fl:FLParticipation ;
    fl:project "BRD-prediction" ;
    fl:active {flag} .
"""

# The dashboard acts ON BEHALF OF each pod owner, so it uses that
# lab's agent identity for reads/writes inside the pod. Sessions are lazy
# and cached; anonymous fallback keeps it working on unprotected pods.
_sessions = {}
_sessions_lock = threading.Lock()


def _lab_http(n):
    path = os.environ.get("FL_IDENTITIES_FILE", "")
    if not path or not os.path.exists(path):
        return requests
    key = str(n)
    with _sessions_lock:
        if key not in _sessions:
            try:
                with open(path) as f:
                    ids = json.load(f)
                cred = ids["labs"][key]
                from solid_auth import SolidSession
                _sessions[key] = SolidSession(cred["idp"], cred["id"], cred["secret"])
            except Exception as e:
                log.warning(f"No identity for lab {key} ({e}) - anonymous")
                _sessions[key] = requests
        return _sessions[key]


def lab_state(n):
    """Return 'active', 'inactive', or 'unreachable' for lab n."""
    try:
        # Moderate timeout: under a heavy convergence run the CSS servers are
        # CPU-starved and slow to answer. A short timeout would flag healthy
        # labs as "unreachable", so we wait a bit longer before giving up.
        resp = _lab_http(n).get(CONFIG_URL.format(n=n), timeout=10)
    except Exception:
        return "unreachable"
    if resp.status_code != 200:
        return "inactive"  # no config resource -> not opted in
    # Same tolerant match as fl_sidecar._is_fl_activated()
    if re.search(r'active[>"\'\s]+true', resp.text, re.IGNORECASE):
        return "active"
    return "inactive"


@app.route("/api/status")
def api_status():
    labs = {n: lab_state(n) for n in LABS}
    try:
        agg = requests.get(AGGREGATOR_URL, timeout=5).json()
    except Exception as e:
        agg = {"error": str(e)}
    return jsonify({"labs": labs, "aggregator": agg})


@app.route("/api/toggle/<int:n>/<action>", methods=["POST"])
def api_toggle(n, action):
    if n not in LABS or action not in ("on", "off"):
        return jsonify({"error": "bad request"}), 400
    body = CONFIG_BODY.format(flag="true" if action == "on" else "false")
    try:
        resp = _lab_http(n).put(
            CONFIG_URL.format(n=n),
            data=body,
            headers={"Content-Type": "text/turtle"},
            timeout=5,
        )
        log.info(f"Lab {n} -> {action} (HTTP {resp.status_code})")
        return jsonify({"lab": n, "action": action, "http": resp.status_code})
    except Exception as e:
        return jsonify({"error": str(e)}), 502


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>DECIDE FL Federation Control Panel</title>
<style>
  body { font-family: 'Segoe UI', system-ui, sans-serif; background:#f4f6f9;
         margin:0; padding:24px; color:#1c2733; }
  .header { display:flex; align-items:center; gap:18px; margin-bottom:4px; }
  .header img { height:64px; width:auto; border-radius:6px; }
  h1 { font-size:1.5rem; margin:0; }
  .sub { color:#5a6b7c; margin-bottom:20px; font-size:.92rem; }
  .grid { display:grid; grid-template-columns:repeat(auto-fill,minmax(240px,1fr));
          gap:16px; }
  .card { background:#fff; border:1px solid #dde4ec; border-radius:10px;
          padding:16px 18px; }
  .card h2 { margin:0 0 8px; font-size:1.05rem; display:flex;
             align-items:center; gap:8px; }
  .dot { width:12px; height:12px; border-radius:50%; display:inline-block; }
  .active   .dot { background:#19a974; box-shadow:0 0 6px #19a974aa; }
  .inactive .dot { background:#b8c2cc; }
  .unreachable .dot { background:#e7553c; }
  .state { font-size:.85rem; color:#5a6b7c; margin-bottom:12px; }
  .active .state b { color:#19a974; }
  .inactive .state b { color:#8a97a5; }
  .unreachable .state b { color:#e7553c; }
  button { width:100%; padding:9px 0; border:0; border-radius:8px;
           font-size:.95rem; font-weight:600; cursor:pointer; transition:.15s; }
  .active button   { background:#fdeeec; color:#c2462f; }
  .active button:hover { background:#f9d9d4; }
  .inactive button { background:#e8f7f1; color:#0e7d57; }
  .inactive button:hover { background:#d2efe2; }
  .unreachable button { background:#eee; color:#999; cursor:not-allowed; }
  .links { margin-top:10px; font-size:.78rem; }
  .links a { color:#3573b9; text-decoration:none; margin-right:10px; }
  .note { margin-top:22px; font-size:.8rem; color:#7c8b9a; }
  .panel { background:#fff; border:1px solid #dde4ec; border-radius:10px;
           padding:16px 18px; margin-bottom:22px; }
  .panel h3 { margin:0 0 4px; font-size:1rem; }
  .algo { color:#5a6b7c; font-size:.85rem; margin-bottom:12px; }
  .metrics { display:flex; gap:32px; flex-wrap:wrap; font-size:.95rem; }
  .metrics b { font-size:1.35rem; display:block; color:#16607a; }
</style>
</head>
<body>
<div class="header">
  <a href="https://decideproject.eu/" target="_blank"><img src="/logo.jpg" alt="DECIDE project"></a>
  <h1>DECIDE FL Federation Control Panel</h1>
</div>
<div class="sub">A federated learning system where six laboratories across four
countries train a shared disease-prediction model without ever sharing raw data,
demonstrated using the Cattle Barometer as a testbed.</div>

<div class="panel">
  <h3>Federated Model Performance</h3>
  <div class="algo">Ontology-Driven Horizontal Federated Learning (GCN + FedAvg)</div>
  <div class="metrics" id="agg">Loading...</div>
  <div style="font-size:.75rem;color:#9aa7b4;margin-top:8px">
    Federated evaluation - each lab scores the shared global model on its own
    held-out data; only the scores are aggregated, no data leaves any lab.
  </div>
</div>

<div class="grid" id="grid"></div>

<div class="note">
Contact: Saba Noor, Ghent University -
<a href="mailto:saba.noor@ugent.be" style="color:#3573b9">saba.noor@ugent.be</a> &middot;
Miel Hostens, Cornell University -
<a href="mailto:miel.hostens@cornell.edu" style="color:#3573b9">miel.hostens@cornell.edu</a> &middot;
<a href="https://decideproject.eu/" target="_blank" style="color:#3573b9">DECIDE project</a>
&middot; This dashboard is part of the DECIDE project, which has received funding from the
European Union's Horizon 2020 research and innovation programme under grant agreement
No.&nbsp;101000494. &middot; Auto-refreshes every 5&nbsp;s.
</div>

<script>
async function refresh() {
  const r = await fetch('/api/status');
  const s = await r.json();

  const a = s.aggregator || {};
  const f = (x, d=4) => (x != null ? Number(x).toFixed(d) : '-');
  const active = Object.values(s.labs).filter(v => v === 'active').length;
  document.getElementById('agg').innerHTML = a.error
    ? 'Aggregator unreachable: ' + a.error
    : `<span><b>${f(a.best_federated_val_r2)}</b>best global val R&sup2; (target ~0.5844)</span>
       <span><b>${f(a.federated_val_r2)}</b>current val R&sup2;</span>
       <span><b>${f(a.federated_val_mae)}</b>val MAE</span>
       <span><b>${f(a.federated_val_rmse)}</b>val RMSE</span>
       <span><b>${a.max_round ?? 0}</b>rounds completed (max across labs)</span>
       <span><b>${a.submissions ?? 0}</b>weight submissions</span>
       <span><b>${(a.training_samples ?? 0).toLocaleString()}</b>training samples (per round)</span>
       <span><b>${active}/6</b>labs participating</span>`;

  document.getElementById('grid').innerHTML = Object.entries(s.labs).map(([n, st]) => `
    <div class="card ${st}">
      <h2><span class="dot"></span>Lab ${n}</h2>
      <div class="state">FL participation: <b>${st.toUpperCase()}</b></div>
      <button onclick="toggle(${n}, '${st === 'active' ? 'off' : 'on'}')"
              ${st === 'unreachable' ? 'disabled' : ''}>
        ${st === 'active' ? 'Leave federation' : 'Join federation'}
      </button>
      <div class="links">
        <a href="http://localhost:300${n}/RDFoutputCattleSampleLab${n}.ttl" target="_blank">pod data</a>
        <a href="http://localhost:300${n}/fl/config.ttl" target="_blank">fl config</a>
      </div>
    </div>`).join('');
}

async function toggle(n, action) {
  await fetch(`/api/toggle/${n}/${action}`, {method: 'POST'});
  refresh();
}

refresh();
setInterval(refresh, 5000);
</script>
</body>
</html>"""


@app.route("/")
def index():
    return render_template_string(PAGE)


@app.route("/logo.jpg")
def logo():
    # Official DECIDE project logo (decideproject.eu), shipped with the image.
    return send_file("decide-logo.jpg", mimetype="image/jpeg")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8090)
