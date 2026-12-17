"""
evaluate_fl.py - Test-set evaluation + plots for the federated model

GOVERNANCE NOTE: this is a SEPARATE, offline evaluation - NOT part of the live
dashboard. It pools each lab's test-set ACTUAL positive-sample-rate values
together with the model's predictions to draw overall plots. Actual target
values therefore leave the labs here, so this is run only where data sharing
is permitted (e.g. the consortium / thesis), exactly like the baseline's
test_predictions_fl.csv. The live dashboard shows only aggregate metrics.

What it does, for the BEST global model (fetched from the FL server):
  1. For each lab: authenticate as that lab's agent, fetch its pod data,
     rebuild features, and run the global model on the lab's TEST split.
  2. Pool (actual, predicted, country, pathogen, month) across all labs.
  3. Report overall test R2 / MAE / RMSE.
  4. Write:
       results/test_predictions_fl.csv
       results/1_overall_actual_vs_predicted.png
       results/7_time_series_overall.png

NOTE: the target is the POSITIVE SAMPLE RATE (positives / tested), labelled as
such on every axis and title - it is not disease prevalence.

Run (one-shot container, after a convergence run):
    docker compose run --rm fl-evaluator
"""

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import torch

import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

ALGO = "Ontology-Driven Horizontal Federated Learning (GCN + FedAvg)"
TARGET = "Positive Sample Rate"  # positives / tested  (NOT prevalence)
LABS = [1, 2, 3, 4, 5, 6]
RESULTS = Path(os.environ.get("RESULTS_DIR", "/app/results"))
FL_SERVER = os.environ.get("FL_SERVER_URL", "http://fl-server:7071/api/fl_server")
IDENT = os.environ.get("FL_IDENTITIES_FILE", "")
# Optional shared ontology URL (e.g. the published LHO); empty = each lab's own pod copy
_SHARED_ONTOLOGY_URL = os.environ.get("ONTOLOGY_URL", "")


def _lab_session(lab_id):
    """Authenticated session as lab N's agent (or anonymous if no identities)."""
    if IDENT and Path(IDENT).exists():
        try:
            cred = json.load(open(IDENT))["labs"][str(lab_id)]
            from solid_auth import SolidSession
            return SolidSession(cred["idp"], cred["id"], cred["secret"])
        except Exception as e:
            print(f"  [warn] lab {lab_id} identity unusable ({e}) - anonymous")
    return requests


def _fetch_best_weights():
    """Get the BEST global model weights from the FL server (get_best)."""
    import base64, io
    r = requests.get(f"{FL_SERVER}?action=get_best", timeout=60)
    r.raise_for_status()
    body = r.json()
    if not body.get("success"):
        raise RuntimeError("server has no global model yet - run a convergence first")
    buf = io.BytesIO(base64.b64decode(body["weights"]))
    data = np.load(buf, allow_pickle=True)
    print(f"  best federated val R2 reported by server: {body.get('best_federated_val_r2')}")
    return {k: torch.from_numpy(data[k]) for k in data.files}


def _predict_lab(lab_id, best_weights):
    """Build features from lab's pod, run the best model on its TEST split.
    Returns a DataFrame: actual, predicted, Country, Pathogen, YearMonth."""
    from fl_config import from_env, load_global_categories
    import feature_builder as fb
    from feature_builder import (fetch_categories_from_ontology,
                                 build_features_for_lab)
    from graph_builder import build_graph
    from fl_client import FLClient

    # Point config at THIS lab's own CSS (port 300N), not the from_env default.
    os.environ["LAB_ID"] = str(lab_id)
    os.environ["POD_URL"] = f"http://localhost:300{lab_id}/RDFoutputCattleSampleLab{lab_id}.ttl"
    os.environ["ONTOLOGY_URL"] = (_SHARED_ONTOLOGY_URL or
                                  f"http://localhost:300{lab_id}/ontology/LiveStockHealthOntology.rdf")
    cfg = from_env()
    http = _lab_session(lab_id)
    gdir = cfg["global_output_dir"]
    gdir.mkdir(parents=True, exist_ok=True)

    # Categories (shared global vocabulary from the ontology) - cache once.
    cat_pkl = gdir / "categorical_classes.pkl"
    if not cat_pkl.exists():
        import pickle
        cats = fetch_categories_from_ontology(cfg["ontology_url"], http=http)
        pickle.dump(cats, open(cat_pkl, "wb"))
    feature_dim = load_global_categories(pkl_path=cat_pkl)

    # Graph (shared) - build/cache once.
    gpath = gdir / "graph_structure.pt"
    if gpath.exists():
        graph = torch.load(gpath, weights_only=False)
    else:
        graph = build_graph(ontology_url=cfg["ontology_url"], output_dir=gdir, http=http)

    # Build features into a temp dir so we get X_test/meta_test for this lab.
    tmp = Path(tempfile.mkdtemp())
    build_features_for_lab(lab_id=lab_id, pod_url=cfg["pod_url"],
                           ontology_url=cfg["ontology_url"], output_dir=tmp, http=http)

    if not (tmp / "X_test.npy").exists():
        print(f"  [lab {lab_id}] no test split - skipping")
        return None

    # FLClient builds the model + maps nodes; we load the best global weights.
    client = FLClient(
        lab_id=lab_id, device=torch.device("cpu"),
        edge_index=graph["edge_index"], node_to_id=graph["node_to_id"],
        num_nodes=graph["num_nodes"], feature_dim=feature_dim, output_dir=tmp,
    )
    client.set_weights(best_weights)
    client.model.eval()

    X_test = np.load(tmp / "X_test.npy")
    y_test = np.load(tmp / "y_test.npy")
    meta = pd.read_csv(tmp / "meta_test.csv")
    node_ids = client._map_to_node_ids(meta)

    with torch.no_grad():
        feats = torch.from_numpy(X_test).float()
        nids = torch.from_numpy(node_ids).long()
        preds = client.model(feats, nids, graph["edge_index"]).cpu().numpy().ravel()

    out = pd.DataFrame({
        "lab": lab_id,
        "actual": np.asarray(y_test).ravel(),
        "predicted": preds,
        "Country": meta.get("Country"),
        "Pathogen": meta.get("Pathogen"),
        "YearMonth": meta.get("YearMonth"),
        "Breed": meta.get("Breed"),
        "SampleType": meta.get("SampleType"),
        "DiagnosticTest": meta.get("DiagnosticTest"),
        "Tested": meta.get("Tested"),
    })
    print(f"  [lab {lab_id}] {len(out)} test points")
    return out


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    print("Fetching best global model...")
    best = _fetch_best_weights()

    frames = []
    for lab in LABS:
        try:
            df = _predict_lab(lab, best)
            if df is not None:
                frames.append(df)
        except Exception as e:
            print(f"  [lab {lab}] evaluation failed: {e}")

    if not frames:
        raise SystemExit("No test predictions collected.")

    allp = pd.concat(frames, ignore_index=True)
    allp.to_csv(RESULTS / "test_predictions_fl.csv", index=False)

    a, p = allp["actual"].values, allp["predicted"].values
    r2 = r2_score(a, p); mae = mean_absolute_error(a, p)
    rmse = float(np.sqrt(mean_squared_error(a, p)))
    metr = f"R2 = {r2:.4f}   MAE = {mae*100:.2f}%   RMSE = {rmse*100:.2f}%"
    print(f"\nOVERALL TEST (all countries): {metr}")

    # --- 1_overall_actual_vs_predicted.png --------------------------------
    fig, ax = plt.subplots(figsize=(7, 7))
    countries = allp["Country"].fillna("NA").unique()
    cmap = plt.cm.tab10
    for i, c in enumerate(sorted(countries)):
        m = allp["Country"].fillna("NA") == c
        ax.scatter(allp.loc[m, "actual"], allp.loc[m, "predicted"],
                   s=14, alpha=0.6, color=cmap(i % 10), label=str(c))
    lim = max(float(np.nanmax(a)), float(np.nanmax(p)), 0.01) * 1.05
    ax.plot([0, lim], [0, lim], "k--", lw=1, label="perfect")
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_xlabel(f"Actual {TARGET}")
    ax.set_ylabel(f"Predicted {TARGET}")
    ax.set_title(f"Overall Actual vs Predicted {TARGET}\n{ALGO}\n{metr}", fontsize=10)
    ax.legend(fontsize=8, title="Country", loc="upper left")
    fig.tight_layout(); fig.savefig(RESULTS / "1_overall_actual_vs_predicted.png", dpi=150)
    plt.close(fig)

    # --- 7_time_series_overall.png ----------------------------------------
    if allp["YearMonth"].notna().any():
        ts = (allp.dropna(subset=["YearMonth"])
                  .groupby("YearMonth")[["actual", "predicted"]].mean().reset_index())
        ts["YearMonth"] = pd.to_datetime(ts["YearMonth"], errors="coerce")
        ts = ts.sort_values("YearMonth")
        fig, ax = plt.subplots(figsize=(11, 5))
        ax.plot(ts["YearMonth"], ts["actual"], "-o", ms=3, label=f"Actual {TARGET}")
        ax.plot(ts["YearMonth"], ts["predicted"], "-o", ms=3, label=f"Predicted {TARGET}")
        ax.set_xlabel("Month"); ax.set_ylabel(TARGET)
        ax.set_title(f"Overall {TARGET} over time (all countries)\n{ALGO}\n{metr}",
                     fontsize=10)
        ax.legend(fontsize=9); ax.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(RESULTS / "7_time_series_overall.png", dpi=150)
        plt.close(fig)
    else:
        print("  [warn] no YearMonth in metadata - skipping time series plot")

    print(f"\nWrote to {RESULTS}:")
    print("  test_predictions_fl.csv")
    print("  1_overall_actual_vs_predicted.png")
    print("  7_time_series_overall.png")


if __name__ == "__main__":
    main()
