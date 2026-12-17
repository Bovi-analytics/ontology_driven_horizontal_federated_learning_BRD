"""Compute the tables of the paper from the prediction files of finished runs.

reproduce_paper.ps1 calls this script. It can also be run on its own:
    python make_paper_tables.py --runs results/paper

Input, one folder per run (seeds 42 to 46 by default):
    <runs>/<gcn|nogcn>_centralized_seed<N>/test_predictions_gru.csv
    <runs>/<gcn|nogcn>_solidfl_seed<N>/test_predictions_fl.csv
    centralized/outputs/aggregated_data.csv   (used for the two simple forecasts)

Output, in <runs>/tables/ (not tracked by Git; contains no raw records):
    overall.csv               both models and the two simple forecasts
    by_<category>.csv         results per pathogen, breed, sample type,
                              diagnostic test, country, and laboratory
    gcn_effect_overall.csv    R2, MAE, and RMSE with and without the GCN
    gcn_effect_centralized.csv, gcn_effect_solidfl.csv
                              R2 with and without the GCN, per category
    training_stops.csv        best epoch (centralized) and number of rounds
                              per laboratory (SolidFL)
    summary.md                all tables in one Markdown file

Metrics are computed with scikit-learn. MAE, RMSE, and the mean error are in
percentage points. Mean and SD are over the runs (SD with n - 1). Results with
and without the GCN are compared with a two-sided paired t-test over the runs
(scipy.stats.ttest_rel), not adjusted for multiple tests. The centralized model
and SolidFL are not tested against each other, because their test sets differ.
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

HERE = Path(__file__).resolve().parent
PREDICTIONS = {"centralized": "test_predictions_gru.csv", "solidfl": "test_predictions_fl.csv"}
RENAME = {"actual": "y", "predicted": "p", "true_prevalence": "y", "predicted_prevalence": "p"}
CATEGORIES = ["Pathogen", "Breed", "SampleType", "DiagnosticTest", "Country"]
SERIES_KEY = ["Country", "Pathogen", "Breed", "SampleType", "DiagnosticTest"]
METRICS = ["R2", "MAE", "RMSE", "ME"]


def metrics(d):
    y, p = d["y"].to_numpy(float), d["p"].to_numpy(float)
    return {
        "N": len(y),
        "R2": r2_score(y, p),
        "MAE": 100 * mean_absolute_error(y, p),
        "RMSE": 100 * np.sqrt(mean_squared_error(y, p)),
        "ME": 100 * float(np.mean(p - y)),
    }


def load(runs, setup, model, seed):
    path = runs / f"{setup}_{model}_seed{seed}" / PREDICTIONS[model]
    d = pd.read_csv(path).rename(columns=RENAME)
    keys = [c for c in ["lab", *SERIES_KEY, "YearMonth"] if c in d.columns]
    return d.sort_values(keys).reset_index(drop=True)


def summary(frames):
    per_run = pd.DataFrame([metrics(d) for d in frames])
    row = {"N": int(per_run["N"].iloc[0]), "Runs": len(frames)}
    for m in METRICS:
        row[f"{m}_mean"] = per_run[m].mean()
        row[f"{m}_sd"] = per_run[m].std(ddof=1)
    row["R2_per_seed"] = "; ".join(f"{v:.3f}" for v in per_run["R2"])
    return row


def by_group(frames, column):
    groups = sorted(frames[0][column].dropna().unique(), key=str)
    return {g: [d[d[column] == g] for d in frames] for g in groups}


def compare(with_frames, without_frames, metric):
    """One metric with and without the GCN: mean, SD, difference, and paired t-test."""
    a = np.array([metrics(d)[metric] for d in with_frames])
    b = np.array([metrics(d)[metric] for d in without_frames])
    test = stats.ttest_rel(a, b)
    return {
        "N": len(with_frames[0]),
        "With_mean": a.mean(), "With_sd": a.std(ddof=1),
        "Without_mean": b.mean(), "Without_sd": b.std(ddof=1),
        "Difference": (a - b).mean(), "t": test.statistic, "df": len(a) - 1, "p": test.pvalue,
    }


def simple_forecasts(test, aggregated_file):
    """Persistence and seasonal naive forecasts on the centralized test records."""
    agg = pd.read_csv(aggregated_file, parse_dates=["YearMonth"]).sort_values("YearMonth")
    series = {k: g.set_index("YearMonth")["Prevalence"] for k, g in agg.groupby(SERIES_KEY)}
    test = test.copy()
    test["YearMonth"] = pd.to_datetime(test["YearMonth"])
    last, same_month = [], []
    for _, r in test.iterrows():
        s = series.get(tuple(r[k] for k in SERIES_KEY))
        before = s[s.index < r["YearMonth"]] if s is not None else pd.Series(dtype=float)
        last.append(before.iloc[-1] if len(before) else np.nan)
        one_year = r["YearMonth"] - pd.DateOffset(years=1)
        same_month.append(s.get(one_year, np.nan) if s is not None else np.nan)
    rows = []
    for name, pred in (("Persistence", last), ("Seasonal naive", same_month)):
        pred = np.array(pred, float)
        ok = ~np.isnan(pred)
        m = metrics(pd.DataFrame({"y": test["y"].to_numpy(float)[ok], "p": pred[ok]}))
        rows.append({"Model": name, "Setup": "-", "N": m["N"], "Runs": 1, "R2_mean": m["R2"], "MAE_mean": m["MAE"],
                     "RMSE_mean": m["RMSE"], "ME_mean": m["ME"], "R2_per_seed": f"covers {ok.sum()} of {len(ok)} records"})
    return rows


def read_log(path):
    """Read a log file; logs written by Windows PowerShell are UTF-16, others UTF-8."""
    raw = path.read_bytes()
    encoding = "utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8"
    return raw.decode(encoding, errors="replace")


def training_stops(runs, setup, seeds):
    rows = []
    for seed in seeds:
        log = runs / f"{setup}_centralized_seed{seed}" / "train.log"
        if log.exists():
            found = re.findall(r"Best validation R\^2: \S+ at epoch (\d+)", read_log(log))
            if found:
                rows.append({"Model": "centralized", "Setup": setup, "Seed": seed, "Lab": "-", "Stopped_at": int(found[-1]), "Unit": "best epoch"})
        for lab in range(1, 7):
            log = runs / f"{setup}_solidfl_seed{seed}" / "logs" / f"sidecar-lab{lab}.log"
            if log.exists():
                found = re.findall(r"CONVERGENCE COMPLETE - (\d+) rounds", read_log(log))
                if found:
                    rows.append({"Model": "solidfl", "Setup": setup, "Seed": seed, "Lab": lab, "Stopped_at": int(found[-1]), "Unit": "rounds"})
    return rows


def markdown(df, digits=3):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = [f"{r[c]:.{digits}f}" if isinstance(r[c], float) else str(r[c]) for c in cols]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", default=str(HERE / "results" / "paper"))
    parser.add_argument("--seeds", default="42,43,44,45,46")
    parser.add_argument("--aggregated", default=str(HERE / "centralized" / "outputs" / "aggregated_data.csv"))
    args = parser.parse_args()

    runs = Path(args.runs)
    seeds = [int(s) for s in args.seeds.split(",")]
    out = runs / "tables"
    out.mkdir(parents=True, exist_ok=True)

    available = {}
    for model in PREDICTIONS:
        for setup in ("gcn", "nogcn"):
            if all((runs / f"{setup}_{model}_seed{s}" / PREDICTIONS[model]).exists() for s in seeds):
                available[model, setup] = [load(runs, setup, model, s) for s in seeds]
    if not available:
        raise SystemExit(f"No finished runs for seeds {seeds} in {runs}")

    report = ["# Paper tables", "", f"Runs: seeds {seeds}. Models and setups found: "
              + ", ".join(f"{m}/{s}" for m, s in available), ""]

    # Overall results and results per category
    overall = [{"Model": m, "Setup": s, **summary(frames)} for (m, s), frames in available.items()]
    if ("centralized", "gcn") in available:
        overall += simple_forecasts(available["centralized", "gcn"][0], args.aggregated)
    overall = pd.DataFrame(overall)
    overall.to_csv(out / "overall.csv", index=False)
    report += ["## Overall", "", markdown(overall.drop(columns="R2_per_seed")), ""]

    for column in CATEGORIES + ["lab"]:
        rows = []
        for (m, s), frames in available.items():
            if column in frames[0].columns:
                rows += [{"Model": m, "Setup": s, column: g, **summary(f)} for g, f in by_group(frames, column).items()]
        table = pd.DataFrame(rows)
        table.to_csv(out / f"by_{column}.csv", index=False)
        report += [f"## By {column}", "", markdown(table.drop(columns="R2_per_seed")), ""]

    # With and without the GCN
    effect = []
    for model in PREDICTIONS:
        if (model, "gcn") in available and (model, "nogcn") in available:
            a, b = available[model, "gcn"], available[model, "nogcn"]
            effect += [{"Model": model, "Metric": m, **compare(a, b, m)} for m in ("R2", "MAE", "RMSE")]
            rows = [{"Category": "Overall", "Group": "All records", **compare(a, b, "R2")}]
            for column in CATEGORIES:
                ga, gb = by_group(a, column), by_group(b, column)
                rows += [{"Category": column, "Group": g, **compare(ga[g], gb[g], "R2")} for g in ga]
            table = pd.DataFrame(rows)
            table.to_csv(out / f"gcn_effect_{model}.csv", index=False)
            report += [f"## With vs without GCN, R2 per category: {model}", "", markdown(table), ""]
    if effect:
        effect = pd.DataFrame(effect)
        effect.to_csv(out / "gcn_effect_overall.csv", index=False)
        report += ["## With vs without GCN, overall", "", markdown(effect), ""]

    # When training stopped
    stops = pd.DataFrame([r for setup in ("gcn", "nogcn") for r in training_stops(runs, setup, seeds)])
    if len(stops):
        stops.to_csv(out / "training_stops.csv", index=False)
        ranges = stops.groupby(["Model", "Setup", "Unit"])["Stopped_at"].agg(["min", "max"]).reset_index()
        report += ["## When training stopped", "", markdown(ranges), ""]

    (out / "summary.md").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    main()
