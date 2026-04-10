"""Run two extra validation passes on top of the existing pipeline:

1. Probe ensemble + agreement matrix (cleanlab on MiniLM + BGE-small + E5-small
   over the same sampled rows, then count unanimous / majority / disputed rows).
2. Cross-task label conflicts (same sentence, different label across MBIB
   tasks — a deterministic noise lower bound, no model needed).

Usage (from project root, with .venv active):
    python -m scripts.run_extra_validation

Outputs:
    results/07_label_noise_with_indices.json
    results/07_probe_agreement.json
    results/07_probe_agreement.csv
    results/08_cross_task_conflicts.json
    results/08_cross_task_conflicts_summary.csv
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src import config as C
from src import data as D
from src.noise import estimate_label_issues_multi
from src.agreement import compute_agreement
from src.cross_task_conflicts import find_label_conflicts


def _strip_indices(probe_result: dict) -> dict:
    """Drop the bulky `issue_indices` from a probe result before serializing
    the per-task noise file (we keep them only in memory for agreement)."""
    out = {k: v for k, v in probe_result.items() if k != "issue_indices"}
    return out


def run_noise_with_agreement() -> tuple[dict, dict]:
    tasks = D.cached_tasks()
    if not tasks:
        raise RuntimeError("No cached parquets in data/processed. Run notebook 01 first.")

    full_noise: dict[str, dict] = {}
    agreement: dict[str, dict] = {}

    for task in tasks:
        print(f"[noise] {task} ...", flush=True)
        df = D.load_cached(task)
        result = estimate_label_issues_multi(df)
        n_sampled = result["n_sampled"]
        probe_results = result["probes"]

        # Compute agreement BEFORE stripping indices.
        agreement[task] = compute_agreement(probe_results, n_sampled=n_sampled)

        # Strip indices for the on-disk noise file (keeps it small).
        result["probes"] = {p: _strip_indices(r) for p, r in probe_results.items()}
        full_noise[task] = result

    return full_noise, agreement


def main():
    results_dir: Path = C.RESULTS_DIR
    results_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Step 1/2: Three-model cleanlab ensemble + agreement")
    print("=" * 60)
    full_noise, agreement = run_noise_with_agreement()

    (results_dir / "07_label_noise_with_indices.json").write_text(
        json.dumps(full_noise, indent=2, default=str)
    )
    (results_dir / "07_probe_agreement.json").write_text(
        json.dumps(agreement, indent=2)
    )

    # Flat CSV view of the agreement matrix.
    rows = []
    for task, agg in agreement.items():
        row = {
            "task": task,
            "n_sampled": agg["n_sampled"],
            "n_unanimous_issues": agg["n_unanimous_issues"],
            "n_majority_issues": agg["n_majority_issues"],
            "n_disputed": agg["n_disputed"],
            "n_union_flagged": agg["n_union_flagged"],
            "unanimous_rate": agg["unanimous_rate"],
            "union_rate": agg["union_rate"],
        }
        for p, n in agg["per_probe_flagged"].items():
            row[f"flagged_{p}"] = n
        rows.append(row)
    pd.DataFrame(rows).to_csv(results_dir / "07_probe_agreement.csv", index=False)

    print("\n[agreement summary]")
    for r in rows:
        print(
            f"  {r['task']:18s}  unanimous={r['n_unanimous_issues']:4d}  "
            f"disputed={r['n_disputed']:4d}  unanimous_rate={r['unanimous_rate']:.3f}"
        )

    print()
    print("=" * 60)
    print("Step 2/2: Cross-task label conflicts (deterministic)")
    print("=" * 60)
    conflicts = find_label_conflicts()

    (results_dir / "08_cross_task_conflicts.json").write_text(
        json.dumps(conflicts, indent=2, default=str)
    )

    summary_rows = [
        {
            "task_a": p["task_a"],
            "task_b": p["task_b"],
            "n_shared": p["n_shared"],
            "n_conflicts": p["n_conflicts"],
            "conflict_rate": p["conflict_rate"],
        }
        for p in conflicts["per_pair"]
    ]
    df_pairs = pd.DataFrame(summary_rows).sort_values("n_conflicts", ascending=False)
    df_pairs.to_csv(results_dir / "08_cross_task_conflicts_summary.csv", index=False)

    print("\n[top conflicting task pairs]")
    for _, r in df_pairs.head(10).iterrows():
        print(
            f"  {r['task_a']:18s}  {r['task_b']:18s}  "
            f"shared={int(r['n_shared']):6d}  conflicts={int(r['n_conflicts']):6d}  "
            f"rate={r['conflict_rate']:.3f}"
        )

    print("\n[per-task unique conflict rows]")
    for t, n in sorted(
        conflicts["per_task_conflict_membership"].items(),
        key=lambda kv: kv[1],
        reverse=True,
    ):
        print(f"  {t:18s}  {n:6d}")

    print("\nDone. Results in:", results_dir)


if __name__ == "__main__":
    main()
