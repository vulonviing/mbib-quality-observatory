"""Deterministic label-noise lower bound via cross-task conflict detection.

If the *exact same sentence* appears in two MBIB tasks with different labels,
that is incontrovertible evidence of labeling inconsistency — no probe needed.
This module finds those cases and produces a per-pair conflict report.

This is the strongest possible noise signal we can extract: it does not depend
on cleanlab, embeddings, or any model. It is purely a join over the parquet
caches.
"""
from __future__ import annotations

from itertools import combinations

import pandas as pd

from . import config as C
from . import data as D


def _load_all_tasks() -> dict[str, pd.DataFrame]:
    out = {}
    for task in D.cached_tasks():
        df = D.load_cached(task)[[C.TEXT_COL, C.LABEL_COL]].copy()
        # Normalize text so trivial whitespace differences don't hide matches.
        df[C.TEXT_COL] = df[C.TEXT_COL].astype(str).str.strip()
        df = df.drop_duplicates(subset=[C.TEXT_COL])
        out[task] = df
    return out


def find_label_conflicts() -> dict:
    """For every pair of cached tasks, find sentences that appear in both
    with different labels.

    Returns:
        {
            "per_pair": [
                {
                    "task_a": ..., "task_b": ...,
                    "n_shared": ..., "n_conflicts": ..., "conflict_rate": ...,
                    "examples": [...]
                },
                ...
            ],
            "per_task_conflict_membership": {task: n_unique_conflict_rows},
            "totals": {...}
        }
    """
    tasks = _load_all_tasks()
    per_pair = []
    per_task_conflict_rows: dict[str, set[str]] = {t: set() for t in tasks}

    for a, b in combinations(sorted(tasks.keys()), 2):
        merged = tasks[a].merge(
            tasks[b],
            on=C.TEXT_COL,
            suffixes=(f"_{a}", f"_{b}"),
        )
        if merged.empty:
            continue
        n_shared = len(merged)
        conflicts = merged[merged[f"{C.LABEL_COL}_{a}"] != merged[f"{C.LABEL_COL}_{b}"]]
        n_conf = len(conflicts)
        if n_conf == 0:
            per_pair.append({
                "task_a": a, "task_b": b,
                "n_shared": int(n_shared),
                "n_conflicts": 0,
                "conflict_rate": 0.0,
                "examples": [],
            })
            continue

        for txt in conflicts[C.TEXT_COL]:
            per_task_conflict_rows[a].add(txt)
            per_task_conflict_rows[b].add(txt)

        examples = conflicts.head(5)[
            [C.TEXT_COL, f"{C.LABEL_COL}_{a}", f"{C.LABEL_COL}_{b}"]
        ].to_dict(orient="records")

        per_pair.append({
            "task_a": a,
            "task_b": b,
            "n_shared": int(n_shared),
            "n_conflicts": int(n_conf),
            "conflict_rate": round(n_conf / n_shared, 4),
            "examples": examples,
        })

    per_task_membership = {
        t: int(len(rows)) for t, rows in per_task_conflict_rows.items()
    }
    totals = {
        "n_pairs_examined": len(per_pair),
        "n_pairs_with_conflicts": sum(1 for p in per_pair if p["n_conflicts"] > 0),
        "total_conflict_rows_unique_per_task_sum": sum(per_task_membership.values()),
    }
    return {
        "per_pair": per_pair,
        "per_task_conflict_membership": per_task_membership,
        "totals": totals,
    }
