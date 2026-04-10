"""Cross-probe agreement analysis for cleanlab label-noise probes.

Given the per-probe `issue_indices` returned by `noise.estimate_label_issues_multi`,
compute how many flagged rows are unanimous across all probes vs. disputed.
This is the "ensemble" view: a row is high-confidence noise only if every
probe independently flags it.
"""
from __future__ import annotations

from typing import Mapping


def compute_agreement(probe_results: Mapping[str, dict], n_sampled: int) -> dict:
    """Aggregate per-probe flagged sets into an ensemble view.

    Returns counts of rows flagged by exactly k probes (k = 0..K), the
    unanimous-issue rate, and the union/intersection sizes.
    """
    probes = list(probe_results.keys())
    sets = {p: set(probe_results[p].get("issue_indices", [])) for p in probes}
    K = len(probes)

    # For each row index that any probe flagged, count how many probes voted.
    union = set().union(*sets.values()) if sets else set()
    vote_counts = {idx: sum(1 for p in probes if idx in sets[p]) for idx in union}

    by_k = {k: 0 for k in range(K + 1)}
    by_k[0] = n_sampled - len(union)
    for v in vote_counts.values():
        by_k[v] += 1

    intersection = set.intersection(*sets.values()) if sets else set()
    majority_threshold = (K // 2) + 1
    n_majority = sum(1 for v in vote_counts.values() if v >= majority_threshold)

    return {
        "probes": probes,
        "n_sampled": int(n_sampled),
        "per_probe_flagged": {p: len(sets[p]) for p in probes},
        "n_flagged_by_k_probes": {str(k): int(v) for k, v in by_k.items()},
        "n_unanimous_issues": int(len(intersection)),
        "n_majority_issues": int(n_majority),
        "n_disputed": int(len(union) - len(intersection)),
        "n_union_flagged": int(len(union)),
        "unanimous_rate": round(len(intersection) / n_sampled, 4),
        "union_rate": round(len(union) / n_sampled, 4),
    }
