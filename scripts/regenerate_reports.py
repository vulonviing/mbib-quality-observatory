"""Regenerate per-task markdown reports from the committed result summaries.

Usage (from project root):
    python -m scripts.regenerate_reports
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
REPORTS_DIR = ROOT / "reports"

PROBE_LABELS = {
    "minilm": "MiniLM",
    "bge_small": "BGE-small",
    "e5_small": "E5-small",
}


def pct(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}%}"


def overlap_summary(overlap_df: pd.DataFrame) -> dict[str, dict[str, int | str]]:
    best: dict[str, dict[str, int | str]] = {}
    for row in overlap_df.itertuples(index=False):
        shared = int(row.shared_sentences)
        if shared <= 0:
            continue
        for task, partner in ((row.task_a, row.task_b), (row.task_b, row.task_a)):
            current = best.get(task)
            if current is None or shared > current["shared_sentences"]:
                best[task] = {"partner": partner, "shared_sentences": shared}
    return best


def size_note(rank: int, n_tasks: int) -> str:
    if rank == 1:
        return "This is the largest task in the benchmark."
    if rank == n_tasks:
        return "This is the smallest task in the benchmark."
    if rank <= 2:
        return "This is one of the two largest tasks in the benchmark."
    if rank >= n_tasks - 1:
        return "This is one of the two smallest tasks in the benchmark."
    return f"Dataset size rank: {rank} of {n_tasks}."


def noise_note(rank: int, n_tasks: int) -> str:
    if rank == 1:
        return "This is the noisiest task in the current run."
    if rank <= 2:
        return "This is one of the two noisiest tasks in the current run."
    if rank >= n_tasks - 1:
        return "This is among the cleanest tasks in the current run."
    return f"Mean noise rank: {rank} of {n_tasks}."


def baseline_note(rank: int, n_tasks: int) -> str:
    if rank == 1:
        return "This is the strongest zero-shot transfer result in the benchmark."
    if rank <= 2:
        return "This is one of the stronger zero-shot transfer results in the benchmark."
    if rank >= n_tasks - 1:
        return "This is among the weakest zero-shot transfer results in the benchmark."
    return f"Macro-F1 rank: {rank} of {n_tasks}."


def llm_note(rank: int, n_tasks: int) -> str:
    if rank == 1:
        return "LLM disagreement is highest here, so the flagged pool looks especially unstable."
    if rank <= 2:
        return "LLM disagreement is high relative to the rest of the benchmark."
    if rank >= n_tasks - 1:
        return "LLM disagreement is low relative to the rest of the benchmark."
    return f"LLM disagreement rank: {rank} of {n_tasks}."


def build_report(
    task: str,
    master_row: pd.Series,
    llm_row: pd.Series,
    overlaps: dict[str, dict[str, int | str]],
    size_ranks: dict[str, int],
    noise_ranks: dict[str, int],
    baseline_ranks: dict[str, int],
    llm_ranks: dict[str, int],
    n_tasks: int,
) -> str:
    overlap = overlaps.get(task)
    if overlap:
        overlap_line = f"- Largest cross-task overlap: **{overlap['partner']} ({int(overlap['shared_sentences']):,} shared sentences)**"
    else:
        overlap_line = "- Largest cross-task overlap: **none in the committed overlap summary**"

    shift = float(llm_row["llm_pos_rate"] - llm_row["given_pos_rate"])
    if shift > 0:
        shift_text = f"up by {pct(shift)}"
    elif shift < 0:
        shift_text = f"down by {pct(abs(shift))}"
    else:
        shift_text = "unchanged"

    probe_lines = []
    for probe, label in PROBE_LABELS.items():
        col = f"noise_rate_{probe}"
        probe_lines.append(f"- {label} issue rate: **{pct(float(master_row[col]))}**")

    lines = [
        f"# Task: {task}",
        "",
        "## Snapshot",
        f"- Total rows: **{int(master_row['n_total']):,}**",
        f"- Mean sentence length: **{float(master_row['mean_words']):.2f} words**",
        f"- 95th-percentile length: **{int(master_row['p95_words'])} words**",
        f"- Exact duplicate rate: **{pct(float(master_row['exact_dup_rate']))}**",
        f"- Near-duplicate rate on the 5k sample: **{pct(float(master_row['near_dup_rate']))}**",
        overlap_line,
        f"- Unique cross-task conflict rows: **{int(master_row['cross_task_conflict_rows'])}**",
        f"- Read: {size_note(size_ranks[task], n_tasks)}",
        "",
        "## Label-Noise Audit",
        *probe_lines,
        f"- Rows flagged by at least one probe: **{int(master_row['suspicion_count_any']):,} / 5,000 ({pct(float(master_row['suspicion_rate_any']))})**",
        f"- Rows flagged by all three probes: **{int(master_row['suspicion_count_consensus_3of3']):,} / 5,000 ({pct(float(master_row['unanimous_rate']))})**",
        f"- Ambiguous flagged rows (1/3 or 2/3 votes): **{int(master_row['n_disputed']):,}**",
        f"- Read: {noise_note(noise_ranks[task], n_tasks)}",
        "",
        "## Baseline Transfer",
        f"- Accuracy: **{float(master_row['accuracy']):.4f}**",
        f"- Macro-F1: **{float(master_row['f1_macro']):.4f}**",
        f"- Positive-class F1: **{float(master_row['f1_biased']):.4f}**",
        f"- Evaluation sample: **{int(master_row['n_evaluated']):,} rows**",
        f"- Read: {baseline_note(baseline_ranks[task], n_tasks)}",
        "",
        "## LLM Judge Check",
        f"- Flagged rows reviewed: **{int(llm_row['n_evaluated'])}**",
        f"- Disagreement rate: **{pct(float(llm_row['disagree_rate']))}**",
        f"- Given positive rate: **{pct(float(llm_row['given_pos_rate']))}**",
        f"- LLM positive rate: **{pct(float(llm_row['llm_pos_rate']))}**",
        f"- Positive-rate shift: **{shift_text}**",
        f"- Positive-class F1 against the given labels: **{float(llm_row['f1_pos1']):.3f}**",
        f"- Read: {llm_note(llm_ranks[task], n_tasks)}",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    master = pd.read_csv(RESULTS_DIR / "05_master_summary.csv").set_index("task")
    llm = pd.read_csv(RESULTS_DIR / "06_llm_judge_summary.csv").set_index("task")
    overlap_df = pd.read_csv(RESULTS_DIR / "02_cross_task_overlap.csv")

    noise_cols = ["noise_rate_minilm", "noise_rate_bge_small", "noise_rate_e5_small"]
    master["mean_noise"] = master[noise_cols].mean(axis=1)

    n_tasks = len(master)
    size_ranks = master["n_total"].rank(ascending=False, method="dense").astype(int).to_dict()
    noise_ranks = master["mean_noise"].rank(ascending=False, method="dense").astype(int).to_dict()
    baseline_ranks = master["f1_macro"].rank(ascending=False, method="dense").astype(int).to_dict()
    llm_ranks = llm["disagree_rate"].rank(ascending=False, method="dense").astype(int).to_dict()
    overlaps = overlap_summary(overlap_df)

    for task in master.index:
        report = build_report(
            task=task,
            master_row=master.loc[task],
            llm_row=llm.loc[task],
            overlaps=overlaps,
            size_ranks=size_ranks,
            noise_ranks=noise_ranks,
            baseline_ranks=baseline_ranks,
            llm_ranks=llm_ranks,
            n_tasks=n_tasks,
        )
        path = REPORTS_DIR / f"{task}.md"
        path.write_text(report + "\n", encoding="utf-8")
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
