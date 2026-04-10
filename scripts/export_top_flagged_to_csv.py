#!/usr/bin/env python3
"""Export per-task CSVs of consensus-flagged rows for manual audit.

Uses `suspicion.rows` from `results/03_label_noise.json` and writes one CSV
per task plus a combined file. These exports are lightweight views over the
committed JSON; they do not create new model outputs.

Usage (from project root):
    python scripts/export_top_flagged_to_csv.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config as C  # noqa: E402


def main() -> None:
    src = C.RESULTS_DIR / "03_label_noise.json"
    if not src.exists():
        raise SystemExit(f"Missing {src}. Run notebook 03_duplicates_and_noise.ipynb first.")

    noise = json.loads(src.read_text())
    out_dir = C.RESULTS_DIR / "03_top_flagged_csv"
    out_dir.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict] = []

    for task, payload in noise.items():
        suspicion_rows = payload.get("suspicion", {}).get("rows") or []
        if not suspicion_rows:
            continue

        df = pd.DataFrame(suspicion_rows)
        if "suspicion_score" in df.columns:
            df = df[df["suspicion_score"] > 0].copy()
        if df.empty:
            continue

        df = df.sort_values(
            ["suspicion_score", "min_confidence_in_given"],
            ascending=[False, True],
        ).reset_index(drop=True)
        df["rank"] = range(1, len(df) + 1)
        keep = [
            "task",
            "rank",
            "sample_idx",
            "suspicion_score",
            "consensus_level",
            "vote_minilm",
            "vote_bge_small",
            "vote_e5_small",
            "confidence_in_given_minilm",
            "confidence_in_given_bge_small",
            "confidence_in_given_e5_small",
            "min_confidence_in_given",
            "given_label",
            "text",
        ]
        rows = df[[c for c in keep if c in df.columns]].to_dict(orient="records")

        all_rows.extend(rows)

        if rows:
            df = pd.DataFrame(rows)
            df = df.sort_values(["suspicion_score", "rank"], ascending=[False, True])
            path = out_dir / f"{task}_top_flagged.csv"
            df.to_csv(path, index=False)

    if all_rows:
        combined = pd.DataFrame(all_rows)
        combined = combined.sort_values(["task", "suspicion_score", "rank"], ascending=[True, False, True])
        combined.to_csv(out_dir / "_all_tasks_top_flagged.csv", index=False)

    print(f"Wrote per-task CSVs to {out_dir}/")
    if all_rows:
        print(f"Combined: {out_dir / '_all_tasks_top_flagged.csv'}")


if __name__ == "__main__":
    main()
