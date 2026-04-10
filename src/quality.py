"""Per-task quality metrics: balance, length, vocabulary, cross-task overlap."""
from __future__ import annotations
from collections import Counter
import pandas as pd
from . import config as C
from . import data as D


def label_balance(df: pd.DataFrame) -> dict:
    counts = df[C.LABEL_COL].value_counts().sort_index().to_dict()
    total = sum(counts.values())
    pct = {str(k): round(v / total, 4) for k, v in counts.items()}
    n_classes = len(counts)
    # Imbalance ratio: max / min
    if min(counts.values()) > 0:
        imbalance = round(max(counts.values()) / min(counts.values()), 2)
    else:
        imbalance = float("inf")
    return {
        "n_total": int(total),
        "n_classes": n_classes,
        "counts": {str(k): int(v) for k, v in counts.items()},
        "percentages": pct,
        "imbalance_ratio": imbalance,
    }


def length_stats(df: pd.DataFrame) -> dict:
    lens = df[C.TEXT_COL].str.split().str.len()
    return {
        "mean_words": round(float(lens.mean()), 2),
        "median_words": int(lens.median()),
        "std_words": round(float(lens.std()), 2),
        "min_words": int(lens.min()),
        "max_words": int(lens.max()),
        "p95_words": int(lens.quantile(0.95)),
    }


def vocab_stats(df: pd.DataFrame, top_n: int = 20) -> dict:
    sub = D.evaluation_sample(df)
    tokens = []
    for s in sub[C.TEXT_COL]:
        tokens.extend(t.lower() for t in s.split())
    counter = Counter(tokens)
    return {
        "vocab_size_sample": len(counter),
        "tokens_sample": sum(counter.values()),
        "top_tokens": counter.most_common(top_n),
    }


def task_summary(df: pd.DataFrame) -> dict:
    return {
        "balance": label_balance(df),
        "length": length_stats(df),
        "vocab": vocab_stats(df),
    }


def cross_task_text_overlap(task_to_df: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Pairwise count of identical sentences shared across tasks (lowercased)."""
    text_sets = {t: set(df[C.TEXT_COL].str.lower()) for t, df in task_to_df.items()}
    tasks = list(text_sets.keys())
    rows = []
    for i, a in enumerate(tasks):
        for b in tasks[i + 1:]:
            shared = len(text_sets[a] & text_sets[b])
            rows.append({"task_a": a, "task_b": b, "shared_sentences": shared})
    df = pd.DataFrame(rows, columns=["task_a", "task_b", "shared_sentences"])
    if df.empty:
        return df
    return df.sort_values("shared_sentences", ascending=False).reset_index(drop=True)
