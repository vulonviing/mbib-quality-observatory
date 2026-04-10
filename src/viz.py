"""Plotting helpers shared between notebooks and the Streamlit app."""
from __future__ import annotations
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from . import config as C

sns.set_theme(style="whitegrid", context="notebook")


def plot_label_balance(df: pd.DataFrame, ax=None, title: str = "Label balance"):
    ax = ax or plt.gca()
    counts = df[C.LABEL_COL].value_counts().sort_index()
    sns.barplot(x=counts.index.astype(str), y=counts.values, ax=ax)
    ax.set_title(title)
    ax.set_xlabel("class")
    ax.set_ylabel("count")
    return ax


def plot_length_hist(df: pd.DataFrame, ax=None, title: str = "Sentence length (words)"):
    ax = ax or plt.gca()
    lens = df[C.TEXT_COL].str.split().str.len()
    sns.histplot(lens, bins=50, ax=ax)
    ax.set_title(title)
    ax.set_xlabel("words")
    return ax


def plot_overlap_heatmap(overlap_df: pd.DataFrame, tasks: list[str], ax=None):
    ax = ax or plt.gca()
    mat = pd.DataFrame(0, index=tasks, columns=tasks)
    for _, row in overlap_df.iterrows():
        mat.loc[row["task_a"], row["task_b"]] = row["shared_sentences"]
        mat.loc[row["task_b"], row["task_a"]] = row["shared_sentences"]
    sns.heatmap(mat, annot=True, fmt="d", cmap="Reds", ax=ax)
    ax.set_title("Cross-task shared sentences")
    return ax


def plot_quality_summary(summary_df: pd.DataFrame, ax=None):
    """summary_df: rows = tasks, columns include duplicate and label-noise rates."""
    ax = ax or plt.gca()
    probe_cols = [f"noise_rate_{probe}" for probe in C.LABEL_NOISE_PROBES if f"noise_rate_{probe}" in summary_df.columns]
    cols = [
        c
        for c in [
            "exact_dup_rate",
            "near_dup_rate",
            "noise_rate",
            *probe_cols,
        ]
        if c in summary_df.columns
    ]
    if "noise_rate" in cols and "noise_rate_minilm" in cols:
        cols.remove("noise_rate")
    if not cols:
        return ax
    melt = summary_df.reset_index().melt(id_vars="task", value_vars=cols, var_name="metric", value_name="rate")
    melt["metric"] = melt["metric"].replace(
        {
            "exact_dup_rate": "Exact dup",
            "near_dup_rate": "Near dup",
            "noise_rate": "Noise (MiniLM)",
            "noise_rate_minilm": "Noise (MiniLM)",
            "noise_rate_bge_small": "Noise (BGE-small)",
            "noise_rate_e5_small": "Noise (E5-small)",
        }
    )
    sns.barplot(data=melt, x="task", y="rate", hue="metric", ax=ax)
    ax.set_title("Per-task quality rates")
    ax.tick_params(axis="x", rotation=30)
    return ax
