"""MBIB loading and normalization. Defensive — the HF dataset has changed shape over time."""
from __future__ import annotations
import pandas as pd
from datasets import load_dataset, get_dataset_config_names, get_dataset_split_names

from . import config as C


def list_available_tasks() -> list[str]:
    """MBIB-base exposes one config ('default') with one split per bias task.

    We treat each split as a task. If the hub layout changes, fall back to
    configs.
    """
    try:
        configs = get_dataset_config_names(C.HF_DATASET)
    except (ConnectionError, FileNotFoundError, ValueError):
        return []
    if len(configs) == 1:
        try:
            return get_dataset_split_names(C.HF_DATASET, configs[0])
        except (ConnectionError, FileNotFoundError, ValueError):
            return configs
    return configs


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    text_candidates = ["text", "sentence", "Text", "Sentence", "content"]
    label_candidates = ["label", "labels", "Label", "class", "target"]
    text_col = next((c for c in text_candidates if c in df.columns), None)
    label_col = next((c for c in label_candidates if c in df.columns), None)
    if text_col is None or label_col is None:
        raise ValueError(f"Could not find text/label columns. Got: {df.columns.tolist()}")
    df = df.rename(columns={text_col: C.TEXT_COL, label_col: C.LABEL_COL})
    df = df[[C.TEXT_COL, C.LABEL_COL]].dropna()
    df[C.TEXT_COL] = df[C.TEXT_COL].astype(str).str.strip()
    df = df[df[C.TEXT_COL].str.len() > 0]
    # Coerce labels to int when possible
    try:
        df[C.LABEL_COL] = df[C.LABEL_COL].astype(int)
    except (ValueError, TypeError):
        pass
    return df.reset_index(drop=True)


def load_task(task: str) -> pd.DataFrame:
    """Load a single MBIB task (= one split of the 'default' config) as a normalized DataFrame.

    Strategy:
      1. Try load_dataset(HF_DATASET, 'default', split=task)  ← MBIB-base layout
      2. Try load_dataset(HF_DATASET, split=task)
      3. Try load_dataset(HF_DATASET, task) and concat all sub-splits
    """
    last_err = None
    for attempt in (
        lambda: load_dataset(C.HF_DATASET, "default", split=task).to_pandas(),
        lambda: load_dataset(C.HF_DATASET, split=task).to_pandas(),
        lambda: pd.concat(
            [s.to_pandas() for s in load_dataset(C.HF_DATASET, task).values()],
            ignore_index=True,
        ),
    ):
        try:
            df = attempt()
            return _normalize_columns(df)
        except (ConnectionError, FileNotFoundError, ValueError, KeyError, TypeError) as e:
            last_err = e
    raise RuntimeError(f"Could not load task '{task}': {last_err}")


def save_task(df: pd.DataFrame, task: str) -> str:
    out = C.DATA_PROCESSED / f"{task}.parquet"
    df.to_parquet(out, index=False)
    return str(out)


def load_cached(task: str) -> pd.DataFrame:
    return pd.read_parquet(C.DATA_PROCESSED / f"{task}.parquet")


def cached_tasks() -> list[str]:
    return sorted([p.stem for p in C.DATA_PROCESSED.glob("*.parquet")])


def evaluation_sample(df: pd.DataFrame, sample_limit: int = C.EVAL_SAMPLE_LIMIT) -> pd.DataFrame:
    """Canonical per-task subsample shared by every method that subsamples.

    Vocabulary summaries, near-duplicate search, the three cleanlab embedding
    probes, and the LLM validation pass all call this so they evaluate the
    same rows and can be intersected positionally.
    """
    n = min(len(df), sample_limit)
    return df.sample(n, random_state=C.SEED).reset_index(drop=True)
