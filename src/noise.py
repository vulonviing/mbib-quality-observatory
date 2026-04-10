"""Label noise estimation via cleanlab confident learning.

The current pipeline uses three sentence-embedding probes:
- MiniLM
- BGE-small
- E5-small

Each probe generates out-of-fold class probabilities so cleanlab ranks label
issues using predictions from models that did not train on the evaluated rows.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict

from . import config as C
from . import data as D


_EMBED_MODELS: dict[str, object] = {}


def _sample_rows(
    df: pd.DataFrame,
    sample_limit: int,
) -> tuple[int, pd.DataFrame, list[str], np.ndarray]:
    n_total = len(df)
    sub = D.evaluation_sample(df, sample_limit=sample_limit)
    texts = sub[C.TEXT_COL].tolist()
    labels = sub[C.LABEL_COL].astype(int).values
    return n_total, sub, texts, labels


def _oof_logreg_pred_probs(X, y: np.ndarray, cv: int) -> np.ndarray:
    clf = LogisticRegression(max_iter=1000, solver="liblinear")
    return cross_val_predict(clf, X, y, cv=cv, method="predict_proba", n_jobs=1)


def _load_embed_model(probe: str):
    if probe in _EMBED_MODELS:
        return _EMBED_MODELS[probe]
    from sentence_transformers import SentenceTransformer

    model_name = C.LABEL_NOISE_MODEL_IDS[probe]
    _EMBED_MODELS[probe] = SentenceTransformer(model_name)
    return _EMBED_MODELS[probe]


def _embed_pred_probs(texts: list[str], y: np.ndarray, cv: int, probe: str) -> np.ndarray:
    model = _load_embed_model(probe)
    X = model.encode(texts, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
    return _oof_logreg_pred_probs(X, y, cv=cv)


def _pred_probs_for_probe(probe: str, texts: list[str], y: np.ndarray, cv: int) -> np.ndarray:
    if probe not in C.LABEL_NOISE_MODEL_IDS:
        raise ValueError(f"Unknown label-noise probe: {probe}")
    return _embed_pred_probs(texts, y, cv=cv, probe=probe)


def _summarize_probe(sub: pd.DataFrame, y: np.ndarray, pred_probs: np.ndarray, probe: str) -> dict:
    from cleanlab.filter import find_label_issues

    issues_idx = find_label_issues(
        labels=y,
        pred_probs=pred_probs,
        return_indices_ranked_by="self_confidence",
    )
    issue_rate = round(len(issues_idx) / len(sub), 4)

    top = sub.iloc[issues_idx[: C.LABEL_NOISE_TOP_K]].copy()
    top["pred_class"] = pred_probs[issues_idx[: C.LABEL_NOISE_TOP_K]].argmax(axis=1)
    top["confidence_in_given_label"] = pred_probs[issues_idx[: C.LABEL_NOISE_TOP_K], y[issues_idx[: C.LABEL_NOISE_TOP_K]]]
    samples = top[[C.TEXT_COL, C.LABEL_COL, "pred_class", "confidence_in_given_label"]].to_dict(orient="records")

    return {
        "model_name": C.LABEL_NOISE_MODEL_IDS[probe],
        "n_flagged": int(len(issues_idx)),
        "issue_rate_sample": issue_rate,
        "top_flagged": samples,
        # Full set of flagged sample-row indices (relative to `sub`).
        # Needed for cross-probe agreement analysis.
        "issue_indices": [int(i) for i in issues_idx],
    }


def estimate_label_issues(
    df: pd.DataFrame,
    sample_limit: int = C.LABEL_NOISE_SAMPLE_LIMIT,
    cv: int = C.LABEL_NOISE_CV,
    probe: str = C.LABEL_NOISE_PRIMARY_PROBE,
) -> dict:
    """Estimate label issues for a single probe."""
    n_total, sub, texts, y = _sample_rows(df, sample_limit=sample_limit)
    pred_probs = _pred_probs_for_probe(probe, texts, y, cv=cv)
    summary = _summarize_probe(sub, y, pred_probs, probe=probe)
    return {
        "probe": probe,
        "n_total": n_total,
        "n_sampled": len(sub),
        **summary,
    }


def estimate_label_issues_multi(
    df: pd.DataFrame,
    sample_limit: int = C.LABEL_NOISE_SAMPLE_LIMIT,
    cv: int = C.LABEL_NOISE_CV,
    probes: tuple[str, ...] = C.LABEL_NOISE_PROBES,
    default_probe: str = C.LABEL_NOISE_PRIMARY_PROBE,
) -> dict:
    """Estimate label issues for multiple probes on the same sampled rows."""
    n_total, sub, texts, y = _sample_rows(df, sample_limit=sample_limit)
    probe_results = {}
    for probe in probes:
        pred_probs = _pred_probs_for_probe(probe, texts, y, cv=cv)
        probe_results[probe] = _summarize_probe(sub, y, pred_probs, probe=probe)

    if default_probe not in probe_results and probe_results:
        default_probe = next(iter(probe_results))
    default_summary = probe_results.get(default_probe, {})

    return {
        "n_total": n_total,
        "n_sampled": len(sub),
        "default_probe": default_probe,
        "probes": probe_results,
        # Keep a top-level view for older consumers and quick inspection.
        "n_flagged": int(default_summary.get("n_flagged", 0)),
        "issue_rate_sample": default_summary.get("issue_rate_sample"),
        "top_flagged": default_summary.get("top_flagged", []),
    }
