"""Near-duplicate detection via sentence-transformer cosine similarity."""
from __future__ import annotations
import numpy as np
import pandas as pd
from . import config as C
from . import data as D


def _embed(texts: list[str]):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(C.NEAR_DUP_MODEL)
    return model.encode(texts, batch_size=64, show_progress_bar=False, normalize_embeddings=True)


def find_near_duplicates(
    df: pd.DataFrame,
    threshold: float = C.NEAR_DUP_THRESHOLD,
    sample_limit: int = C.NEAR_DUP_SAMPLE_LIMIT,
) -> dict:
    """Return summary + a small sample of near-duplicate pairs.

    Subsamples to `sample_limit` rows for runtime. Cosine ≥ threshold counts as near-dup.
    Exact duplicates (same lowercased text) are also reported separately.
    """
    n_total = len(df)
    sample = D.evaluation_sample(df, sample_limit=sample_limit)

    # Exact duplicates on the *full* dataset (cheap)
    exact_dup_count = int(df[C.TEXT_COL].str.lower().duplicated().sum())
    exact_dup_rate = round(exact_dup_count / n_total, 4) if n_total else 0.0

    embs = _embed(sample[C.TEXT_COL].tolist())  # (N, D), unit-norm
    # Cosine sim = dot product. Compute upper-triangle in chunks to limit memory.
    n = embs.shape[0]
    pairs = []
    chunk = 512
    for i in range(0, n, chunk):
        block = embs[i:i + chunk] @ embs.T  # (chunk, N)
        for li, gi in enumerate(range(i, min(i + chunk, n))):
            block[li, :gi + 1] = -1.0  # mask self + lower triangle
        idx = np.argwhere(block >= threshold)
        for li, j in idx:
            pairs.append((i + li, int(j), float(block[li, j])))

    pairs.sort(key=lambda x: -x[2])
    sample_pairs = [
        {
            "sim": round(s, 4),
            "text_a": sample.iloc[a][C.TEXT_COL][:200],
            "text_b": sample.iloc[b][C.TEXT_COL][:200],
            "label_a": int(sample.iloc[a][C.LABEL_COL]),
            "label_b": int(sample.iloc[b][C.LABEL_COL]),
        }
        for a, b, s in pairs[:30]
    ]
    near_dup_pair_rate_sample = round(len(pairs) / max((n * (n - 1)) / 2, 1), 4)
    near_dup_rate_sample = round(len(pairs) / max(n, 1), 4)

    return {
        "n_total": n_total,
        "n_sampled": n,
        "exact_duplicate_count": exact_dup_count,
        "exact_duplicate_rate": exact_dup_rate,
        "near_duplicate_pair_count_sample": len(pairs),
        # Preferred metric: share of sampled pairs above threshold.
        "near_duplicate_pair_rate_sample": near_dup_pair_rate_sample,
        # Backward-compatible legacy metric retained for existing consumers.
        "near_duplicate_rate_sample": near_dup_rate_sample,
        "threshold": threshold,
        "sample_pairs": sample_pairs,
    }
