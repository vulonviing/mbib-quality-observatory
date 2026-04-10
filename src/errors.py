"""Apply a BABE-fine-tuned RoBERTa to MBIB tasks and analyze errors.

Training code: https://github.com/vulonviing/babe-roberta-baseline
Model weights: https://huggingface.co/vulonviing/roberta-babe-baseline
The model is loaded from HuggingFace via `from_pretrained`, so no local
checkpoint is required — anyone can reproduce this notebook from scratch.

Only meaningful for binary bias-flavored tasks (linguistic-bias, cognitive-bias, etc.).
For multi-class or non-bias tasks (hate-speech, fake-news), the metrics are still
computed but should be read as 'how does a bias detector behave on this domain'.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import torch
import warnings
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from sklearn.metrics import f1_score, accuracy_score, classification_report

from . import config as C
from . import data as D


_MODEL = None
_TOK = None


def _load_baseline():
    global _MODEL, _TOK
    if _MODEL is not None:
        return _MODEL, _TOK
    src = C.BASELINE_MODEL
    try:
        _TOK = AutoTokenizer.from_pretrained(src)
        _MODEL = AutoModelForSequenceClassification.from_pretrained(src)
    except (OSError, ValueError) as e:
        if C.BASELINE_LOCAL_FALLBACK:
            warnings.warn(
                f"Could not load baseline model '{src}' ({e}). "
                f"Falling back to local path '{C.BASELINE_LOCAL_FALLBACK}'."
            )
            _TOK = AutoTokenizer.from_pretrained(C.BASELINE_LOCAL_FALLBACK)
            _MODEL = AutoModelForSequenceClassification.from_pretrained(C.BASELINE_LOCAL_FALLBACK)
        else:
            raise
    _MODEL.eval()
    if torch.backends.mps.is_available():
        _MODEL.to("mps")
    elif torch.cuda.is_available():
        _MODEL.to("cuda")
    return _MODEL, _TOK


@torch.no_grad()
def predict_texts(texts: list[str], batch_size: int = 32) -> np.ndarray:
    model, tok = _load_baseline()
    device = next(model.parameters()).device
    out = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        enc = tok(batch, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
        logits = model(**enc).logits.cpu().numpy()
        out.append(logits)
    return np.vstack(out)


def evaluate_on_task(df: pd.DataFrame) -> dict:
    sub = D.evaluation_sample(df)
    logits = predict_texts(sub[C.TEXT_COL].tolist())
    preds = logits.argmax(axis=1)
    y = sub[C.LABEL_COL].astype(int).values

    # Only compute "real" metrics if labels look binary 0/1
    is_binary = set(np.unique(y)).issubset({0, 1})
    metrics = {
        "n_evaluated": len(sub),
        "is_binary_compatible": bool(is_binary),
    }
    if is_binary:
        metrics["accuracy"] = round(float(accuracy_score(y, preds)), 4)
        metrics["f1_macro"] = round(float(f1_score(y, preds, average="macro")), 4)
        metrics["f1_biased"] = round(float(f1_score(y, preds, pos_label=1, average="binary")), 4)
        report = classification_report(y, preds, output_dict=True, zero_division=0)
        metrics["report"] = report

    sub["pred"] = preds
    errors = sub[sub["pred"] != sub[C.LABEL_COL]].head(30)
    metrics["sample_errors"] = errors[[C.TEXT_COL, C.LABEL_COL, "pred"]].to_dict(orient="records")
    return metrics
