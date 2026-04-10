"""Central config: paths, task list, thresholds, and model IDs."""
from pathlib import Path

# --- Paths ---
ROOT = Path(__file__).resolve().parents[1]
DATA_PROCESSED = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
REPORTS_DIR = ROOT / "reports"

for p in (DATA_PROCESSED, RESULTS_DIR, REPORTS_DIR):
    p.mkdir(parents=True, exist_ok=True)

# --- Dataset ---
HF_DATASET = "mediabiasgroup/mbib-base"

# MBIB-base 8 task names. The HF dataset uses these as configs/splits.
# If a name doesn't exist on the hub, src/data.py will try fallbacks.
MBIB_TASKS = [
    "linguistic_bias",
    "cognitive_bias",
    "text_level_bias",
    "hate_speech",
    "gender_bias",
    "racial_bias",
    "fake_news",
    "political_bias",
]

TEXT_COL = "text"
LABEL_COL = "label"

# --- Quality thresholds ---
SEED = 42
# Single canonical sample size used by every per-task probe that subsamples
# (vocab, near-duplicates, cleanlab probes, GABRIEL LLM validation). All of
# these draw the *same rows* via `data.evaluation_sample(df)` so their results
# are directly comparable row-by-row.
EVAL_SAMPLE_LIMIT = 5000
NEAR_DUP_THRESHOLD = 0.92
NEAR_DUP_SAMPLE_LIMIT = EVAL_SAMPLE_LIMIT
NEAR_DUP_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

LABEL_NOISE_SAMPLE_LIMIT = EVAL_SAMPLE_LIMIT
LABEL_NOISE_CV = 3
LABEL_NOISE_TOP_K = 30
LABEL_NOISE_MODEL_IDS = {
    "minilm": "sentence-transformers/all-MiniLM-L6-v2",
    "bge_small": "BAAI/bge-small-en-v1.5",
    "e5_small": "intfloat/e5-small-v2",
}
LABEL_NOISE_PROBES = tuple(LABEL_NOISE_MODEL_IDS)
LABEL_NOISE_PRIMARY_PROBE = "minilm"

# --- Baseline classifier ---
# A RoBERTa-base fine-tuned on BABE, pulled directly from HuggingFace.
#   Training code: https://github.com/vulonviing/babe-roberta-baseline
#   Model weights: https://huggingface.co/vulonviing/roberta-babe-baseline
# Used in notebook 04 as a domain probe across MBIB tasks (zero-shot transfer).
BASELINE_MODEL = "vulonviing/roberta-babe-baseline"
BASELINE_LOCAL_FALLBACK = None  # optional local checkpoint path
