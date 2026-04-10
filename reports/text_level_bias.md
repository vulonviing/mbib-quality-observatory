# Task: text_level_bias

## Snapshot
- Total rows: **9,018**
- Mean sentence length: **34.49 words**
- 95th-percentile length: **117 words**
- Exact duplicate rate: **0.16%**
- Near-duplicate rate on the 5k sample: **0.64%**
- Largest cross-task overlap: **hate_speech (51 shared sentences)**
- Unique cross-task conflict rows: **12**
- Read: Dataset size rank: 6 of 8.

## Label-Noise Audit
- MiniLM issue rate: **20.26%**
- BGE-small issue rate: **19.46%**
- E5-small issue rate: **19.26%**
- Rows flagged by at least one probe: **1,475 / 5,000 (29.50%)**
- Rows flagged by all three probes: **552 / 5,000 (11.04%)**
- Ambiguous flagged rows (1/3 or 2/3 votes): **923**
- Read: Mean noise rank: 6 of 8.

## Baseline Transfer
- Accuracy: **0.6220**
- Macro-F1: **0.5935**
- Positive-class F1: **0.7011**
- Evaluation sample: **5,000 rows**
- Read: This is one of the stronger zero-shot transfer results in the benchmark.

## LLM Judge Check
- Flagged rows reviewed: **100**
- Disagreement rate: **61.00%**
- Given positive rate: **50.00%**
- LLM positive rate: **41.00%**
- Positive-rate shift: **down by 9.00%**
- Positive-class F1 against the given labels: **0.330**
- Read: LLM disagreement rank: 3 of 8.

