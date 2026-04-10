# Task: linguistic_bias

## Snapshot
- Total rows: **401,862**
- Mean sentence length: **47.98 words**
- 95th-percentile length: **255 words**
- Exact duplicate rate: **0.20%**
- Near-duplicate rate on the 5k sample: **0.40%**
- Largest cross-task overlap: **racial_bias (8,940 shared sentences)**
- Unique cross-task conflict rows: **1**
- Read: This is the largest task in the benchmark.

## Label-Noise Audit
- MiniLM issue rate: **39.52%**
- BGE-small issue rate: **40.28%**
- E5-small issue rate: **38.72%**
- Rows flagged by at least one probe: **3,032 / 5,000 (60.64%)**
- Rows flagged by all three probes: **970 / 5,000 (19.40%)**
- Ambiguous flagged rows (1/3 or 2/3 votes): **2,062**
- Read: This is the noisiest task in the current run.

## Baseline Transfer
- Accuracy: **0.5726**
- Macro-F1: **0.5524**
- Positive-class F1: **0.4575**
- Evaluation sample: **5,000 rows**
- Read: Macro-F1 rank: 3 of 8.

## LLM Judge Check
- Flagged rows reviewed: **100**
- Disagreement rate: **69.00%**
- Given positive rate: **51.00%**
- LLM positive rate: **30.00%**
- Positive-rate shift: **down by 21.00%**
- Positive-class F1 against the given labels: **0.148**
- Read: LLM disagreement is high relative to the rest of the benchmark.

