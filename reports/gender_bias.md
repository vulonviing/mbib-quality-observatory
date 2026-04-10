# Task: gender_bias

## Snapshot
- Total rows: **17,939**
- Mean sentence length: **16.24 words**
- 95th-percentile length: **28 words**
- Exact duplicate rate: **0.24%**
- Near-duplicate rate on the 5k sample: **1.16%**
- Largest cross-task overlap: **linguistic_bias (8,574 shared sentences)**
- Unique cross-task conflict rows: **0**
- Read: Dataset size rank: 3 of 8.

## Label-Noise Audit
- MiniLM issue rate: **11.74%**
- BGE-small issue rate: **11.58%**
- E5-small issue rate: **12.30%**
- Rows flagged by at least one probe: **914 / 5,000 (18.28%)**
- Rows flagged by all three probes: **320 / 5,000 (6.40%)**
- Ambiguous flagged rows (1/3 or 2/3 votes): **594**
- Read: This is among the cleanest tasks in the current run.

## Baseline Transfer
- Accuracy: **0.5452**
- Macro-F1: **0.5064**
- Positive-class F1: **0.6448**
- Evaluation sample: **5,000 rows**
- Read: Macro-F1 rank: 5 of 8.

## LLM Judge Check
- Flagged rows reviewed: **100**
- Disagreement rate: **27.00%**
- Given positive rate: **26.00%**
- LLM positive rate: **33.00%**
- Positive-rate shift: **up by 7.00%**
- Positive-class F1 against the given labels: **0.542**
- Read: LLM disagreement is low relative to the rest of the benchmark.

