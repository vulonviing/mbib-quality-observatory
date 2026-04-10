# Task: fake_news

## Snapshot
- Total rows: **8,542**
- Mean sentence length: **17.41 words**
- 95th-percentile length: **31 words**
- Exact duplicate rate: **0.06%**
- Near-duplicate rate on the 5k sample: **0.66%**
- Largest cross-task overlap: **cognitive_bias (5,230 shared sentences)**
- Unique cross-task conflict rows: **2**
- Read: This is one of the two smallest tasks in the benchmark.

## Label-Noise Audit
- MiniLM issue rate: **37.56%**
- BGE-small issue rate: **35.80%**
- E5-small issue rate: **36.20%**
- Rows flagged by at least one probe: **2,657 / 5,000 (53.14%)**
- Rows flagged by all three probes: **1,028 / 5,000 (20.56%)**
- Ambiguous flagged rows (1/3 or 2/3 votes): **1,629**
- Read: Mean noise rank: 3 of 8.

## Baseline Transfer
- Accuracy: **0.5242**
- Macro-F1: **0.5043**
- Positive-class F1: **0.4048**
- Evaluation sample: **5,000 rows**
- Read: This is among the weakest zero-shot transfer results in the benchmark.

## LLM Judge Check
- Flagged rows reviewed: **100**
- Disagreement rate: **45.00%**
- Given positive rate: **36.00%**
- LLM positive rate: **23.00%**
- Positive-rate shift: **down by 13.00%**
- Positive-class F1 against the given labels: **0.237**
- Read: LLM disagreement rank: 6 of 8.

