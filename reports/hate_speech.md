# Task: hate_speech

## Snapshot
- Total rows: **339,010**
- Mean sentence length: **50.44 words**
- 95th-percentile length: **159 words**
- Exact duplicate rate: **0.13%**
- Near-duplicate rate on the 5k sample: **0.00%**
- Largest cross-task overlap: **gender_bias (6,816 shared sentences)**
- Unique cross-task conflict rows: **15**
- Read: This is one of the two largest tasks in the benchmark.

## Label-Noise Audit
- MiniLM issue rate: **15.78%**
- BGE-small issue rate: **11.82%**
- E5-small issue rate: **13.02%**
- Rows flagged by at least one probe: **1,133 / 5,000 (22.66%)**
- Rows flagged by all three probes: **298 / 5,000 (5.96%)**
- Ambiguous flagged rows (1/3 or 2/3 votes): **835**
- Read: This is among the cleanest tasks in the current run.

## Baseline Transfer
- Accuracy: **0.5834**
- Macro-F1: **0.5049**
- Positive-class F1: **0.7020**
- Evaluation sample: **5,000 rows**
- Read: Macro-F1 rank: 6 of 8.

## LLM Judge Check
- Flagged rows reviewed: **100**
- Disagreement rate: **50.00%**
- Given positive rate: **49.00%**
- LLM positive rate: **13.00%**
- Positive-rate shift: **down by 36.00%**
- Positive-class F1 against the given labels: **0.194**
- Read: LLM disagreement rank: 5 of 8.

