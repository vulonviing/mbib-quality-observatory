# Task: political_bias

## Snapshot
- Total rows: **17,702**
- Mean sentence length: **39.19 words**
- 95th-percentile length: **101 words**
- Exact duplicate rate: **0.14%**
- Near-duplicate rate on the 5k sample: **0.36%**
- Largest cross-task overlap: **hate_speech (14 shared sentences)**
- Unique cross-task conflict rows: **11**
- Read: Dataset size rank: 4 of 8.

## Label-Noise Audit
- MiniLM issue rate: **26.18%**
- BGE-small issue rate: **24.50%**
- E5-small issue rate: **22.68%**
- Rows flagged by at least one probe: **1,878 / 5,000 (37.56%)**
- Rows flagged by all three probes: **641 / 5,000 (12.82%)**
- Ambiguous flagged rows (1/3 or 2/3 votes): **1,237**
- Read: Mean noise rank: 4 of 8.

## Baseline Transfer
- Accuracy: **0.6856**
- Macro-F1: **0.6856**
- Positive-class F1: **0.6895**
- Evaluation sample: **5,000 rows**
- Read: This is the strongest zero-shot transfer result in the benchmark.

## LLM Judge Check
- Flagged rows reviewed: **100**
- Disagreement rate: **71.00%**
- Given positive rate: **49.00%**
- LLM positive rate: **24.00%**
- Positive-rate shift: **down by 25.00%**
- Positive-class F1 against the given labels: **0.027**
- Read: LLM disagreement is highest here, so the flagged pool looks especially unstable.

