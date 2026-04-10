# Task: cognitive_bias

## Snapshot
- Total rows: **7,092**
- Mean sentence length: **18.05 words**
- 95th-percentile length: **33 words**
- Exact duplicate rate: **0.06%**
- Near-duplicate rate on the 5k sample: **0.36%**
- Largest cross-task overlap: **fake_news (5,230 shared sentences)**
- Unique cross-task conflict rows: **2**
- Read: This is the smallest task in the benchmark.

## Label-Noise Audit
- MiniLM issue rate: **40.00%**
- BGE-small issue rate: **38.50%**
- E5-small issue rate: **38.10%**
- Rows flagged by at least one probe: **2,716 / 5,000 (54.32%)**
- Rows flagged by all three probes: **1,208 / 5,000 (24.16%)**
- Ambiguous flagged rows (1/3 or 2/3 votes): **1,508**
- Read: This is one of the two noisiest tasks in the current run.

## Baseline Transfer
- Accuracy: **0.5456**
- Macro-F1: **0.5284**
- Positive-class F1: **0.4382**
- Evaluation sample: **5,000 rows**
- Read: Macro-F1 rank: 4 of 8.

## LLM Judge Check
- Flagged rows reviewed: **100**
- Disagreement rate: **60.00%**
- Given positive rate: **49.00%**
- LLM positive rate: **45.00%**
- Positive-rate shift: **down by 4.00%**
- Positive-class F1 against the given labels: **0.362**
- Read: LLM disagreement rank: 4 of 8.

