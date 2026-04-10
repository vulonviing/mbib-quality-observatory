# Task: racial_bias

## Snapshot
- Total rows: **9,788**
- Mean sentence length: **17.92 words**
- 95th-percentile length: **29 words**
- Exact duplicate rate: **0.04%**
- Near-duplicate rate on the 5k sample: **0.64%**
- Largest cross-task overlap: **linguistic_bias (8,940 shared sentences)**
- Unique cross-task conflict rows: **0**
- Dataset size rank: **5 of 8**

## Label-Noise Audit
- MiniLM issue rate: **23.18%**
- BGE-small issue rate: **21.48%**
- E5-small issue rate: **22.96%**
- Rows flagged by at least one probe: **1,730 / 5,000 (34.60%)**
- Rows flagged by all three probes: **589 / 5,000 (11.78%)**
- Ambiguous flagged rows (1/3 or 2/3 votes): **1,141**
- Mean noise rank: **5 of 8**

## Baseline Transfer
- Accuracy: **0.4408**
- Macro-F1: **0.3492**
- Positive-class F1: **0.5934**
- Evaluation sample: **5,000 rows**
- Macro-F1 rank: **8 of 8**

## LLM Judge Check
- Flagged rows reviewed: **100**
- Disagreement rate: **23.00%**
- Given positive rate: **58.00%**
- LLM positive rate: **51.00%**
- Positive-rate shift: **down by 7.00%**
- Positive-class F1 against the given labels: **0.789**
- LLM disagreement rank: **8 of 8**

