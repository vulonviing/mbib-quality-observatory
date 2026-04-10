import pandas as pd

from src import data as D


def test_evaluation_sample_is_deterministic():
    df = pd.DataFrame(
        {
            "text": [f"row-{i}" for i in range(100)],
            "label": [i % 2 for i in range(100)],
        }
    )

    a = D.evaluation_sample(df, sample_limit=20)
    b = D.evaluation_sample(df, sample_limit=20)

    assert len(a) == 20
    assert a.equals(b)


def test_evaluation_sample_respects_small_dataset():
    df = pd.DataFrame({"text": ["a", "b", "c"], "label": [0, 1, 0]})
    sampled = D.evaluation_sample(df, sample_limit=50)
    assert len(sampled) == 3
