import pandas as pd

from src import quality as Q


def test_label_balance_returns_expected_counts_and_percentages():
    df = pd.DataFrame(
        {
            "text": ["a", "b", "c", "d"],
            "label": [0, 1, 1, 1],
        }
    )

    out = Q.label_balance(df)
    assert out["n_total"] == 4
    assert out["n_classes"] == 2
    assert out["counts"] == {"0": 1, "1": 3}
    assert abs(sum(out["percentages"].values()) - 1.0) < 1e-9


def test_cross_task_text_overlap_counts_shared_lowercased_text():
    task_to_df = {
        "task_a": pd.DataFrame({"text": ["Hello", "World"], "label": [0, 1]}),
        "task_b": pd.DataFrame({"text": ["hello", "Else"], "label": [1, 0]}),
    }

    out = Q.cross_task_text_overlap(task_to_df)
    assert len(out) == 1
    assert out.iloc[0]["shared_sentences"] == 1
