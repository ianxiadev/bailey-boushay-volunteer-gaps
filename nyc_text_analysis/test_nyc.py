"""
Ian Xia
CSE163 AF

Tests the functions in nyc_data.py and nyc_models.py (and
cluster_name from nyc_analysis.py) on tiny inputs
whose correct answers were worked out by hand, including
test_data/small_nyc.csv (6 rows: one missing category_desc, one
repeat of another row's title and summary). The sentence-transformer
model is never loaded here.
"""

import numpy as np
import pandas as pd
from scipy.stats import chi2

from nyc_data import load_data, count_missing_data, clean_data
from nyc_models import (keyword_predict, category_labels,
                        transformer_predict, find_unmapped, evaluate,
                        balanced_accuracy,
                        mcnemar_test, threshold_sweep, cluster_embeddings,
                        summarize_clusters)
from nyc_analysis import cluster_name

SMALL_PATH = "test_data/small_nyc.csv"


def toy_similarity() -> pd.DataFrame:
    """
    Returns a hand-made 4 description by 2 category similarity
    DataFrame used by several tests. Row bests: 0.6 (B), 0.4 (A),
    0.35 (B), 0.15 (A).
    """
    return pd.DataFrame([[0.1, 0.6],
                         [0.4, 0.2],
                         [0.3, 0.35],
                         [0.15, 0.1]], columns=["A", "B"])


def close(a: float, b: float) -> bool:
    """
    Returns True if the two numbers are equal up to rounding error.
    """
    return abs(a - b) < 1e-9


def test_count_missing_data() -> None:
    """
    Tests the function count_missing_data.
    """
    df = load_data(SMALL_PATH)
    # Only row 5 (Block Party) is missing a relevant value; row 2 is
    # missing Borough, which is not counted
    assert count_missing_data(df) == 1


def test_clean_data() -> None:
    """
    Tests the function clean_data.
    """
    df = load_data(SMALL_PATH)
    cleaned = clean_data(df)
    # Block Party (missing category) and the repeated Tutor Kids row
    # are removed, leaving 4 rows
    assert cleaned.shape == (4, 5)
    assert list(cleaned.columns) == ["title", "summary", "category_desc",
                                     "summary_words", "text"]
    assert list(cleaned["title"]) == ["Tutor Kids", "Park Cleanup",
                                      "Food Pantry", "Math Help"]
    assert list(cleaned["summary_words"]) == [5, 6, 5, 2]
    assert cleaned.loc[0, "text"] == "Tutor Kids. Help kids read after school"
    # The input DataFrame is not modified
    assert df.shape == (6, 5)


def test_keyword_predict() -> None:
    """
    Tests the function keyword_predict.
    """
    # Match: tutor, read, and school are all Education keywords
    assert keyword_predict("Tutor Kids. Help kids read after school") \
        == "Education"
    # Case does not matter
    assert keyword_predict("FOOD drive") == "Helping Neighbors in Need"
    # Tie: hospital (Health) and garden (Environment) match once each,
    # and Health comes first in KEYWORDS
    assert keyword_predict("Garden at the hospital") == "Health"
    # No match
    assert keyword_predict("Answer phones") is None


def test_category_labels() -> None:
    """
    Tests the function category_labels.
    """
    assert category_labels(["Health", "Education"], False) == \
        ["Health", "Education"]
    assert category_labels(["Health", "Education"], True) == \
        ["Volunteer work in Health", "Volunteer work in Education"]


def test_transformer_predict() -> None:
    """
    Tests the function transformer_predict.
    """
    pred = transformer_predict(toy_similarity())
    assert list(pred) == ["B", "A", "B", "A"]


def test_find_unmapped() -> None:
    """
    Tests the function find_unmapped.
    """
    unmapped = find_unmapped(toy_similarity(), 0.38)
    assert list(unmapped) == [False, False, True, True]


def test_evaluate() -> None:
    """
    Tests the function evaluate.
    """
    true = pd.Series(["A", "A", "B", "B"])
    pred = pd.Series(["A", "B", "B", None])
    accuracy, scores = evaluate(true, pred)
    # Rows 0 and 2 are right; None counts as wrong
    assert close(accuracy, 0.5)
    assert list(scores.index) == ["A", "B"]
    # A: predicted once, right once; 2 true A, 1 found
    assert close(scores.loc["A", "precision"], 1.0)
    assert close(scores.loc["A", "recall"], 0.5)
    # B: predicted twice, right once; 2 true B, 1 found
    assert close(scores.loc["B", "precision"], 0.5)
    assert close(scores.loc["B", "recall"], 0.5)

    # B is never predicted, so its precision is 0 instead of an error
    _, scores = evaluate(pd.Series(["A", "B"]), pd.Series(["A", "A"]))
    assert close(scores.loc["B", "precision"], 0.0)
    assert close(scores.loc["B", "recall"], 0.0)


def test_balanced_accuracy() -> None:
    """
    Tests the function balanced_accuracy.
    """
    true = pd.Series(["A", "A", "A", "B"])
    # Always predicting the majority class A: recall A = 1, recall B = 0,
    # so balanced accuracy is 0.5 even though plain accuracy is 0.75
    majority = pd.Series(["A", "A", "A", "A"])
    assert close(balanced_accuracy(true, majority), 0.5)
    # None counts as wrong: recall A = 2/3, recall B = 1
    pred = pd.Series(["A", None, "A", "B"])
    assert close(balanced_accuracy(true, pred), (2 / 3 + 1) / 2)
    # All correct
    assert close(balanced_accuracy(true, true), 1.0)


def test_mcnemar_test() -> None:
    """
    Tests the function mcnemar_test.
    """
    # A is right on rows 0, 2, 4; B is right on rows 1, 2, 3, 4
    true = pd.Series(["A", "A", "B", "B", "A"])
    pred_a = pd.Series(["A", "B", "B", "A", "A"])
    pred_b = pd.Series(["B", "A", "B", "B", "A"])
    only_a, only_b, p_value = mcnemar_test(true, pred_a, pred_b)
    assert only_a == 1
    assert only_b == 2
    # Exact version: 1 of 3 under Binomial(3, 0.5); every outcome is as
    # or less likely, so the two-sided p-value is 1
    assert close(p_value, 1.0)

    # 20 rows only A gets right and 10 only B gets right, so the
    # chi-square version is used: (|20 - 10| - 1)^2 / 30 = 2.7
    true = pd.Series(["A"] * 30)
    pred_a = pd.Series(["A"] * 20 + ["B"] * 10)
    pred_b = pd.Series(["B"] * 20 + ["A"] * 10)
    only_a, only_b, p_value = mcnemar_test(true, pred_a, pred_b)
    assert only_a == 20
    assert only_b == 10
    assert close(p_value, chi2.sf(2.7, 1))

    # Methods that always agree give no evidence of a difference
    _, _, p_value = mcnemar_test(true, pred_a, pred_a)
    assert close(p_value, 1.0)


def test_threshold_sweep() -> None:
    """
    Tests the function threshold_sweep.
    """
    true = pd.Series(["B", "B", "B", "A"])
    sweep = threshold_sweep(toy_similarity(), true, [0.2, 0.5])
    assert list(sweep.columns) == ["threshold", "unmapped_share",
                                   "mapped_accuracy"]
    # 0.2: only row 3 is unmapped; rows 0 and 2 of rows 0-2 are right
    assert close(sweep.loc[0, "unmapped_share"], 0.25)
    assert close(sweep.loc[0, "mapped_accuracy"], 2 / 3)
    # 0.5: rows 1-3 are unmapped; row 0 is right
    assert close(sweep.loc[1, "unmapped_share"], 0.75)
    assert close(sweep.loc[1, "mapped_accuracy"], 1.0)


def test_cluster_embeddings() -> None:
    """
    Tests the function cluster_embeddings.
    """
    # Two tight, far-apart groups of 5 points each
    embeddings = np.array([[0.0, 0.0], [0.1, 0.0], [0.0, 0.1],
                           [0.1, 0.1], [0.05, 0.05],
                           [10.0, 10.0], [10.1, 10.0], [10.0, 10.1],
                           [10.1, 10.1], [10.05, 10.05]])
    labels, size, score = cluster_embeddings(embeddings, [3, 20])
    # 20 is more than the 10 points, so only 3 is tried
    assert size == 3
    assert len(set(labels[:5])) == 1
    assert len(set(labels[5:])) == 1
    assert labels[0] != labels[5]
    assert score > 0.9

    # No candidate finds 2 clusters: 6 is bigger than either group
    labels, size, _ = cluster_embeddings(embeddings, [6, 20])
    assert size == 0
    assert list(labels) == [-1] * 10


def test_summarize_clusters() -> None:
    """
    Tests the function summarize_clusters.
    """
    titles = pd.Series(["a", "b", "a", "c", "d", "e"])
    labels = np.array([0, 0, 0, 1, -1, 1])
    summary = summarize_clusters(titles, labels, 2)
    # Cluster 0 has 3 members (largest first); its repeated title "a"
    # appears once among the samples; the noise point d is left out
    assert list(summary["cluster"]) == [0, 1]
    assert list(summary["size"]) == [3, 2]
    assert list(summary["sample_titles"]) == [["a", "b"], ["c", "e"]]


def test_cluster_name() -> None:
    """
    Tests the function cluster_name.
    """
    names = {0: "Professional skills", 2: "Youth programs"}
    assert cluster_name(0, names) == "Professional skills"
    assert cluster_name(2, names) == "Youth programs"
    # An id with no name falls back to its number
    assert cluster_name(1, names) == "Cluster 1"


def main():
    test_count_missing_data()
    test_clean_data()
    test_keyword_predict()
    test_category_labels()
    test_transformer_predict()
    test_find_unmapped()
    test_evaluate()
    test_balanced_accuracy()
    test_mcnemar_test()
    test_threshold_sweep()
    test_cluster_embeddings()
    test_summarize_clusters()
    test_cluster_name()
    print("All tests passed!")


if __name__ == "__main__":
    main()
