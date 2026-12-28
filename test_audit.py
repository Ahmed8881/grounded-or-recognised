import numpy as np
import pytest

from analyze import order_changes
from data import sample_sources, swap_sources
from metrics import bootstrap_rows, macro_auroc, pooled_auroc, same_cell_pair_share, within_auroc
from score import lcs_length, lookup_table, rouge_risk


def slow_within(y, s, cells):
    good = pairs = 0
    for i in range(len(y)):
        for j in range(len(y)):
            if y[i] == 1 and y[j] == 0 and cells[i] == cells[j]:
                pairs += 1
                good += 1 if s[i] > s[j] else 0.5 if s[i] == s[j] else 0
    return good / pairs


def test_auroc_matches_counting_every_pair():
    rng = np.random.default_rng(1)
    y, cells = rng.integers(2, size=120), rng.integers(5, size=120)
    s = rng.integers(8, size=120)  # few distinct values, so many ties
    assert within_auroc(y, s, cells) == pytest.approx(slow_within(y, s, cells))
    assert pooled_auroc(y, s) == pytest.approx(slow_within(y, s, np.zeros(120)))


def test_score_that_only_knows_the_cell_looks_good_pooled_and_is_chance_within():
    y = np.array([1] * 80 + [0] * 20 + [1] * 20 + [0] * 80)
    cells = np.array(["a"] * 100 + ["b"] * 100)
    s = np.where(cells == "a", 0.8, 0.2)
    assert pooled_auroc(y, s) == pytest.approx(0.8)
    assert within_auroc(y, s, cells) == 0.5
    assert same_cell_pair_share(y, cells) == pytest.approx(2 * 80 * 20 / 100**2)


def test_cells_without_both_labels_are_ignored():
    y, s = np.array([1, 0, 0, 0]), np.array([0.9, 0.1, 5, 5])
    assert within_auroc(y, s, np.array(["a", "a", "b", "b"])) == 1.0
    assert macro_auroc(y, s, np.array(["a", "a", "b", "b"]), min_each=1) == (1.0, 1)


def test_bootstrap_keeps_answers_to_one_source_together_and_task_sizes_fixed():
    sources = np.repeat(np.arange(20), 6)
    tasks = np.where(sources < 8, "QA", "Summary")
    rows = bootstrap_rows(sources, tasks, np.random.default_rng(0))
    assert (tasks[rows] == "QA").sum() == 8 * 6
    assert all(np.bincount(sources[rows]) % 6 == 0)


def test_swapped_evidence_is_never_the_original_and_stays_in_the_task():
    rows = [{"source_id": f"{t}{i}", "task": t, "source": f"{t}{i}", "prompt": f"p{t}{i}", "response": k}
            for t in "ab" for i in range(3) for k in range(2)]
    for before, after in zip(rows, swap_sources(rows)):
        assert after["source"] != before["source"]
        assert after["source"][0] == before["task"]
        assert after["prompt"] == "p" + after["source"] == "p" + after["donor_id"]
        assert after["response"] == before["response"]


def test_source_samples_are_nested_and_balanced():
    rows = [{"source_id": f"{t}{i}", "task": t} for t in "ab" for i in range(30)]
    small, large = sample_sources(rows, 5), sample_sources(rows, 12)
    assert small < large
    assert sum(s[0] == "a" for s in large) == sum(s[0] == "b" for s in large) == 12


def test_lookup_table_is_the_training_rate():
    train = [{"task": "QA", "generator": "g", "label": v} for v in (1, 0, 0, 0)]
    assert lookup_table(train) == {("QA", "g"): 0.25}


def test_rouge_risk():
    assert lcs_length("abcde", "xaxcxe") == 3
    assert rouge_risk("Paris hosted games", "Paris hosted summer games") == 0
    assert rouge_risk("Berlin hosted games", "Paris hosted games") == pytest.approx(1 / 3)


def test_order_changes_counts_pairs_that_swap_and_ignores_ties():
    pooled = {"lookup": 0.9, "a": 0.8, "b": 0.7}
    assert order_changes(pooled, {"lookup": 0.5, "a": 0.7, "b": 0.6}) == 2
    assert order_changes(pooled, {"lookup": 0.7, "a": 0.7, "b": 0.6}) == 0
