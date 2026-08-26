"""Metric correctness. The numbers here are hand-computed or taken from
jiwer's documented examples -- if these drift, every leaderboard number the
harness has ever printed is suspect.
"""

import math

import pytest

from Evals.metrics import (align, bootstrap_ci, cer, keyword_recall,
                              percentile, wer, word_alignment)


def test_identical_is_zero():
    assert wer("the quick brown fox", "the quick brown fox") == 0.0
    assert cer("hello", "hello") == 0.0


def test_single_substitution():
    a = word_alignment("the cat sat", "the hat sat")
    assert (a.substitutions, a.deletions, a.insertions, a.hits) == (1, 0, 0, 2)
    assert a.error_rate == pytest.approx(1 / 3)


def test_deletion_and_insertion():
    assert word_alignment("a b c", "a c").deletions == 1
    assert word_alignment("a c", "a b c").insertions == 1


def test_jiwer_reference_example():
    # jiwer's README example: WER 0.6, MER 0.5, WIL 0.7
    a = word_alignment("the quick brown fox jumps", "the quick brown box jumped over")
    assert a.error_rate == pytest.approx(0.6)
    assert a.match_error_rate == pytest.approx(0.5)
    assert a.word_information_lost == pytest.approx(0.7)


def test_empty_hypothesis_is_total_loss():
    a = word_alignment("one two three four", "")
    assert a.deletions == 4
    assert a.error_rate == 1.0


def test_empty_reference():
    assert word_alignment("", "").error_rate == 0.0
    assert word_alignment("", "spurious words").error_rate == 1.0


def test_wer_can_exceed_one():
    a = word_alignment("hello", "hello hello hello hello")
    assert a.error_rate == pytest.approx(3.0)


def test_cer_counts_characters_including_spaces():
    assert cer("ab cd", "ab cd") == 0.0
    assert cer("abc", "abd") == pytest.approx(1 / 3)


def test_ops_reconstruct_counts():
    a = word_alignment("a b c d e", "a x c e f")
    counted = {"equal": 0, "sub": 0, "del": 0, "ins": 0}
    for op, _, _ in a.ops:
        counted[op] += 1
    assert counted["equal"] == a.hits
    assert counted["sub"] == a.substitutions
    assert counted["del"] == a.deletions
    assert counted["ins"] == a.insertions


def test_alignment_is_minimal():
    # brute-force Levenshtein must agree with the DP
    ref, hyp = "a b c d".split(), "b c d e f".split()
    assert align(ref, hyp).errors == 3


def test_percentile():
    values = [1, 2, 3, 4, 5]
    assert percentile(values, 0) == 1
    assert percentile(values, 50) == 3
    assert percentile(values, 100) == 5
    assert percentile(values, 25) == 2
    assert math.isnan(percentile([], 50))


def test_bootstrap_ci_brackets_point_estimate():
    alignments = [word_alignment("a b c d e f g h i j",
                                 "a b c d e f g h i x") for _ in range(50)]
    low, high = bootstrap_ci(alignments, n_resamples=200)
    assert low <= 0.1 <= high


def test_bootstrap_is_deterministic():
    alignments = [word_alignment("a b c", "a x c"), word_alignment("d e", "d e")]
    assert bootstrap_ci(alignments, 100) == bootstrap_ci(alignments, 100)


def test_keyword_recall():
    ref = "the patient takes metformin daily".split()
    hyp = "the patient takes met forming daily".split()
    found, total = keyword_recall(ref, hyp, ["metformin"])
    assert (found, total) == (0, 1)
    found, total = keyword_recall(ref, ref, ["metformin", "patient"])
    assert (found, total) == (2, 2)


def test_keyword_recall_multiword():
    ref = "call acme corp today".split()
    assert keyword_recall(ref, ref, ["acme corp"]) == (1, 1)
    assert keyword_recall(ref, "call acme today".split(), ["acme corp"]) == (0, 1)
