import pytest

from grammar_agent.stats import mean_ci, paired_diff_ci


def test_mean_ci_contains_the_mean_and_is_ordered():
    mean, lo, hi = mean_ci({f"q{i}": [float(i % 2)] for i in range(20)})
    assert mean == 0.5 and lo <= mean <= hi


def test_repeats_of_one_question_are_averaged_first():
    # q1 was run three times: it must count as ONE question, not three
    mean, _, _ = mean_ci({"q1": [1.0, 1.0, 1.0], "q2": [0.0]})
    assert mean == 0.5


def test_constant_scores_give_a_zero_width_interval():
    assert mean_ci({"a": [1.0], "b": [1.0]}) == (1.0, 1.0, 1.0)


def test_interval_is_reproducible():
    groups = {f"q{i}": [i / 10] for i in range(10)}
    assert mean_ci(groups) == mean_ci(groups)


def test_paired_difference_uses_shared_questions_only():
    a = {"q1": [1.0], "q2": [1.0], "only_a": [0.0]}
    b = {"q1": [0.0], "q2": [1.0], "only_b": [1.0]}
    diff, _, _ = paired_diff_ci(a, b)
    assert diff == 0.5


def test_no_scores_is_an_error_not_a_zero():
    with pytest.raises(ValueError):
        mean_ci({})
    with pytest.raises(ValueError):
        paired_diff_ci({"a": [1.0]}, {"b": [1.0]})
