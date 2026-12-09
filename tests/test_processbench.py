"""The ProcessBench converter: deterministic, problem-disjoint splits (no download needed)."""

from experiments.external.eval_processbench import _locate, predicted_first_error
from experiments.external.processbench import DEV_SHARE, problem_id, split_of


def test_split_is_by_problem_and_whitespace_insensitive():
    a = problem_id("Solve  for x:\n2x + 3 = 11")
    assert a == problem_id("Solve for x: 2x + 3 = 11")
    assert split_of(a) == split_of(problem_id("Solve for x: 2x + 3 = 11"))


def test_split_share_is_roughly_dev_share():
    ids = [problem_id(f"problem {i}") for i in range(4000)]
    share = sum(split_of(p) == "pb_dev" for p in ids) / len(ids)
    assert abs(share - DEV_SHARE) < 0.03


def test_step_mapping():
    steps = ["We have 2x + 3 = 11.", "So 2x = 8, and therefore x = 5.", "The answer is 5."]
    assert _locate("So 2x = 8, and therefore x = 5.", steps) == 1
    rec = {"verdict": "incorrect", "fail_steps": ["So 2x = 8, and therefore x = 5."]}
    assert predicted_first_error(rec, {"steps": steps}) == 1
    assert predicted_first_error({"verdict": "incorrect", "fail_steps": []}, {"steps": steps}) == 2
    assert predicted_first_error({"verdict": "unverified"}, {"steps": steps}) == -1
