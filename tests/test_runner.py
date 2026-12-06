"""The process runner must survive requests that exceed the deadline."""

from __future__ import annotations

import pytest

from backend.app.core.runner import AnalysisRunner


@pytest.mark.slow
def test_timeout_degrades_to_unverified_and_recovers():
    runner = AnalysisRunner("process", workers=1, timeout_s=0.001)
    runner.start()
    try:
        timed_out = runner.run("Solve 2x + 3 = 7", "x = 2")
        assert timed_out.verdict == "unverified"
        assert "timed out" in timed_out.checks[0].message
        assert runner.restarts >= 1
        runner.timeout_s = 30.0
        assert runner.run("Solve 2x + 3 = 7", "x = 2").verdict == "correct"
        assert [a.verdict for a in runner.run_many([("Solve 2x = 4", "x = 2"), ("Solve 2x = 4", "x = 3")])] == ["correct", "incorrect"]
    finally:
        runner.shutdown()


def test_inline_mode():
    runner = AnalysisRunner("inline")
    runner.start()
    assert runner.run("Solve 2x = 4", "x = 2").verdict == "correct"
    runner.shutdown()
