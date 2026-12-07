"""LiveCodeBench's official time rule (SandboxConfig.time_limit = "lcb", 2026-12-06).

Copied from lcb_runner (testing_util.py / compute_code_generation_metrics.py):
timeout_s of clock time PER TEST CASE (6 s there), stop at the first failure, and
an overall limit (timeout_s + 1) x tests + 5 s per answer. Function suites: the
same limit to define the solution, then per call. Real bwrap sandbox, 1 s limits.
"""

import pytest

from rlforge.sandbox import make_sandbox
from rlforge.sandbox.base import SandboxConfig, standard_grading_config
from rlforge.sandbox.bwrap_sandbox import bwrap_usable
from rlforge.schema.testsuite import TestSuite
from rlforge.verify.runner import lcb_overall_limit, run_suite

pytestmark = pytest.mark.skipif(not bwrap_usable(), reason="bwrap not usable here")


def burn(seconds: float) -> str:
    """Busy for `seconds` of computing time, then echo the input."""
    return ("import sys, time\n"
            f"t = time.process_time()\nwhile time.process_time() - t < {seconds}:\n    pass\n"
            "print(sys.stdin.read().strip())\n")


def stdio(n: int) -> TestSuite:
    return TestSuite.model_validate({"kind": "stdin_stdout", "io_pairs": [
        {"stdin": f"{i}\n", "stdout": f"{i}\n"} for i in range(n)]})


def sandbox(per_test: float = 1.0):
    return make_sandbox(SandboxConfig(backend="bwrap", time_limit="lcb", timeout_s=per_test,
                                      cpu_s=3600, mem_mb=1024, fast_cores_only=True))


def test_overall_limit_formula():
    assert lcb_overall_limit(6.0, 10) == 75.0  # (6 + 1) x 10 + 5, as lcb_runner


def test_limit_is_per_test_not_per_suite():
    # 5 tests x 0.5 s: each under the 1 s per-test limit -> pass (2.5 s in total).
    assert run_suite(sandbox(), burn(0.5), stdio(5)).failure_type.value == "pass"
    # One test needing 1.5 s: over the per-test limit -> timeout on the clock.
    r = run_suite(sandbox(), burn(1.5), stdio(1))
    assert r.failure_type.value == "timeout" and r.timeout_kind == "wall"


def test_stops_at_the_first_timeout():
    r = run_suite(sandbox(), burn(1.5), stdio(20))
    assert r.failure_type.value == "timeout"
    assert r.execution_time_s < 8  # did not run the other 19 tests


def fn_suite(n: int) -> TestSuite:
    return TestSuite.model_validate({"kind": "assert", "asserts": [
        f"assert f({i}) == {i}" for i in range(n)]})


def fn_burn(seconds: float, top_level: float = 0.0) -> str:
    return ("import time\n"
            f"t = time.process_time()\nwhile time.process_time() - t < {top_level}:\n    pass\n"
            "def f(x):\n"
            f"    t = time.process_time()\n    while time.process_time() - t < {seconds}:\n        pass\n"
            "    return x\n")


def test_function_calls_have_the_per_test_limit():
    assert run_suite(sandbox(), fn_burn(0.5), fn_suite(4)).failure_type.value == "pass"
    r = run_suite(sandbox(), fn_burn(1.5), fn_suite(4))
    assert r.failure_type.value == "timeout" and r.timeout_kind == "wall"


def test_defining_the_solution_has_the_per_test_limit():
    # Module-level code taking 1.5 s (LiveCodeBench times compile_code too).
    r = run_suite(sandbox(), fn_burn(0.0, top_level=1.5), fn_suite(2))
    assert r.failure_type.value == "timeout" and r.timeout_kind == "wall"


def test_wrong_and_correct_answers_unaffected():
    assert run_suite(sandbox(), "print(int(input()))\n", stdio(3)).failure_type.value == "pass"
    assert run_suite(sandbox(), "print(-1)\n", stdio(3)).failure_type.value == "assertion"
    assert run_suite(sandbox(), "def f(x):\n    return x\n", fn_suite(3)).failure_type.value == "pass"
    assert run_suite(sandbox(), "def f(x):\n    return -1\n", fn_suite(3)).failure_type.value == "assertion"


def test_standard_grader_is_the_lcb_rule():
    cfg = standard_grading_config()
    assert cfg.time_limit == "lcb" and cfg.timeout_s == 6.0
    assert cfg.sandbox_config_id != SandboxConfig(**{**cfg.model_dump(), "time_limit": "wall"}).sandbox_config_id


def test_gemma_training_config_uses_the_standard_grader():
    """Training rewards and the test eval must grade with identical settings."""
    from pathlib import Path

    from rlforge.train.grpo_config import load_grpo_config

    cfg = load_grpo_config(Path(__file__).resolve().parents[1] / "configs/grpo-vanilla-gemma4-e2b.yaml")
    assert cfg.sandbox_config == standard_grading_config()
