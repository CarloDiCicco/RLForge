"""The CPU time rule (SandboxConfig.time_limit = "cpu", 2026-12-06).

Rule: a stdin/stdout suite may use cpu_s seconds of COMPUTING time summed over its
tests; timeout_s is only a safety-net clock for programs that sleep or hang.
Why: clock time grows when other processes share the cores (Gemma sweep: code
that runs in 37 s alone passed 60 s on the clock under load), computing time does
not. These tests pin the rule with the real bwrap sandbox and tiny limits, and
check the property it exists for: the same code gets the same verdict on a busy
machine.
"""

import os
import subprocess
import sys

import pytest

from rlforge.sandbox import make_sandbox
from rlforge.sandbox.base import SandboxConfig
from rlforge.sandbox.bwrap_sandbox import bwrap_usable
from rlforge.sandbox.subprocess_sandbox import fast_cores
from rlforge.schema.testsuite import TestSuite
from rlforge.verify.runner import run_suite

pytestmark = pytest.mark.skipif(not bwrap_usable(), reason="bwrap not usable here")


def burn(seconds: float) -> str:
    """A program that uses `seconds` of computing time (whatever the load), then
    echoes its input. process_time counts this process's CPU time only."""
    return ("import sys, time\n"
            f"t = time.process_time()\nwhile time.process_time() - t < {seconds}:\n    pass\n"
            "print(sys.stdin.read().strip())\n")


def suite(n_tests: int) -> TestSuite:
    return TestSuite.model_validate({"kind": "stdin_stdout", "io_pairs": [
        {"stdin": f"{i}\n", "stdout": f"{i}\n"} for i in range(n_tests)]})


def grade(code, n_tests, **cfg):
    sb = make_sandbox(SandboxConfig(backend="bwrap", mem_mb=1024, fast_cores_only=True, **cfg))
    return run_suite(sb, code, suite(n_tests))


def test_passing_suite_reports_its_cpu_time():
    r = grade(burn(0.2), 3, time_limit="cpu", cpu_s=5, timeout_s=30.0)
    assert r.failure_type.value == "pass"
    assert 0.6 <= r.cpu_time_s < 1.5  # 3 tests x 0.2 s, plus interpreter overhead


def test_budget_is_the_sum_over_tests():
    # 5 tests x 0.4 s = 2 s of computing time.
    # CPU rule, 1 s budget: over budget -> timeout, labelled "cpu".
    r = grade(burn(0.4), 5, time_limit="cpu", cpu_s=1, timeout_s=30.0)
    assert r.failure_type.value == "timeout" and r.timeout_kind == "cpu"
    # Same code, CPU rule with a 5 s budget: passes.
    r = grade(burn(0.4), 5, time_limit="cpu", cpu_s=5, timeout_s=30.0)
    assert r.failure_type.value == "pass"


def test_busy_loop_is_a_cpu_timeout():
    r = grade("while True:\n    pass\n", 1, time_limit="cpu", cpu_s=1, timeout_s=30.0)
    assert r.failure_type.value == "timeout" and r.timeout_kind == "cpu"
    assert r.execution_time_s < 10  # stopped by the CPU budget, not the 30 s clock


def test_sleeping_program_hits_the_safety_net():
    r = grade("import time\ntime.sleep(30)\n", 1, time_limit="cpu", cpu_s=20, timeout_s=2.0)
    assert r.failure_type.value == "timeout" and r.timeout_kind == "wall"


@pytest.fixture
def busy_machine():
    """3 busy processes per fast core, pinned to the same cores the graded code
    runs on: each gets about a third of a core, so clock time stretches ~3x."""
    cores = sorted(fast_cores())
    hogs = []
    for _ in range(3 * len(cores)):
        p = subprocess.Popen([sys.executable, "-c", "while True: pass"])
        os.sched_setaffinity(p.pid, cores)
        hogs.append(p)
    yield
    for p in hogs:
        p.kill()
    for p in hogs:
        p.wait()


def test_verdict_does_not_depend_on_machine_load(busy_machine):
    # 3 tests x 0.5 s = 1.5 s of computing time; on the loaded machine that takes
    # several seconds on the clock.
    code = burn(0.5)
    # CPU rule, 3 s budget: still passes under load (computing time is unchanged).
    r = grade(code, 3, time_limit="cpu", cpu_s=3, timeout_s=60.0)
    assert r.failure_type.value == "pass", (r.failure_type, r.stderr)
    assert r.cpu_time_s < 3
    # The old wall rule with the same 3 s budget: the same code times out under
    # load. This is the failure the CPU rule removes.
    r_wall = grade(code, 3, time_limit="wall", cpu_s=3, timeout_s=3.0)
    assert r_wall.failure_type.value == "timeout"


def test_function_suites_use_the_cpu_limit_and_the_clock_as_safety_net():
    sb = make_sandbox(SandboxConfig(backend="bwrap", mem_mb=1024, time_limit="cpu",
                                    cpu_s=1, timeout_s=30.0))
    s = TestSuite.model_validate({"kind": "assert", "asserts": ["assert f() == 1"]})
    r = run_suite(sb, "def f():\n    while True:\n        pass\n", s)
    assert r.failure_type.value == "timeout" and r.timeout_kind == "cpu"
    sb = make_sandbox(SandboxConfig(backend="bwrap", mem_mb=1024, time_limit="cpu",
                                    cpu_s=20, timeout_s=2.0))
    r = run_suite(sb, "import time\ndef f():\n    time.sleep(30)\n", s)
    assert r.failure_type.value == "timeout" and r.timeout_kind == "wall"


def test_rule_is_part_of_the_config_id():
    base = dict(backend="bwrap", timeout_s=60.0, cpu_s=60, mem_mb=8192, fast_cores_only=True)
    # Default (wall) keeps the id every earlier result was recorded under.
    assert SandboxConfig(**base).sandbox_config_id == \
        SandboxConfig(**base, time_limit="wall").sandbox_config_id
    assert SandboxConfig(**base).sandbox_config_id != \
        SandboxConfig(**base, time_limit="cpu").sandbox_config_id

