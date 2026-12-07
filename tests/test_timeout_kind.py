"""Which limit stopped a timed-out answer: "cpu" (too slow) or "wall" (waiting/hung).

Real bwrap sandbox, tiny limits, both grading paths (stdin/stdout runner and
function-call asserts). Added 2026-12-05 with ExecutionResult.timeout_kind.
"""

import pytest

from rlforge.sandbox import make_sandbox
from rlforge.sandbox.base import SandboxConfig
from rlforge.sandbox.bwrap_sandbox import bwrap_usable
from rlforge.schema.testsuite import TestSuite
from rlforge.verify.runner import run_suite

pytestmark = pytest.mark.skipif(not bwrap_usable(), reason="bwrap not usable here")

BUSY = "while True:\n    pass\n"
SLEEP = "import time\ntime.sleep(30)\n"


def stdio_suite():
    return TestSuite.model_validate({"kind": "stdin_stdout", "io_pairs": [{"stdin": "1\n", "stdout": "1\n"}]})


def assert_suite():
    return TestSuite.model_validate({"kind": "assert", "asserts": ["assert f() == 1"]})


@pytest.mark.parametrize("suite_fn, code, cfg, kind", [
    # busy loop: the CPU cap (1 s) fires long before the wall clock (10 s)
    (stdio_suite, BUSY, dict(cpu_s=1, timeout_s=10.0), "cpu"),
    (assert_suite, "def f():\n    while True:\n        pass\n", dict(cpu_s=1, timeout_s=10.0), "cpu"),
    # sleeping uses no CPU: only the wall clock (2 s) can stop it
    (stdio_suite, SLEEP, dict(cpu_s=20, timeout_s=2.0), "wall"),
    (assert_suite, "import time\ndef f():\n    time.sleep(30)\n", dict(cpu_s=20, timeout_s=2.0), "wall"),
])
def test_timeout_kind(suite_fn, code, cfg, kind):
    sb = make_sandbox(SandboxConfig(backend="bwrap", mem_mb=1024, **cfg))
    r = run_suite(sb, code, suite_fn())
    assert r.failure_type.value == "timeout"
    assert r.timeout_kind == kind


def test_no_timeout_kind_when_it_passes():
    sb = make_sandbox(SandboxConfig(backend="bwrap", mem_mb=1024, cpu_s=5, timeout_s=10.0))
    r = run_suite(sb, "print(input())", stdio_suite())
    assert r.passed and r.timeout_kind is None
