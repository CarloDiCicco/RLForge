"""Grading must not slow down when other threads of the grading process are busy.

Found 2026-12-05 in the Gemma sweep: grading runs in the same process as the
vLLM client (or the trainer). subprocess.communicate() fed stdin 512 bytes and
read stdout 32 KB per loop turn, re-taking the GIL each turn; with busy threads
every turn waited, so a task with 48 MB of test input timed out (60 s) although
its answer passes in 3 s, and a 72 MB output took ~40 s. Fix (subprocess_sandbox):
stdin from a temp file, stdout/stderr read 1 MB per turn. This test reproduces
the busy process with GIL-holding threads and checks both directions stay fast.
"""

import threading
import time

import pytest

from rlforge.sandbox import make_sandbox
from rlforge.sandbox.base import SandboxConfig
from rlforge.sandbox.bwrap_sandbox import bwrap_usable

pytestmark = pytest.mark.skipif(not bwrap_usable(), reason="bwrap not usable here")


@pytest.fixture
def busy_threads():
    """Three pure-Python loops: they hold the GIL as much as they can."""
    stop = threading.Event()

    def hog():
        x = 0
        while not stop.is_set():
            x = (x + 1) % 1000003

    ts = [threading.Thread(target=hog, daemon=True) for _ in range(3)]
    for t in ts:
        t.start()
    yield
    stop.set()
    for t in ts:
        t.join()


def test_big_stdin_and_stdout_with_busy_threads(busy_threads):
    sb = make_sandbox(SandboxConfig(backend="bwrap", mem_mb=2048, timeout_s=60.0, cpu_s=60))
    data = b"123456789\n" * 3_000_000  # 30 MB in
    # Echo the input back (30 MB out) and print the byte count.
    script = ("import sys\nb = sys.stdin.buffer.read()\nsys.stdout.write(b.decode())\n"
              "print(len(b))\n")
    t0 = time.monotonic()
    r = sb.run_script(script, data)
    elapsed = time.monotonic() - t0
    assert r.failure_type.value != "timeout"
    assert r.stdout.endswith(str(len(data)))
    # Unaffected this takes ~1-2 s; before the fix the input alone took > 60 s.
    assert elapsed < 20, f"took {elapsed:.1f} s"
