"""
sandbox/subprocess_sandbox.py
─────────────────────────────
SubprocessSandbox — layers A + B of the cage (PLAN §1.3).

  A. Subprocess isolation + sentinel pass-detection.
       The candidate runs in a separate `python` process in a throwaway cwd.
       passed=True requires exit code 0 AND a sentinel token in stdout, so a
       candidate cannot fake a pass by exiting early (e.g. raise SystemExit(0))
       before the tests run.
  B. OS-enforced resource limits via resource.setrlimit in a preexec_fn.
       Applied in the child after fork, before exec, so the limits are in force
       for the whole interpreter lifetime: address space (RLIMIT_AS), CPU time
       (RLIMIT_CPU), file size (RLIMIT_FSIZE), and process count (RLIMIT_NPROC).
       A memory bomb is killed by the kernel, not left to OOM the host.

This is the portable base backend. BwrapSandbox (layer C) reuses this script
builder + classification and adds kernel-level network/filesystem isolation.

Not a defense against a determined adversary (ctypes can issue raw syscalls);
it is a robust cage against the realistic threat — buggy/hallucinated code from
a code model run thousands of times. Layer C tightens it further.
"""

from __future__ import annotations

import os
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from rlforge.classify.taxonomy import classify_failure
from rlforge.sandbox.base import SandboxConfig
from rlforge.sandbox.preamble import LIVECODEBENCH_IMPORTS, SAFETY_PREAMBLE
from rlforge.schema.execution import ExecutionResult
from rlforge.schema.testsuite import TestKind

# Unique token printed only after the test code completes. Required (with exit
# code 0) before we report passed=True — proves execution reached the end.
_PASS_SENTINEL = "__RLFORGE_TESTS_COMPLETE_9e4d1c7a__"

# Name the candidate source is bound to (as an inert string) for stdin/stdout
# mode, where the test fragment compiles+execs it once per IO pair rather than
# running it inline. Must match the name the compiler's stdin_stdout fragment
# reads (verify/compiler.py). Kept obscure so candidate code cannot collide.
CANDIDATE_SRC_VAR = "__RLFORGE_CANDIDATE_SRC_7f3a__"

_MB = 1024 * 1024


def build_script(
    candidate_code: str, test_code: str, mode: TestKind = "assert"
) -> str:
    """Assemble preamble + candidate + test + sentinel into one runnable script.

    The sentinel print is the last statement, reached only if candidate and test
    code both ran without raising or exiting early.

    `mode` selects how the candidate is placed, matching the test suite kind:

      - "assert": the candidate is pasted and executed inline. It defines a
        function the appended asserts then call. Runs once.

      - "stdin_stdout": the candidate is a whole program that reads stdin and
        prints stdout, so it must NOT run inline — pasted inline it would execute
        once at import on empty stdin (EOFError) before the tests run, and a
        top-level program cannot be re-invoked per IO pair. Instead the candidate
        source is bound to CANDIDATE_SRC_VAR as an inert string; the test fragment
        (from verify/compiler.py) compiles it and execs it once per pair with
        stdin/stdout redirected.
    """
    if mode == "stdin_stdout":
        candidate_block = f"{CANDIDATE_SRC_VAR} = {candidate_code!r}"
    else:
        candidate_block = candidate_code.rstrip()
    return (
        LIVECODEBENCH_IMPORTS
        + "\n"
        + SAFETY_PREAMBLE
        + "\n\n"
        + candidate_block
        + "\n\n"
        + test_code.lstrip()
        + f'\nprint("{_PASS_SENTINEL}")\n'
    )


def _make_limit_preexec(config: SandboxConfig, *, apply_nproc: bool = True):
    """Build a preexec_fn that applies setrlimit in the forked child.

    Runs after fork() and before exec(), so the limits bind the launched process
    and (since rlimits inherit across fork/exec) any descendants. Hard == soft,
    so they cannot be raised. Kept tiny and import-free: preexec_fn runs in a
    fragile post-fork context where almost nothing is safe to call.

    apply_nproc: when False, RLIMIT_NPROC is NOT set. The bwrap backend needs
    this off — bwrap is the process we launch and it must fork once to start the
    interpreter, so capping its process count at 0 would make bwrap itself fail
    ("Creating new namespace failed: Resource temporarily unavailable"). The
    other limits (AS/CPU/FSIZE) still inherit to the caged interpreter, and
    bwrap's PID namespace already constrains process spawning inside the cage.
    """
    mem_bytes = config.mem_mb * _MB
    cpu_s = config.cpu_s
    # Computed here, before the fork: the preexec context must stay trivial.
    cores = fast_cores() if config.fast_cores_only else None
    fsize_bytes = config.fsize_mb * _MB
    nproc = config.nproc

    def _set_limits() -> None:
        # Address space: the hard memory cap. Allocation past this fails with
        # MemoryError (or the kernel kills the process), never the host OOM.
        resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
        # CPU seconds: backstops the wall-clock timeout against busy loops.
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s))
        # Max single-file size: stops a runaway write filling the disk.
        resource.setrlimit(resource.RLIMIT_FSIZE, (fsize_bytes, fsize_bytes))
        # Max processes: 0 blocks fork/spawn. Skipped for bwrap (see docstring).
        if apply_nproc:
            resource.setrlimit(resource.RLIMIT_NPROC, (nproc, nproc))
        # Fast cores only (SandboxConfig.fast_cores_only); inherited by bwrap's
        # child, the interpreter that runs the candidate.
        if cores is not None:
            os.sched_setaffinity(0, cores)

    return _set_limits


_READ_CHUNK = 1 << 20      # bytes per os.read of the child's stdout/stderr
_PIPE_SIZE = 1 << 20       # pipe capacity asked of the kernel (default 64 KB)


def _run_captured(cmd: list[str], *, stdin_file, timeout: float, cwd: str,
                  preexec_fn) -> subprocess.CompletedProcess:
    """subprocess.run(capture_output=True, timeout=...) with 1 MB reads (2026-12-05).

    subprocess.communicate() reads 32 KB per loop turn and re-takes the GIL each
    turn. With other busy threads in this process (vLLM client, trainer) every
    turn waits, and a 72 MB program output took ~40 s instead of 2 s: close to
    the time limit, so a false-timeout risk. Here the pipes are enlarged to 1 MB
    and read 1 MB at a time: ~30x fewer turns. Same contract as subprocess.run:
    on timeout the child is SIGKILLed, reaped, and TimeoutExpired carries the
    output read so far.
    """
    import fcntl
    import selectors

    proc = subprocess.Popen(cmd, stdin=stdin_file, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, cwd=cwd, preexec_fn=preexec_fn)
    deadline = time.monotonic() + timeout
    chunks: dict[int, list[bytes]] = {proc.stdout.fileno(): [], proc.stderr.fileno(): []}
    with selectors.DefaultSelector() as sel:
        for f in (proc.stdout, proc.stderr):
            try:  # best effort: falls back to the default size if refused
                fcntl.fcntl(f.fileno(), fcntl.F_SETPIPE_SZ, _PIPE_SIZE)
            except OSError:
                pass
            sel.register(f, selectors.EVENT_READ)
        timed_out = False
        while sel.get_map():
            left = deadline - time.monotonic()
            if left <= 0:
                timed_out = True
                break
            for key, _ in sel.select(timeout=left):
                data = os.read(key.fd, _READ_CHUNK)
                if data:
                    chunks[key.fd].append(data)
                else:  # EOF on this pipe
                    sel.unregister(key.fileobj)
    out = b"".join(chunks[proc.stdout.fileno()])
    err = b"".join(chunks[proc.stderr.fileno()])
    proc.stdout.close()
    proc.stderr.close()
    if not timed_out:
        # Both pipes closed: the child is exiting; wait for it within the budget.
        try:
            proc.wait(timeout=max(0.0, deadline - time.monotonic()) + 1.0)
        except subprocess.TimeoutExpired:
            timed_out = True
    if timed_out:
        proc.kill()
        proc.wait()
        raise subprocess.TimeoutExpired(cmd, timeout, output=out, stderr=err)
    return subprocess.CompletedProcess(cmd, proc.returncode, out, err)


def fast_cores() -> set[int]:
    """CPUs with the highest maximum clock (the big cores of a big.LITTLE CPU).

    Read from cpufreq; on a machine where every core has the same maximum this
    is simply all cores. Raises if the information is missing, rather than
    silently grading on whatever core.
    """
    freqs = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        f = Path(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/cpuinfo_max_freq")
        if f.exists():
            freqs[cpu] = int(f.read_text())
    if not freqs:
        raise RuntimeError("fast_cores_only: no cpufreq information to find the fast cores")
    top = max(freqs.values())
    return {c for c, f in freqs.items() if f == top}


class SubprocessSandbox:
    """Runs candidate code in a resource-limited subprocess (layers A+B)."""

    def __init__(self, config: SandboxConfig | None = None) -> None:
        self.config = config or SandboxConfig(backend="subprocess")

    def _command(self, script_path: Path) -> list[str]:
        """The argv to execute the script. Overridden by BwrapSandbox to wrap
        this command inside `bwrap`."""
        return [sys.executable, str(script_path)]

    def _preexec(self, allow_fork: bool = False):
        """The preexec_fn applying resource limits. Overridden by BwrapSandbox
        to skip the NPROC cap (bwrap must fork to launch the interpreter).

        allow_fork: the per-test runner of verify/runner.py forks one child per
        test, so RLIMIT_NPROC=0 must not be applied to it. The other limits
        (memory, CPU seconds, file size) still bind, and each forked child
        inherits them."""
        return _make_limit_preexec(self.config, apply_nproc=not allow_fork)

    def run(
        self, candidate_code: str, test_code: str, mode: TestKind = "assert"
    ) -> ExecutionResult:
        return self.run_script(build_script(candidate_code, test_code, mode))

    def run_script(
        self,
        script: str,
        stdin_data: bytes | None = None,
        *,
        allow_fork: bool = False,
        timeout_s: float | None = None,
    ) -> ExecutionResult:
        """Run an already-assembled script in the cage, optionally feeding stdin.

        Used directly by verify/runner.py, which builds its own scripts (the
        per-test runner and the function-call evaluator) so that expected outputs
        never enter the sandbox. Pass/fail still means exit code 0 AND the pass
        sentinel printed by the script; the caller decides what the stdout means.
        """
        tmp_path: Path | None = None
        try:
            # Write the script to a temp file (not -c): no argv length limit, and
            # tracebacks carry real line numbers for classification.
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".py", delete=False, encoding="utf-8"
            ) as tmp:
                tmp.write(script)
                tmp_path = Path(tmp.name)

            # stdin comes from an anonymous temp file, not a pipe (2026-12-05).
            # With a pipe, subprocess.communicate() writes the input 512 bytes
            # per loop turn, each turn re-taking the GIL; when other threads in
            # this process are busy (the vLLM client in the sweep, the trainer),
            # every turn waits, and a 48 MB test input took longer than the 60 s
            # limit: false timeouts on code that passes in 3 s alone. A file
            # needs no help from this process. stdout/stderr stay pipes (read
            # 1 MB per turn in _run_captured; a file would fall under RLIMIT_FSIZE).
            with tempfile.TemporaryDirectory() as work_dir, \
                    tempfile.TemporaryFile() as stdin_file:
                stdin_file.write(stdin_data if stdin_data is not None else b"")
                stdin_file.seek(0)
                start = time.perf_counter()
                try:
                    proc = _run_captured(
                        self._command(tmp_path),
                        # bytes in, decoded below with errors="replace": a
                        # program printing invalid UTF-8 must not crash grading.
                        stdin_file=stdin_file,
                        timeout=timeout_s or self.config.timeout_s,
                        cwd=work_dir,              # isolate file I/O to a temp dir
                        preexec_fn=self._preexec(allow_fork),  # layer B (limits)
                    )
                    proc = subprocess.CompletedProcess(
                        proc.args, proc.returncode,
                        proc.stdout.decode("utf-8", errors="replace"),
                        proc.stderr.decode("utf-8", errors="replace"),
                    )
                    elapsed = time.perf_counter() - start
                    return self._result_from_proc(proc, elapsed)
                except subprocess.TimeoutExpired as exc:
                    elapsed = time.perf_counter() - start
                    return self._timeout_result(exc, elapsed)
        finally:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink()

    # ── result construction ────────────────────────────────────────────────

    def _result_from_proc(
        self, proc: subprocess.CompletedProcess[str], elapsed: float
    ) -> ExecutionResult:
        sentinel_found = _PASS_SENTINEL in proc.stdout
        passed = proc.returncode == 0 and sentinel_found
        # Strip the sentinel so downstream sees only real model output.
        clean_stdout = proc.stdout.replace(_PASS_SENTINEL, "").rstrip("\n")

        # A candidate that busts the CPU-time cap (RLIMIT_CPU) is SIGKILLed by the
        # kernel — the wall-clock subprocess.run timeout never fires, so this path
        # (not _timeout_result) handles it. Route it to `timed_out` so it is
        # classified as TIMEOUT, not UNKNOWN: exceeding the compute budget is a
        # timeout regardless of whether the wall-clock or CPU limit tripped first.
        # subprocess reports a signal kill two ways depending on backend: the
        # direct child is -signal (subprocess backend), while bwrap relays its
        # inner child's death as 128+signal. Both are covered below.
        killed_by_signal = proc.returncode < 0 or proc.returncode >= 128
        cpu_timed_out = killed_by_signal and not proc.stderr.strip()

        failure_type = classify_failure(
            passed=passed,
            extracted=True,        # code reached the sandbox; extraction succeeded
            timed_out=cpu_timed_out,
            stderr=proc.stderr,
        )
        return ExecutionResult(
            passed=passed,
            failure_type=failure_type,
            stdout=clean_stdout,
            stderr=proc.stderr,
            traceback=_last_traceback(proc.stderr),
            execution_time_s=elapsed,
            memory_peak_mb=_child_peak_mem_mb(),
            exit_code=proc.returncode,
            timeout_kind="cpu" if cpu_timed_out else None,
        )

    def _timeout_result(
        self, exc: subprocess.TimeoutExpired, elapsed: float
    ) -> ExecutionResult:
        # stdout/stderr may be None if nothing flushed before the kill.
        stdout = exc.stdout or ""
        if isinstance(stdout, bytes):
            stdout = stdout.decode(errors="replace")
        stderr = exc.stderr or ""
        if isinstance(stderr, bytes):
            stderr = stderr.decode(errors="replace")
        return ExecutionResult(
            passed=False,
            failure_type=classify_failure(
                passed=False, extracted=True, timed_out=True, stderr=stderr
            ),
            stdout=stdout.replace(_PASS_SENTINEL, "").rstrip("\n"),
            stderr=stderr,
            traceback=None,
            execution_time_s=elapsed,
            memory_peak_mb=_child_peak_mem_mb(),
            exit_code=None,            # killed before it produced an exit code
            timeout_kind="wall",
        )


def _child_peak_mem_mb() -> float | None:
    """Physical RAM peak used by a terminated children since process start, in MB.

    Uses getrusage(RUSAGE_CHILDREN). ru_maxrss is kilobytes on Linux. This is
    cumulative across all children of this process, so it is an upper bound when
    many executions share one parent — adequate for analysis, not exact
    per-execution accounting. Returns None if unavailable.
    """
    try:
        ru = resource.getrusage(resource.RUSAGE_CHILDREN)
        return ru.ru_maxrss / 1024.0
    except (ValueError, OSError):
        return None


def _last_traceback(stderr: str) -> str | None:
    """Extract the final traceback block from stderr, if present."""
    marker = "Traceback (most recent call last):"
    idx = stderr.rfind(marker)
    if idx == -1:
        return None
    return stderr[idx:].strip() or None
