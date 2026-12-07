"""
sandbox/base.py
───────────────
The Sandbox abstraction (PLAN §1.3).

Everything upstream (extraction, registry, metrics, pipeline) talks to the
`Sandbox` Protocol and consumes `ExecutionResult` — it never knows which backend
ran the code. That is the seam that keeps the project scalable: the M1 backends
are subprocess+rlimit (A+B) and bubblewrap (C); a future `ContainerSandbox`
(podman/docker) is a new class implementing this Protocol plus a config switch,
with zero changes to the pipeline. `SandboxConfig.sandbox_config_id` is what the
run registry stamps onto each ExecutionRecord so a result is always
interpretable against the cage that produced it.
"""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, Field

from rlforge.schema.execution import ExecutionResult

if TYPE_CHECKING:
    from rlforge.schema.testsuite import TestKind

# Backends selectable from config. "subprocess" = A+B (rlimit, no namespaces);
# "bwrap" = C (kernel-enforced cage). "container" is reserved, not implemented.
SandboxBackend = Literal["subprocess", "bwrap", "container"]


class SandboxConfig(BaseModel):
    """Resource + isolation limits for one sandbox, and its identity.

    The config is content-addressed: `sandbox_config_id` is derived from the
    limit fields, so two configs with identical limits share an id and results
    are comparable, while any change to a limit yields a new id (and old records
    stay correctly attributed to the cage they actually ran in).
    """

    backend: SandboxBackend = "subprocess"

    # Wall-clock kill (covers infinite loops and sleep hangs).
    timeout_s: float = Field(default=8.0, gt=0.0)
    # Hard address-space cap (RLIMIT_AS), OS-enforced — a memory bomb is killed
    # by the kernel, not left to take down the host via OOM.
    mem_mb: int = Field(default=512, gt=0)
    # CPU-time cap (RLIMIT_CPU), seconds. Backstops the wall-clock timeout
    # against busy loops; rounded up to a whole second by the kernel.
    cpu_s: int = Field(default=10, gt=0)
    # Max bytes any single file the code writes may reach (RLIMIT_FSIZE) — stops
    # a runaway write from filling the disk.
    fsize_mb: int = Field(default=64, gt=0)
    # Max child processes (RLIMIT_NPROC) — 0 means the code may not fork at all,
    # blocking fork bombs and subprocess spawning at the OS level.
    nproc: int = Field(default=0, ge=0)
    # Run graded code on the fastest CPU cores only (sched_setaffinity). The DGX
    # Spark has 10 fast (Cortex-X925, 3.9 GHz) and 10 slow (Cortex-A725, 2.8 GHz)
    # cores; with several answers graded at once, code that lands on a slow core
    # uses more CPU time, so a borderline solution passes or times out depending
    # on where it ran (2026-12-05: 1-5 of 444 verdicts changed at 16 workers).
    # Pinned, a verdict no longer depends on load. Keep parallel graders <= the
    # number of fast cores. False = the old behaviour (any core).
    fast_cores_only: bool = Field(default=False)
    # Which clock the stdin/stdout suite's time budget is counted on (2026-12-06).
    #   "wall": timeout_s of clock time for the whole suite (the original rule).
    #   "cpu":  cpu_s of COMPUTING time summed over the suite's tests; timeout_s is
    #           then only a safety net for programs that sleep or hang. Clock time
    #           grows when other processes share the cores (seen in the Gemma sweep:
    #           code that runs in 37 s alone went past 60 s under load); computing
    #           time does not, so the verdict no longer depends on machine load.
    #   "lcb":  LiveCodeBench's official rule (lcb_runner, 2026-12-06): timeout_s of
    #           clock time PER TEST CASE (LiveCodeBench: 6 s), stopping at the first
    #           failure, plus its overall limit (timeout_s + 1) x tests + 5 s per
    #           answer for stuck cases. Function suites: timeout_s to define the
    #           solution, then timeout_s per call. cpu_s is only a runaway backstop
    #           and must exceed the overall limit.
    # Function-call (assert) suites under "wall"/"cpu" run in one process whose
    # RLIMIT_CPU (cpu_s) is the computing-time limit; timeout_s is its clock limit.
    time_limit: Literal["wall", "cpu", "lcb"] = Field(default="wall")

    @property
    def sandbox_config_id(self) -> str:
        """Stable, content-derived id for this configuration.

        Hashes the limit fields (not transient state) so the id is reproducible
        across runs and processes. Prefixed with the backend for readability in
        logs, e.g. "subprocess-1a2b3c4d".
        """
        payload = (
            f"{self.backend}|t={self.timeout_s}|m={self.mem_mb}|c={self.cpu_s}"
            f"|f={self.fsize_mb}|n={self.nproc}"
        )
        if self.fast_cores_only:  # appended only when set: older ids stay unchanged
            payload += "|fast"
        if self.time_limit != "wall":  # same: only a non-default rule changes the id
            payload += f"|time={self.time_limit}"
        digest = hashlib.sha256(payload.encode()).hexdigest()[:8]
        return f"{self.backend}-{digest}"


def standard_grading_config() -> SandboxConfig:
    """THE grader settings of the Gemma-era work (2026-12-06): every eval and
    training run uses exactly these, so their numbers are comparable.

    - time: LiveCodeBench's official rule (time_limit "lcb"): 6 s of clock time per
      test case, plus LiveCodeBench's overall limit (6 + 1) x tests + 5 s. Copied
      from the benchmark we report on, so scores follow its convention; its README
      states the time limits cause < 0.5 points of variation;
    - cpu_s 3600: only a runaway backstop (never binding under the clock limits);
    - memory 8 GB per process (LiveCodeBench sets none; kept as a safety cap);
      graded code pinned to the fast cores (keep parallel graders <= 10).
    Training configs must set the same values (tests/test_lcb_time_rule.py).
    """
    return SandboxConfig(backend="bwrap", time_limit="lcb", timeout_s=6.0, cpu_s=3600,
                         mem_mb=8192, fast_cores_only=True)


@runtime_checkable
class Sandbox(Protocol):
    """A cage that runs candidate code against a test suite, safely.

    Implementations execute `candidate_code` followed by `test_code` in an
    isolated environment and return a structured `ExecutionResult`. They must
    never let candidate code touch the host beyond the cage's declared limits.
    """

    config: SandboxConfig

    def run(
        self, candidate_code: str, test_code: str, mode: "TestKind" = "assert"
    ) -> ExecutionResult:
        """Execute candidate + test code; return the structured outcome.

        `mode` selects how the candidate is assembled into the script (see
        subprocess_sandbox.build_script): "assert" runs the candidate inline as a
        function definition; "stdin_stdout" binds it as an inert string the test
        fragment execs once per IO pair with stdin/stdout redirected.

        Must not raise on candidate misbehavior (crashes, timeouts, bad syntax):
        those are reported inside the ExecutionResult. May raise only on
        environment/infrastructure faults (e.g. the backend binary is missing).
        """
        ...
