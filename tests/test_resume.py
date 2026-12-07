"""Resume in the same run folder (train/resume.py, 2026-12-07).

A crashed run resumed from checkpoint-N must continue in its own folder with every
step recorded once: records of steps > N (written by the dead process after the
checkpoint) are moved to discarded_after_stepN/, never deleted, and nothing at or
before step N changes.
"""

import importlib.util
import json
import os
from pathlib import Path

import pytest

from rlforge.train.resume import discard_after, exec_row_step, prepare_resume

_REPO = Path(__file__).resolve().parents[1]
CONFIG = "experiment_id: exp\nseed: 0\n"


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def _write_tb(tb_dir: Path, steps) -> None:
    """One event file with a scalar 'reward' = step / 10 at each step."""
    from torch.utils.tensorboard import SummaryWriter
    w = SummaryWriter(str(tb_dir))
    for s in steps:
        w.add_scalar("reward", s / 10, s)
    w.close()


def _tb_scalars(tb_dir: Path) -> dict[int, list[float]]:
    from tensorboard.backend.event_processing.event_file_loader import EventFileLoader
    out: dict[int, list[float]] = {}
    for f in sorted(tb_dir.glob("events.out.tfevents.*")):
        for e in EventFileLoader(str(f)).Load():
            for v in e.summary.value:
                if v.tag == "reward":
                    val = v.simple_value if v.HasField("simple_value") else \
                        float(__import__("tensorboard").util.tensor_util.make_ndarray(v.tensor))
                    out.setdefault(e.step, []).append(round(val, 4))
    return out


@pytest.fixture
def crashed_run(tmp_path):
    """A run that saved checkpoints 2 and 4, then crashed during step 7.

    executions.jsonl mixes the two row formats: steps 1-3 legacy (reward_call
    only, one call per step), steps 4-6 with "step".
    """
    run = tmp_path / "runs" / "train" / "20261206T000000Z-exp"
    run.mkdir(parents=True)
    (run / "run_config.yaml").write_text(CONFIG)
    (run / "run_meta.json").write_text(json.dumps({"status": "running", "ended_at": None}))
    rows = [{"task_id": f"T{s}", "reward_call": s - 1} for s in (1, 2, 3)]
    rows += [{"task_id": f"T{s}", "reward_call": s - 1, "step": s} for s in (4, 5, 6)]
    _write_jsonl(run / "executions.jsonl", rows)
    _write_jsonl(run / "vram.jsonl", [{"step": s} for s in range(1, 7)])
    _write_jsonl(run / "val_summary.jsonl", [{"step": 0}, {"step": 4}, {"step": 6}])
    _write_jsonl(run / "val_executions.jsonl",
                 [{"step": s, "task_id": t} for s in (0, 4, 6) for t in ("a", "b")])
    (run / "completions").mkdir()
    for s in range(1, 7):
        (run / "completions" / f"completions_{s:05d}.parquet").write_text(str(s))
    for s in (2, 4, 6):
        snap = run / "snapshots" / f"step-{s:04d}"
        snap.mkdir(parents=True)
        (snap / "adapter.bin").write_text(str(s))
    for s in (2, 4, 6):
        ck = run / f"checkpoint-{s}"
        ck.mkdir()
        (ck / "trainer_state.json").write_text(json.dumps({"global_step": s}))
    _write_tb(run / "tb", range(1, 7))
    cfg = tmp_path / "config.yaml"
    cfg.write_text(CONFIG)
    return run, cfg


def test_resume_keeps_steps_up_to_n_and_moves_the_rest(crashed_run):
    run, cfg = crashed_run
    run_dir, step = prepare_resume(run / "checkpoint-4", cfg, calls_per_step=1.0)
    assert run_dir == run.resolve() and step == 4
    gone = run / "discarded_after_step4"

    # JSONL logs: only steps <= 4 stay; the rest is in the discard folder.
    assert [r["task_id"] for r in _read_jsonl(run / "executions.jsonl")] == ["T1", "T2", "T3", "T4"]
    assert [r["task_id"] for r in _read_jsonl(gone / "executions.jsonl")] == ["T5", "T6"]
    assert [r["step"] for r in _read_jsonl(run / "vram.jsonl")] == [1, 2, 3, 4]
    assert [r["step"] for r in _read_jsonl(run / "val_summary.jsonl")] == [0, 4]  # probe at N kept
    assert {r["step"] for r in _read_jsonl(run / "val_executions.jsonl")} == {0, 4}
    assert [r["step"] for r in _read_jsonl(gone / "val_summary.jsonl")] == [6]
    # Full originals kept, nothing lost.
    assert len(_read_jsonl(gone / "originals" / "executions.jsonl")) == 6

    # Files and folders of later steps moved, earlier ones untouched.
    assert sorted(p.name for p in (run / "completions").iterdir()) == \
        [f"completions_{s:05d}.parquet" for s in range(1, 5)]
    assert sorted(p.name for p in (gone / "completions").iterdir()) == \
        ["completions_00005.parquet", "completions_00006.parquet"]
    assert sorted(p.name for p in (run / "snapshots").iterdir()) == ["step-0002", "step-0004"]
    assert (gone / "snapshots" / "step-0006" / "adapter.bin").read_text() == "6"
    assert (run / "checkpoint-2").is_dir() and (run / "checkpoint-4").is_dir()
    assert not (run / "checkpoint-6").exists() and (gone / "checkpoint-6").is_dir()

    # TensorBoard: one clean file with steps 1-4 (values intact), old files moved.
    assert _tb_scalars(run / "tb") == {s: [s / 10] for s in range(1, 5)}
    assert sorted(_tb_scalars(gone / "tb")) == list(range(1, 7))

    # Provenance.
    meta = json.loads((run / "run_meta.json").read_text())
    assert meta["status"] == "running" and len(meta["resumes"]) == 1
    assert meta["resumes"][0]["step"] == 4 and meta["resumes"][0]["previous_status"] == "running"
    assert json.loads((gone / "discard_summary.json").read_text())["resume_step"] == 4


def test_new_tensorboard_events_follow_the_filtered_file(crashed_run):
    """After the resume the trainer writes a new event file; together they give
    each step once (as TensorBoard reads them, in file-name order)."""
    run, cfg = crashed_run
    prepare_resume(run / "checkpoint-4", cfg, calls_per_step=1.0)
    _write_tb(run / "tb", range(5, 8))  # the resumed process: steps 5-7, new values
    assert _tb_scalars(run / "tb") == {s: [s / 10] for s in range(1, 8)}


def test_changed_config_is_refused_and_nothing_moves(crashed_run):
    run, cfg = crashed_run
    cfg.write_text(CONFIG + "# edited\n")
    before = sorted(str(p) for p in run.rglob("*"))
    with pytest.raises(ValueError, match="exact config"):
        prepare_resume(run / "checkpoint-4", cfg, calls_per_step=1.0)
    assert sorted(str(p) for p in run.rglob("*")) == before


def test_checkpoint_name_must_match_its_step(crashed_run):
    run, cfg = crashed_run
    (run / "checkpoint-4" / "trainer_state.json").write_text(json.dumps({"global_step": 3}))
    with pytest.raises(ValueError, match="checkpoint-3"):
        prepare_resume(run / "checkpoint-4", cfg, calls_per_step=1.0)


def test_second_resume_from_same_checkpoint_gets_its_own_discard_folder(crashed_run):
    run, cfg = crashed_run
    prepare_resume(run / "checkpoint-4", cfg, calls_per_step=1.0)
    # The resumed process reaches step 5, then crashes again.
    with (run / "executions.jsonl").open("a") as fh:
        fh.write(json.dumps({"task_id": "T5b", "reward_call": 4, "step": 5}) + "\n")
    prepare_resume(run / "checkpoint-4", cfg, calls_per_step=1.0)
    assert [r["task_id"] for r in _read_jsonl(run / "discarded_after_step4-2" / "executions.jsonl")] == ["T5b"]
    assert [r["task_id"] for r in _read_jsonl(run / "discarded_after_step4" / "executions.jsonl")] == ["T5", "T6"]
    assert len(json.loads((run / "run_meta.json").read_text())["resumes"]) == 2


def test_resume_from_the_last_step_moves_nothing(crashed_run):
    run, _ = crashed_run
    summary = discard_after(run, 6, calls_per_step=1.0)
    assert summary["moved"] == [] and not (run / "discarded_after_step6").exists()
    assert len(_read_jsonl(run / "executions.jsonl")) == 6


@pytest.mark.parametrize("calls_per_step, calls, steps", [
    (1.0, [0, 1, 2], [1, 2, 3]),          # one generation batch per step (our runs)
    (2.0, [0, 1, 2, 3], [1, 1, 2, 2]),    # two reward calls per step
    (0.5, [0, 1], [1, 3]),                # one batch covers two steps
])
def test_legacy_rows_map_reward_call_to_step(calls_per_step, calls, steps):
    assert [exec_row_step({"reward_call": c}, calls_per_step) for c in calls] == steps
    assert exec_row_step({"reward_call": 0, "step": 9}, calls_per_step) == 9  # explicit wins


def test_reward_rows_carry_the_step(tmp_path):
    """The callback sets reward.step at each step begin; every row records it."""
    from rlforge.sandbox.base import SandboxConfig
    from rlforge.schema.task import CodeTask
    from rlforge.schema.testsuite import TestSuite
    from rlforge.train.reward import VerifierReward
    task = CodeTask(task_id="T/1", source="unit-test", prompt="def add_one(x):",
                    entry_point="add_one", test_suites={"hidden": TestSuite(
                        kind="assert", asserts=["assert add_one(1) == 2"])})
    log = tmp_path / "executions.jsonl"
    r = VerifierReward({task.task_id: task}, SandboxConfig(backend="subprocess"),
                       execution_log_path=log)
    answer = "```python\ndef add_one(x):\n    return x + 1\n```"
    r(completions=[answer], task_id=[task.task_id])
    r.step = 21
    r(completions=[answer], task_id=[task.task_id])
    rows = _read_jsonl(log)
    assert "step" not in rows[0] and rows[1]["step"] == 21


def test_tensorboard_short_name_is_reused_on_resume(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("train_grpo", _REPO / "scripts" / "train_grpo.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.delenv("TENSORBOARD_LOGGING_DIR", raising=False)
    run_dir = tmp_path / "runs" / "train" / "20261010T000000Z-exp"
    run_dir.mkdir(parents=True)
    links_dir = tmp_path / "runs" / "tb"
    links_dir.mkdir(parents=True)
    # The first launch's link, made at another minute than this call.
    (links_dir / "1010-0000-exp").symlink_to(os.path.relpath(run_dir / "tb", links_dir))
    module.setup_tensorboard_dir(run_dir, "exp")
    assert [p.name for p in links_dir.iterdir()] == ["1010-0000-exp"]


def test_calls_per_step_from_config():
    spec = importlib.util.spec_from_file_location("train_grpo", _REPO / "scripts" / "train_grpo.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    from rlforge.train.grpo_config import load_grpo_config
    cfg = load_grpo_config(_REPO / "configs" / "grpo-vanilla-gemma4-e2b.yaml")
    assert module.reward_calls_per_step(cfg) == 1.0  # 8 tasks x 8 answers, batch of 64
