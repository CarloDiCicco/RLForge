"""
train/resume.py
───────────────
Resume a crashed training run IN ITS OWN FOLDER (added 2026-12-07).

Why. Until now `--resume <run>/checkpoint-N` created a second folder, so one run
ended up split in two (Gemma run 1: steps 1-20 in one folder, 21+ in another),
with the dead run's steps N+1.. still mixed into the first folder's logs. One run
should be one folder, with each step recorded exactly once.

What `prepare_resume` does, before the trainer is built:
  1. Checks the checkpoint (its step from trainer_state.json) and that the config
     file is byte-identical to the run's run_config.yaml: a resume with another
     config is a different run, so it is refused.
  2. Moves everything the crashed process recorded AFTER step N into
     <run>/discarded_after_stepN/ (never deleted):
       - rows of the per-step JSONL logs (executions, vram, validation) with a
         step > N; a full copy of every rewritten file is kept in originals/;
       - completions/completions_XXXXX.parquet, snapshots/step-XXXX and
         checkpoint-M with a step > N;
       - TensorBoard: the old event files are moved, and one new file with only
         the events of steps <= N is written back, so the curves have no
         duplicated or orphaned steps after the resume.
  3. Records the resume in run_meta.json (time, checkpoint, command, git state,
     where the discarded records went) and sets the status back to "running".

The probe at step N itself is kept: it measured the checkpoint the run resumes
from. The console log is outside the run folder: launch with `tee -a`.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any

from rlforge.registry.runinfo import git_commit, git_dirty, utc_now_iso
from rlforge.train.run_dir import META_FILE

# Per-step JSONL logs in the run folder, all with a "step" field (executions.jsonl
# is special-cased: older rows have only "reward_call").
_STEP_JSONL = ("vram.jsonl", "val_summary.jsonl", "val_executions.jsonl",
               "val_answers.jsonl")
_EXEC_LOG = "executions.jsonl"


def checkpoint_step(checkpoint: Path) -> int:
    """The optimizer step a checkpoint was saved at (trainer_state.json)."""
    state = json.loads((checkpoint / "trainer_state.json").read_text())
    step = int(state["global_step"])
    m = re.fullmatch(r"checkpoint-(\d+)", checkpoint.name)
    if m is None or int(m.group(1)) != step:
        raise ValueError(f"{checkpoint} does not look like the trainer's checkpoint-{step}")
    return step


def exec_row_step(row: dict, calls_per_step: float) -> int:
    """Optimizer step (1-based) an executions.jsonl row belongs to.

    Rows written since 2026-12-07 carry "step". Older rows only have reward_call,
    a 0-based count of reward calls in that process; one call scores one
    generation batch, which covers 1/calls_per_step optimizer steps.
    """
    if "step" in row:
        return int(row["step"])
    return int(row["reward_call"] // calls_per_step) + 1


def _split_jsonl(path: Path, keep, dest_dir: Path) -> tuple[int, int]:
    """Keep the rows where keep(row) is true; the others go to dest_dir/<name>.

    The untouched original is copied to dest_dir/originals/ first, and the kept
    rows are written to a temporary file that replaces the original in one step,
    so a crash mid-way never leaves a half-written log.
    """
    if not path.exists():
        return 0, 0
    lines = path.read_text().splitlines(keepends=True)
    kept, dropped = [], []
    for line in lines:
        if not line.strip():
            continue
        (kept if keep(json.loads(line)) else dropped).append(line)
    if not dropped:
        return len(kept), 0
    (dest_dir / "originals").mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, dest_dir / "originals" / path.name)
    (dest_dir / path.name).write_text("".join(dropped))
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("".join(kept))
    os.replace(tmp, path)
    return len(kept), len(dropped)


def _move(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(dest))


def _filter_tensorboard(tb_dir: Path, step: int, dest_dir: Path) -> tuple[int, int]:
    """Move the old event files to dest_dir/tb and write back one file holding only
    the events with step <= `step` (plus step-less header events)."""
    files = sorted(tb_dir.glob("events.out.tfevents.*")) if tb_dir.is_dir() else []
    if not files:
        return 0, 0
    # Imported here: tensorboard is only needed when there is something to filter.
    from tensorboard.backend.event_processing.event_file_loader import EventFileLoader
    from tensorboard.summary.writer.event_file_writer import EventFileWriter

    events = []
    for f in files:
        events.extend(EventFileLoader(str(f)).Load())
    keep = [e for e in events if e.step <= step]
    if len(keep) == len(events):
        return len(keep), 0
    for f in files:
        _move(f, dest_dir / "tb" / f.name)
    writer = EventFileWriter(str(tb_dir))
    for e in keep:
        if e.HasField("file_version"):
            continue  # the writer adds its own header
        writer.add_event(e)
    writer.close()
    return len(keep), len(events) - len(keep)


def discard_after(run_dir: Path, step: int, *, calls_per_step: float) -> dict[str, Any]:
    """Move every record of steps > `step` into <run_dir>/discarded_after_step<step>/.

    Returns a summary (also written to the discard folder). Nothing is deleted.
    """
    dest = run_dir / f"discarded_after_step{step}"
    n = 2
    while dest.exists():  # a second crash resumed from the same checkpoint
        dest = run_dir / f"discarded_after_step{step}-{n}"
        n += 1
    summary: dict[str, Any] = {"resume_step": step, "folder": dest.name}

    summary[_EXEC_LOG] = _split_jsonl(
        run_dir / _EXEC_LOG, lambda r: exec_row_step(r, calls_per_step) <= step, dest)
    for name in _STEP_JSONL:
        summary[name] = _split_jsonl(run_dir / name, lambda r: int(r["step"]) <= step, dest)

    moved = []
    for p in sorted((run_dir / "completions").glob("completions_*.parquet")):
        m = re.fullmatch(r"completions_(\d+)\.parquet", p.name)
        if m and int(m.group(1)) > step:
            _move(p, dest / "completions" / p.name)
            moved.append(f"completions/{p.name}")
    for p in sorted((run_dir / "snapshots").glob("step-*")):
        m = re.fullmatch(r"step-(\d+)", p.name)
        if m and int(m.group(1)) > step:
            _move(p, dest / "snapshots" / p.name)
            moved.append(f"snapshots/{p.name}")
    for p in sorted(run_dir.glob("checkpoint-*")):
        m = re.fullmatch(r"checkpoint-(\d+)", p.name)
        if m and int(m.group(1)) > step:
            _move(p, dest / p.name)
            moved.append(p.name)
    summary["moved"] = moved
    summary["tensorboard_events"] = _filter_tensorboard(run_dir / "tb", step, dest)

    if dest.exists():  # only when something was actually discarded
        (dest / "discard_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def prepare_resume(checkpoint: str | Path, config_path: str | Path, *,
                   calls_per_step: float) -> tuple[Path, int]:
    """Validate a resume, clean the run folder, record it. Returns (run_dir, step).

    calls_per_step: reward calls per optimizer step
    (tasks_per_update * num_generations / generation_batch_size).
    """
    checkpoint = Path(checkpoint).resolve()
    if not checkpoint.is_dir():
        raise FileNotFoundError(checkpoint)
    run_dir = checkpoint.parent
    step = checkpoint_step(checkpoint)
    launched = run_dir / "run_config.yaml"
    if not launched.exists():
        raise ValueError(f"{run_dir} has no run_config.yaml: not a run folder")
    if Path(config_path).read_bytes() != launched.read_bytes():
        raise ValueError(f"{config_path} differs from {launched}: a resume must use the "
                         "exact config the run was launched with (or start a new run)")

    summary = discard_after(run_dir, step, calls_per_step=calls_per_step)

    meta_path = run_dir / META_FILE
    meta = json.loads(meta_path.read_text())
    meta.setdefault("resumes", []).append({
        "at": utc_now_iso(),
        "from_checkpoint": checkpoint.name,
        "step": step,
        "previous_status": meta.get("status"),
        "command": sys.argv,
        "git_commit": git_commit(),
        "git_dirty": git_dirty(),
        "discarded": summary,
    })
    meta.update(status="running", ended_at=None)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    return run_dir, step
