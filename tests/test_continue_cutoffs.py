"""CPU tests for scripts/continue_cutoffs_vllm.py (no vLLM, no GPU)."""

import importlib.util
import json
from pathlib import Path

import pytest

_path = Path(__file__).resolve().parents[1] / "scripts" / "continue_cutoffs_vllm.py"
_spec = importlib.util.spec_from_file_location("continue_cutoffs_vllm", _path)
cc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cc)


def rec(task="t1", rnd=0, tokens=100, cut=False, passed=False, text="thinking", **extra):
    return {"round": rnd, "task_id": task, "completion_tokens": tokens, "hit_token_cap": cut,
            "closed_thinking": False, "answer_tokens": 0, "repeated": 0.0, "passed": passed,
            "failure_type": "pass" if passed else "no_answer", "text": text, **extra}


def meta(n_tasks=1, rounds=1, cap=100, presence=0.0, repetition=1.0):
    return {"n_tasks": n_tasks, "args": {"rounds": rounds, "max_new_tokens": cap},
            "sampling": {"presence_penalty": presence, "repetition_penalty": repetition}}


def cont(ids, reason="stop", text=" more</think>code"):
    return {"new_text": text, "new_token_ids": ids, "finish_reason": reason, "retokenized_diff": 0}


def test_check_source_accepts_a_complete_run():
    cc.check_source([rec(cut=True), rec("t2", tokens=40)], meta(n_tasks=2))


@pytest.mark.parametrize("records, m", [
    ([rec()], meta(n_tasks=2)),                    # an answer is missing
    ([rec(), rec()], meta(n_tasks=2)),             # the same answer twice
    ([rec()], meta(presence=1.5)),                 # penalties are not continued exactly
    ([rec()], meta(repetition=1.1)),
    ([rec(tokens=99, cut=True)], meta(cap=100)),   # cut off, but not at the cap
])
def test_check_source_refuses(records, m):
    with pytest.raises(ValueError):
        cc.check_source(records, m)


def test_extend_record_joins_text_and_counts_original_tokens():
    src = rec(tokens=100, cut=True, text="abc")
    out = cc.extend_record(src, cont([1, 2, 3]))
    assert out["text"] == "abc more</think>code"
    assert out["completion_tokens"] == 103
    assert out["closed_thinking"] and out["continued"] and not out["hit_token_cap"]
    assert src["text"] == "abc" and src["hit_token_cap"]  # the source record is unchanged


def test_extend_record_finds_think_tag_split_at_the_cut():
    out = cc.extend_record(rec(cut=True, text="abc</thi"), cont([1], text="nk>code"))
    assert out["closed_thinking"]


def test_extend_record_still_cut_off():
    out = cc.extend_record(rec(cut=True), cont([1, 2], reason="length", text=" more"))
    assert out["hit_token_cap"] and not out["closed_thinking"]


def test_load_jsonl_drops_only_an_unfinished_last_line(tmp_path):
    p = tmp_path / "a.jsonl"
    p.write_text(json.dumps({"a": 1}) + "\n" + '{"a": 2, "b')
    assert cc.load_jsonl(p) == [{"a": 1}]
    p.write_text('{"a": 2, "b\n' + json.dumps({"a": 1}) + "\n")
    with pytest.raises(json.JSONDecodeError):
        cc.load_jsonl(p)
    p.write_text(json.dumps({"a": 1}) + "\n" + '{"a": 2, "b\n')  # complete but broken line
    with pytest.raises(json.JSONDecodeError):
        cc.load_jsonl(p)


def test_load_jsonl_keeps_unicode_line_separators_inside_strings(tmp_path):
    p = tmp_path / "a.jsonl"
    p.write_text(json.dumps({"t": "x y"}, ensure_ascii=False) + "\n")
    assert cc.load_jsonl(p) == [{"t": "x y"}]


def test_summarize_keeps_finished_answers_and_counts_continued_ones():
    source = [rec("a", tokens=5000, passed=True), rec("b", tokens=32768, cut=True),
              rec("c", tokens=32768, cut=True), rec("d", tokens=32768, cut=True)]
    new = [{**source[0], "continued": False},
           {**source[1], "continued": True, "hit_token_cap": False, "passed": True,
            "completion_tokens": 40000},
           {**source[2], "continued": True, "hit_token_cap": False, "completion_tokens": 60000,
            "failure_type": "assertion"},
           {**source[3], "continued": True, "completion_tokens": 81920}]
    s = cc.summarize(new, source, 81920)
    assert (s["pass_rate_source"], s["pass_rate"]) == (0.25, 0.5)
    assert (s["cut_off_source"], s["cut_off"]) == (0.75, 0.25)
    assert (s["continued"], s["continued_finished"], s["continued_passed"]) == (3, 2, 1)
    assert s["continued_still_cut_off"] == 1
    assert s["continued_failures"] == {"assertion": 1, "no_answer": 1}
    by_cap = {c["cap"]: c for c in s["curve"]}
    assert by_cap[32768]["pass_rate"] == 0.25  # the 32k point must equal the source run
    assert by_cap[40960]["pass_rate"] == 0.5
    assert by_cap[81920]["finished"] == 0.75
