"""Thinking-format split (models/thinking_format.py) and its use in the reward.

The Gemma 4 cases are the reason the module exists: its markers are special
tokens, so a normal decode deletes them and the reward must re-decode the ids.
"""

import pytest

from rlforge.models.thinking_format import GEMMA4, QWEN, format_for_model
from rlforge.train.reward import VerifierReward


def test_qwen_split_unchanged():
    assert QWEN.split("reason</think>\n\nanswer") == ("reason", "\n\nanswer", True)
    # The prompt opens Qwen's thinking, so no "</think>" = cut off.
    assert QWEN.split("only reasoning") == ("only reasoning", "", False)
    # Split at the FIRST end tag, as before.
    assert QWEN.split("a</think>b</think>c")[1] == "b</think>c"


def test_gemma_split():
    raw = "<|channel>thought\nplan<channel|>```python\nprint(1)\n```<turn|>"
    reasoning, answer, closed = GEMMA4.split(raw)
    assert closed and reasoning == "<|channel>thought\nplan"
    assert answer == "```python\nprint(1)\n```"  # trailing <turn|> stripped
    # Opened a thought block but never closed it: cut off, no answer.
    assert GEMMA4.split("<|channel>thought\nlong") == ("<|channel>thought\nlong", "", False)
    # No thought block at all: the whole completion is the answer.
    assert GEMMA4.split("```python\nx=1\n```<turn|>") == ("", "```python\nx=1\n```", True)


def test_gemma_clean_keeps_ordinary_code():
    code = "if a<b and c>d: print('<|x', a|b)"
    assert GEMMA4.clean(code) == code


def test_format_for_model():
    assert format_for_model("google/gemma-4-E2B-it") is GEMMA4
    assert format_for_model("/home/x/merged/grpo-gemma4-run__ckpt") is GEMMA4
    assert format_for_model("Qwen/Qwen3.5-4B") is QWEN
    with pytest.raises(ValueError):
        format_for_model("meta-llama/Llama-3")


class _FakeTok:
    """Maps ids to strings; decode keeps special tokens only when asked."""
    vocab = {0: "<|channel>", 1: "thought\nplan", 2: "<channel|>", 3: "ANSWER", 4: "<turn|>"}
    special = {0, 2, 4}

    def decode(self, ids, skip_special_tokens=False):
        return "".join(self.vocab[i] for i in ids
                       if not (skip_special_tokens and i in self.special))


def test_reward_redecodes_ids_for_special_markers(monkeypatch):
    seen = []
    r = VerifierReward({}, thinking=True, thinking_format=GEMMA4, tokenizer=_FakeTok())
    # Capture what would be graded instead of running the sandbox.
    monkeypatch.setattr(r, "_score_one", lambda tid, c: seen.append(c) or {
        "correctness": 0.0, "code_chars": 0, "failure_type": "x"})
    monkeypatch.setattr(r, "_record_batch_stats", lambda *a: None)
    monkeypatch.setattr(r, "_append_execution_log", lambda *a: None)
    # TRL's text (markers already deleted) is ignored; ids are re-decoded.
    r(completions=["thought\nplanANSWER"], completion_ids=[[0, 1, 2, 3, 4]], task_id=["t"])
    assert seen == ["<|channel>thought\nplan<channel|>ANSWER<turn|>"]
    assert GEMMA4.split(seen[0])[1] == "ANSWER"


def test_reward_needs_tokenizer_and_ids_for_special_markers():
    with pytest.raises(ValueError):
        VerifierReward({}, thinking=True, thinking_format=GEMMA4)
    r = VerifierReward({}, thinking=True, thinking_format=GEMMA4, tokenizer=_FakeTok())
    with pytest.raises(ValueError):
        r(completions=["x"], task_id=["t"])  # no completion_ids


# --- Plain-text thinking for base checkpoints (Gemma 4 E2B base, 2026-12-09) ---

def test_plain_think_prompt_opens_reasoning():
    from rlforge.models.thinking_format import PLAIN_THINK_TEMPLATE, plain_think_prompt
    p = plain_think_prompt("Read N and print N+1.")
    # The prompt opens the reasoning, as Qwen's template does: the completion
    # starts inside <think>, so the split needs only the closing tag.
    assert p.endswith("Assistant: <think>\n")
    assert "User: Read N and print N+1.\n" in p
    assert "{problem}" in PLAIN_THINK_TEMPLATE and "{problem}" not in p


def test_plain_think_split():
    from rlforge.models.thinking_format import PLAIN_THINK
    assert not PLAIN_THINK.special_markers  # plain text: a normal decode keeps them
    done = "plan it\n</think>\n```python\nprint(1)\n```"
    assert PLAIN_THINK.split(done) == ("plan it\n", "\n```python\nprint(1)\n```", True)
    # No closing tag = cut off while thinking = no answer (reward 0).
    assert PLAIN_THINK.split("still thinking") == ("still thinking", "", False)


def test_plain_think_stop_is_next_user_turn():
    from rlforge.models.thinking_format import PLAIN_THINK_STOP
    assert PLAIN_THINK_STOP == ["\nUser:"]


def test_no_tags_grades_last_python_block():
    from rlforge.models.thinking_format import NO_TAGS, no_tags_prompt
    raw = "draft:\n```python\nprint(0)\n```\nbetter:\n```python\nprint(1)\n```\n"
    reasoning, answer, closed = NO_TAGS.split(raw)
    assert closed and answer == "```python\nprint(1)\n```\n" and "print(0)" in reasoning
    # No python block: the whole text goes to the grader (which then fails it).
    assert NO_TAGS.split("no code here") == ("", "no code here", True)
    assert no_tags_prompt("P").endswith("Problem:\nP\n\nSolution:\n")
