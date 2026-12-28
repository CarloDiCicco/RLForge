"""
train/chunked_logps.py
──────────────────────
GRPOTrainer whose per-token log-probabilities are computed in slices along the
answer, so the full logits tensor is never built.

Why: TRL computes log-probs by running the model to logits for the WHOLE
sequence, (batch, length, vocabulary), then taking a log-softmax. Qwen3.5 has a
248,320-token vocabulary, so one 32k-token thinking answer gives 32,768 x 248,320
logits: ~15 GB in bf16 and ~30 GB in float32 after the division by temperature
and the softmax. The thinking smoke test (2026-10-15) ran out of memory exactly
there ("Tried to allocate 30.31 GiB"), in the no-grad pass TRL makes before each
update to correct for vLLM's sampling probabilities. The Liger fused loss
(`use_liger_kernel`) only covers the loss itself, not this pass.

Here the model runs once to its last hidden state (length x 2560, small), and the
output layer + log-softmax are applied `chunk` positions at a time. The result is
identical (same operations, in pieces); peak memory for the logits drops from
length x vocabulary to chunk x vocabulary. Under autograd each slice is
recomputed in the backward pass (torch checkpoint), so the saving also holds
when gradients are needed.

Final logit soft-cap (Gemma 4: logits = 30 * tanh(logits / 30)) is applied here
exactly as the model's own forward does, before the temperature; without it the
log-probs would not match the policy vLLM samples from.

Only the plain text path is replaced. Images, MoE auxiliary losses and the
differentiable entropy bonus fall back to TRL's original implementation.

Trailing-padding trim (optional, `trim_trailing_padding`)
─────────────────────────────────────────────────────────
TRL pads all answers of a step to the longest one (right padding; 32,768 tokens
as soon as one answer is cut off) and runs the model on the padded width, both
in the no-grad log-prob pass and in the training pass. With one answer per
micro-batch, a 15k-token answer then costs a 34k-token forward and backward.
Measured on Qwen3.5-4B (2026-11-21): 39.6 s per answer at 34k vs 21.7 s at 20k.

The trim removes the trailing positions that are padding in EVERY row of the
micro-batch before the forward pass, then pads the hidden states back to the
original width with zeros, so every tensor downstream keeps its shape.
Why the result is the same:
- the model is causal: the output at a position depends only on that position
  and earlier ones (attention mask, causal convolution, left-to-right linear
  attention), so removing later positions cannot change it;
- the removed positions are padding; their values are masked out of the loss,
  of the importance-sampling ratio and of every logged metric. The zeros put
  back give finite values there (logits 0), so a masked product stays 0.
Same math, not the same bits: GPU kernels round differently for a different
sequence length. Checked on Qwen3.5-4B with real answers (2026-11-21,
scripts/verify_trim_padding.py): the trim moves log-probs and per-answer
gradients exactly as much as TRL itself moves them when the same answer sits in
a step padded to another width (bf16, 899-token answer: mean log-prob change
6.6e-3 trimmed vs 7.0e-3 for TRL at width 8192 instead of 32768; float32: 8.7e-5
vs 8.4e-5 for +128 padding). In a run the padded width changes every step (it
follows the longest answer), so this variation is already there.
Left padding of the prompts is not touched.
Both passes go through `_get_last_hidden_state` (the no-grad pass via the
slicing below, the training pass via TRL's Liger loss), so one override
covers both. This is the per-answer form of "remove padding" used by RL
frameworks such as verl (`use_remove_padding`), without packing.

Top-p renormalization (optional, `renormalize_top_p`)
─────────────────────────────────────────────────────
vLLM samples from the smallest set of most likely tokens holding `top_p` of the
probability, rescaled to sum to 1. TRL 1.13.0 computes log-probs over the WHOLE
vocabulary, so the policy it trains is not the policy that wrote the answers. With
the option on, the kept set is recomputed here from the trainer's own logits with
the same rule, and the log-prob of the written token is normalized over that set
(plus the written token, if rounding put it just outside). This is the "support
renormalization" of arXiv 2610.34044, Appendix C. It covers both passes, so the
loss and TRL's vLLM importance ratio use the same definition. The logged entropy
stays the full-vocabulary one, comparable with runs made without the option.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from trl import GRPOTrainer
from trl.trainer.utils import entropy_from_logits, selective_log_softmax


def trailing_padding(attention_mask: torch.Tensor, logits_to_keep: int) -> int:
    """Number of trailing positions that are padding in every row.

    attention_mask: (B, L), 1 = real token, 0 = padding (prompt + completion).
    Capped at logits_to_keep - 1 so at least one completion position is kept:
    TRL asks the model for `logits_to_keep + 1` positions, and 0 would mean
    "keep all" to transformers.
    """
    real = attention_mask.bool().any(dim=0).nonzero()  # positions real in some row
    last = int(real[-1]) if real.numel() else -1
    n = attention_mask.size(1) - (last + 1)
    return max(0, min(n, logits_to_keep - 1))


@torch.no_grad()
def top_p_support(logits: torch.Tensor, ids: torch.Tensor, top_p: float,
                  rows: int = 256, real: torch.Tensor | None = None,
                  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Tokens top-p sampling could have drawn, at every position.

    logits: (..., V) after temperature; ids: (...) the written tokens.
    Returns (keep, outside): keep (..., V) is True for the smallest set of most
    likely tokens whose probability sums to at least top_p (vLLM's rule), always
    including the written token; outside (...) is True where the written token was
    less likely than every token of that set and had to be added.
    Ties (common: the logits are bf16) are resolved in favour of the written token,
    without changing the size of the set.

    real (...) is True for written tokens, False for padding. A block of `rows`
    positions that is all padding is skipped (keeps the whole vocabulary): its values
    are masked out of the loss and of every metric. Blocks with a written token run
    exactly as without `real`, so the results on written tokens are the same bits.
    Without this, sorting padding took most of the time: TRL pads every answer to the
    longest of the step (first launch of run 3, 2026-12-27).
    """
    vocab = logits.size(-1)
    flat, flat_ids = logits.reshape(-1, vocab), ids.reshape(-1)
    keep = torch.zeros_like(flat, dtype=torch.bool)
    outside = torch.zeros_like(flat_ids, dtype=torch.bool)
    flat_real = None if real is None else real.reshape(-1)
    for s in range(0, flat.size(0), rows):  # sorting needs ~3x the slice's memory
        if flat_real is not None and not flat_real[s:s + rows].any():
            keep[s:s + rows] = True
            continue
        values, order = flat[s:s + rows].float().sort(dim=-1, descending=True)
        probs = values.softmax(dim=-1)
        # Keep a token while the mass BEFORE it is still below top_p.
        kept = (probs.cumsum(dim=-1) - probs) < top_p
        kept[:, 0] = True
        k = keep[s:s + rows].scatter_(1, order, kept)
        y = flat_ids[s:s + rows, None]
        last = kept.sum(dim=-1, keepdim=True) - 1
        lowest, y_value = values.gather(1, last), flat[s:s + rows].float().gather(1, y)
        missing = ~k.gather(1, y)
        tied = missing & (y_value == lowest)
        last_token = order.gather(1, last)
        k.scatter_(1, last_token, k.gather(1, last_token) & ~tied)
        k.scatter_(1, y, True)
        outside[s:s + rows] = (missing & ~tied).squeeze(1)
    return keep.view_as(logits), outside.view_as(ids)


class ChunkedLogpsGRPOTrainer(GRPOTrainer):
    """GRPOTrainer with sliced log-prob computation (see module docstring)."""

    def __init__(self, *args, logits_chunk_size: int = 2048,
                 trim_trailing_padding: bool = False,
                 renormalize_top_p: float | None = None, **kwargs) -> None:
        if logits_chunk_size < 1:
            raise ValueError(f"logits_chunk_size must be >= 1, got {logits_chunk_size}")
        self.logits_chunk_size = logits_chunk_size
        if renormalize_top_p is not None and not 0.0 < renormalize_top_p < 1.0:
            raise ValueError(f"renormalize_top_p must be in (0, 1), got {renormalize_top_p}")
        self.trim_trailing_padding = trim_trailing_padding
        self.renormalize_top_p = renormalize_top_p
        super().__init__(*args, **kwargs)

    def _get_last_hidden_state(self, unwrapped_model, input_ids, attention_mask,
                               logits_to_keep, *multimodal, **multimodal_kw):
        """TRL's method, run on the micro-batch without its trailing padding.

        Returns the same shape as TRL's, (B, logits_to_keep, H): the trimmed
        positions come back as zeros (see the module docstring for why that is
        safe). Image inputs are left to TRL unchanged.
        """
        has_images = any(v is not None for v in (*multimodal, *multimodal_kw.values()))
        if not getattr(self, "trim_trailing_padding", False) or has_images:
            return super()._get_last_hidden_state(
                unwrapped_model, input_ids, attention_mask, logits_to_keep,
                *multimodal, **multimodal_kw)

        n_trim = trailing_padding(attention_mask, logits_to_keep)
        if torch.is_grad_enabled():
            # One value per training micro-batch: share of positions skipped.
            metrics = getattr(self, "_metrics", None)
            if metrics is not None:
                metrics["train"]["padding/trimmed_frac"].append(n_trim / input_ids.size(1))
        if n_trim == 0:
            return super()._get_last_hidden_state(
                unwrapped_model, input_ids, attention_mask, logits_to_keep)

        width = input_ids.size(1) - n_trim
        hidden = super()._get_last_hidden_state(
            unwrapped_model, input_ids[:, :width], attention_mask[:, :width],
            logits_to_keep - n_trim)
        # (B, logits_to_keep - n_trim, H) -> (B, logits_to_keep, H), zeros at the end.
        return F.pad(hidden, (0, 0, 0, n_trim))

    def _get_per_token_logps_and_entropies(
        self,
        model,
        input_ids,
        attention_mask,
        logits_to_keep,
        batch_size=None,
        compute_entropy=False,
        compute_aux_loss=False,
        **multimodal,
    ):
        needs_original = (
            any(v is not None for v in multimodal.values())
            or compute_aux_loss
            or (compute_entropy and getattr(self, "_entropy_bonus_enabled", False))
        )
        top_p = getattr(self, "renormalize_top_p", None)
        if needs_original and top_p is not None:
            # TRL's own path would silently go back to the whole vocabulary.
            raise ValueError("renormalize_top_p is only implemented in the sliced text path")
        if needs_original:
            return super()._get_per_token_logps_and_entropies(
                model, input_ids, attention_mask, logits_to_keep, batch_size=batch_size,
                compute_entropy=compute_entropy, compute_aux_loss=compute_aux_loss, **multimodal,
            )

        # Entropy for LOGGING. With the Liger loss TRL's loss path returns before it
        # computes entropy, so no "entropy" curve is logged (run #2). The no-grad
        # pass TRL makes before each update (old log-probs) already builds each
        # slice's logits, so entropy is computed there at no extra memory and
        # logged under the same name TRL uses.
        log_entropy = not torch.is_grad_enabled() and not compute_entropy
        if log_entropy:
            compute_entropy = True

        unwrapped = self.accelerator.unwrap_model(model)
        lm_head = unwrapped.get_output_embeddings()
        temperature = self.temperature
        # Gemma's soft-cap lives in the text config (None for Qwen).
        softcap = getattr(unwrapped.config.get_text_config(), "final_logit_softcapping", None)

        def head_logits(h: torch.Tensor) -> torch.Tensor:
            logits = lm_head(h)
            if softcap:
                logits = torch.tanh(logits / softcap) * softcap
            return logits / temperature
        batch_size = batch_size or input_ids.size(0)
        all_logps, all_entropies, all_outside = [], [], []

        def slice_logps(h: torch.Tensor, ids: torch.Tensor,
                        real: torch.Tensor) -> torch.Tensor:
            # Same three operations as TRL, on `chunk` positions only.
            logits = head_logits(h)
            if top_p is not None:
                # The set is a constant for the gradient; dropped tokens get none.
                keep, outside = top_p_support(logits, ids, top_p, real=real)
                if not torch.is_grad_enabled():
                    outside_parts.append(outside)
                logits = logits.masked_fill(~keep, float("-inf"))
            return selective_log_softmax(logits, ids)

        for start in range(0, input_ids.size(0), batch_size):
            end = min(start + batch_size, input_ids.size(0))
            ids_b = input_ids[start:end]
            # (B, logits_to_keep, H): hidden states that predict the completion tokens
            hidden = self._get_last_hidden_state(
                model, ids_b, attention_mask[start:end], logits_to_keep
            )
            completion_ids = ids_b[:, -logits_to_keep:]
            completion_mask = attention_mask[start:end, -logits_to_keep:].bool()
            logps_parts, ent_parts, outside_parts = [], [], []
            for c in range(0, logits_to_keep, self.logits_chunk_size):
                h = hidden[:, c:c + self.logits_chunk_size]
                ids = completion_ids[:, c:c + self.logits_chunk_size]
                real = completion_mask[:, c:c + self.logits_chunk_size]
                if torch.is_grad_enabled():
                    # Recompute this slice's logits in backward instead of keeping them.
                    logps_parts.append(checkpoint(slice_logps, h, ids, real, use_reentrant=False))
                else:
                    logps_parts.append(slice_logps(h, ids, real))
                if compute_entropy:
                    with torch.no_grad():  # logging / masking only (bonus case handled above)
                        ent_parts.append(entropy_from_logits(head_logits(h)))
            all_logps.append(torch.cat(logps_parts, dim=1))
            if outside_parts:
                all_outside.append(torch.cat(outside_parts, dim=1))
            if compute_entropy:
                all_entropies.append(torch.cat(ent_parts, dim=1))

        logps = torch.cat(all_logps, dim=0)
        entropies = torch.cat(all_entropies, dim=0) if compute_entropy else None
        if log_entropy:
            # Mean over completion tokens only (padding masked out), like TRL.
            mask = attention_mask[:, -logits_to_keep:].bool()
            metrics = getattr(self, "_metrics", None)
            if metrics is not None and mask.any():
                metrics["train"]["entropy"].append(entropies[mask].float().mean().item())
                if all_outside:
                    # Expected ~0 (rounding only). Large = our set is not vLLM's set.
                    metrics["train"]["top_p/written_token_outside_frac"].append(
                        torch.cat(all_outside, dim=0)[mask].float().mean().item())
            entropies = None  # the caller did not ask for them
        return logps, entropies, None
