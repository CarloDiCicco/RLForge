"""Recover a run's exact LoRA starting weights from its step-5 snapshot and save them as an adapter.
Usage: recover_run_init.py <run dir> <out dir> [max_move]
Draw order (PEFT 0.20, LoraLayer.update_layer, on CPU): for each target module in
model.named_modules() order: nn.Linear(in, r) init, nn.Linear(r, out) init, then
kaiming_uniform_(lora_A). B is then set to zeros. PEFT then moves the adapter to the
base layer's dtype (bf16) and casts it back to float32, so the training start is bf16-rounded.
"""
import json, os, shutil, sys, time
import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file
sys.path.insert(0, os.path.dirname(__file__))
from mt19937_torch import kaiming_bound, uniform_f32
from recover_lora_init import recover_window, regenerate

run, out = sys.argv[1], sys.argv[2]
max_move = float(sys.argv[3]) if len(sys.argv) > 3 else 1.6e-4  # bf16 rounding (<=6.1e-5) + Adam steps 3-5 (<=4.13e-5), with margin
import torch
snap = os.path.join(run, "snapshots/step-0005")
f = safe_open(os.path.join(snap, "adapter_model.safetensors"), "np")
keys = list(f.keys())
pre = "base_model.model.model.layers.{}.{}.lora_{}.weight"
order = [("self_attn.q_proj"), "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
         "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
mods = [(l, m) for l in range(42) for m in order]
assert {pre.format(l, m, ab) for l, m in mods for ab in "AB"} == set(keys), "unexpected module names"
A5 = {lm: f.get_tensor(pre.format(*lm, "A")) for lm in mods}
B5 = {lm: f.get_tensor(pre.format(*lm, "B")) for lm in mods}
t = time.time()
a0 = A5[mods[0]]; r, fin = a0.shape
win, E, free = recover_window(a0.ravel(), kaiming_bound(fin), max_move)
print(f"solved from {pre.format(*mods[0], 'A')}: {E} equations, {free} free bits, {time.time()-t:.0f}s")
# regenerate the whole stream, module after module
need = 0
for i, lm in enumerate(mods):
    rr, fi = A5[lm].shape; fo = B5[lm].shape[0]
    need += (0 if i == 0 else rr * fi + fo * rr) + rr * fi
z = regenerate(win, need)
pos, A0, worst = 0, {}, 0.0
for i, lm in enumerate(mods):
    rr, fi = A5[lm].shape; fo = B5[lm].shape[0]
    if i > 0:
        pos += rr * fi + fo * rr        # this module's nn.Linear(in, r) and nn.Linear(r, out) draws
    b = kaiming_bound(fi)
    A0[lm] = torch.from_numpy(uniform_f32(z[pos:pos + rr * fi], -b, b)).bfloat16().float().numpy().reshape(rr, fi)
    pos += rr * fi
    d = float(np.abs(A0[lm].astype(np.float64) - A5[lm]).max())
    worst = max(worst, d)
    if d > 4.2e-5:
        print("MISMATCH", lm, d); sys.exit(1)
print(f"all {len(mods)} modules regenerated; largest |start - step 5| = {worst:.3g} (bound from Adam: 4.13e-5)")
os.makedirs(out, exist_ok=True)
tensors = {}
for lm in mods:
    tensors[pre.format(*lm, "A")] = A0[lm]
    tensors[pre.format(*lm, "B")] = np.zeros_like(B5[lm])
save_file(tensors, os.path.join(out, "adapter_model.safetensors"))
shutil.copy(os.path.join(snap, "adapter_config.json"), out)
np.save(os.path.join(out, "mt_window_before_module0_A.npy"), win)
json.dump({"source": snap, "method": "MT19937 state recovered from step-5 lora_A (scripts/recover_lora_init.py)",
           "equations": E, "free_bits": free, "max_abs_diff_to_step5": worst}, open(os.path.join(out, "recovery.json"), "w"), indent=1)
print("saved", out)
