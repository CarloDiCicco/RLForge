"""Find the torch seed behind a recovered generator state, then reproduce the LoRA
start with torch's OWN generator (no reimplementation involved).

Rewinds the MT19937 stream from the recovered state until the 624 words match the
pattern torch.manual_seed writes (init_genrand). MT19937 only uses the low 32 bits
of a seed, so that is what can be recovered.
Usage: find_torch_seed.py <recovered dir> [max draws to rewind]
"""
import json, math, os, sys
import numpy as np
import torch
from safetensors import safe_open
sys.path.insert(0, os.path.dirname(__file__))
from mt19937_torch import MATRIX_A, UPPER, LOWER, extend, init_genrand

MULT = 1812433253


def inv_twist(t):  # t = (y >> 1) ^ (y & 1) * MATRIX_A  ->  y
    top = t >> np.uint32(31)
    return ((t ^ (top * MATRIX_A)) << np.uint32(1)) | top


def rewind(block624: np.ndarray, n_back: int) -> np.ndarray:
    """block624 = untempered words at stream positions 0..623. Returns buf with
    buf[j] = word at position j - n_back."""
    buf = np.zeros(n_back + 624, dtype=np.uint32)
    buf[n_back:] = block624
    cur = n_back
    while cur > 0:
        k = min(227, cur)
        n = np.arange(cur - k, cur)
        y_n = inv_twist(buf[n + 624] ^ buf[n + 397])
        y_prev = inv_twist(buf[n + 623] ^ buf[n + 396])
        buf[n] = (y_n & UPPER) | (y_prev & LOWER)
        cur -= k
    return buf


def find_seed(buf: np.ndarray):
    """Positions k where buf[k..k+623] is a torch.manual_seed state. buf[k] itself is not
    reliable (its low bits came from before the seeding), so test from buf[k+1] on."""
    a = buf[1:-1].astype(np.uint64)
    f2 = (np.uint64(MULT) * (a ^ (a >> np.uint64(30))) + np.uint64(2)) & np.uint64(0xFFFFFFFF)
    out = []
    for k in np.nonzero(f2 == buf[2:])[0]:
        if k + 624 > len(buf):
            continue
        s = buf[k:k + 624].astype(np.uint64)
        ok = all(int(s[i]) == (MULT * (int(s[i - 1]) ^ (int(s[i - 1]) >> 30)) + i) & 0xFFFFFFFF for i in range(2, 624))
        if ok:
            v = ((int(s[1]) - 1) * pow(MULT, -1, 2**32)) & 0xFFFFFFFF
            seed = v ^ (v >> 30)
            out.append((int(k), seed, (seed >> 31) == (int(s[0]) >> 31)))
    return out


if __name__ == "__main__":
    # self-test on a known seed: rewind from a later block must find it
    seed0, skip = 3141592653, 1_000_003
    st = extend(init_genrand(seed0), skip + 624)          # init block + skip draws + one block
    buf = rewind(st[624 + skip: 624 + skip + 624], skip + 624)
    hits = find_seed(buf)
    assert hits and hits[0][1] == seed0 and hits[0][0] == 0, hits
    print("self-test OK: seed", seed0, "found")

    rec = sys.argv[1]; n_back = int(sys.argv[2]) if len(sys.argv) > 2 else 50_000_000
    win = np.load(os.path.join(rec, "mt_window_before_module0_A.npy"))
    block = extend(win, 624)[624:]                       # positions 0..623 = module 0's lora_A draws
    buf = rewind(block, n_back)
    hits = find_seed(buf)
    print("seeding points found:", hits[:3])
    if not hits:
        sys.exit(f"no seeding point in the last {n_back:,} draws")
    k, seed, top_ok = hits[-1]
    first_out = k - n_back + 624                          # stream position of the first draw after seeding
    module0_start = -(65536 + 65536)                      # module 0's nn.Linear(2048,32) + nn.Linear(32,2048)
    n_before = module0_start - first_out
    print(f"seed (low 32 bits) {seed}, high bit consistent {top_ok}; draws before the LoRA: {n_before:,}")

    # reproduce with torch itself: seed, skip n_before draws, then PEFT's draws per module
    f = safe_open(os.path.join(rec, "adapter_model.safetensors"), "pt")
    pre = "base_model.model.model.layers.{}.{}.lora_{}.weight"
    mods = [(l, m) for l in range(42) for m in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
            "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")]
    torch.manual_seed(seed)
    if n_before:
        torch.rand(n_before)
    same = 0
    for lm in mods:
        a_file = f.get_tensor(pre.format(*lm, "A")); r, fin = a_file.shape; fout = f.get_tensor(pre.format(*lm, "B")).shape[0]
        torch.nn.Linear(fin, r, bias=False); torch.nn.Linear(r, fout, bias=False)
        a = torch.empty(r, fin); torch.nn.init.kaiming_uniform_(a, a=math.sqrt(5))
        same += int(torch.equal(a.bfloat16().float(), a_file))
    print(f"torch.manual_seed({seed}) + {n_before:,} draws + PEFT's draws: {same} of {len(mods)} lora_A bit-identical to the recovered start")
    json.dump({"torch_seed_low32": seed, "draws_before_lora": n_before, "modules_identical": same},
              open(os.path.join(rec, "seed.json"), "w"), indent=1)
