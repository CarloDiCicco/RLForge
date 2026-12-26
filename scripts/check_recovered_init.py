"""Gold check: put the recovered generator state into torch, run the real PEFT
get_peft_model on the real base model (bf16, CPU, as TRL loads it), and compare
every lora_A / lora_B with the recovered adapter file, bit for bit.
Usage: check_recovered_init.py <recovered dir> <model path>
"""
import json, os, sys
import numpy as np, torch
from safetensors import safe_open
sys.path.insert(0, os.path.dirname(__file__))
from mt19937_torch import extend, MATRIX_A, UPPER, LOWER
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM

rec, model_path = sys.argv[1], sys.argv[2]
win = np.load(os.path.join(rec, "mt_window_before_module0_A.npy"))
cfg = json.load(open(os.path.join(rec, "adapter_config.json")))
# words x[0..623] = the first 624 draws of module 0's lora_A re-init
x = [int(v) for v in extend(win, 624)[624:]]
back = 65536 + 65536            # module 0's nn.Linear(2048, 32) and nn.Linear(32, 2048) draws
known = {i: x[i] for i in range(624)}
def y_of(n):                     # y_n = upper(x_n) | lower(x_{n+1}), from x_{n+624} ^ x_{n+397}
    t = known[n + 624] ^ known[n + 397]
    if t >> 31:
        return (((t ^ int(MATRIX_A)) << 1) | 1) & 0xFFFFFFFF
    return (t << 1) & 0xFFFFFFFF
for n in range(-1, -(back + 624) - 1, -1):
    known[n] = (y_of(n) & 0x80000000) | (y_of(n - 1) & 0x7FFFFFFF)
block = np.array([known[n] for n in range(-back - 624, -back)], dtype=np.uint64)
# torch CPU state: the_initial_seed u64, left i32, seeded i32, next u64, state[624] u64, ...
torch.manual_seed(0)
st = bytearray(torch.get_rng_state().numpy().tobytes())
import struct
struct.pack_into("<iiQ", st, 8, 1, 1, 0)            # left=1 -> next draw twists the block
st[24:24 + 624 * 8] = block.tobytes()
torch.set_rng_state(torch.tensor(np.frombuffer(bytes(st), dtype=np.uint8)))
model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16)
torch.set_rng_state(torch.tensor(np.frombuffer(bytes(st), dtype=np.uint8)))  # in case loading drew numbers
pm = get_peft_model(model, LoraConfig(r=cfg["r"], lora_alpha=cfg["lora_alpha"], lora_dropout=cfg["lora_dropout"],
                                      target_modules=cfg["target_modules"], task_type="CAUSAL_LM"))
f = safe_open(os.path.join(rec, "adapter_model.safetensors"), "pt")
sd = {k.replace(".default", ""): v for k, v in pm.state_dict().items() if "lora_" in k}
n_eq = n = 0
for k in f.keys():
    a = sd[k]; b = f.get_tensor(k)
    n += 1; n_eq += int(a.dtype == b.dtype and torch.equal(a, b))
print(f"PEFT-created vs recovered file: {n_eq} of {n} tensors bit-identical; dtype {next(iter(sd.values())).dtype}")
