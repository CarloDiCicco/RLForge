"""Recover exact LoRA starting weights (lora_A) from a later snapshot.

Why it works: PEFT draws lora_A on the CPU with PyTorch's MT19937 generator
(kaiming_uniform_, low 24 bits of each 32-bit output). After a few small Adam
steps the weights have moved by at most `max_move`, so the top bits of every
24-bit draw are still known. MT19937 is linear over GF(2): those known bits give
linear equations on the 19,937-bit generator state, which Gaussian elimination
solves. The recovered state then regenerates the starting values bit for bit.
"""
import numpy as np
import torch

from mt19937_torch import extend, temper, uniform_f32, MATRIX_A

W = 312  # 19,968 unknown bits = 624 words x 32 bits, packed in 64-bit words


def _symbolic_stream(n_obs: int) -> np.ndarray:
    """sym[i, b] = which unknown bits XOR to bit b of untempered word i (window = first 624)."""
    n = 624 + n_obs
    sym = np.zeros((n, 32, W), dtype=np.uint64)
    for k in range(624):
        for b in range(32):
            v = 32 * k + b
            sym[k, b, v // 64] = np.uint64(1) << np.uint64(v % 64)
    ma = [(int(MATRIX_A) >> b) & 1 for b in range(32)]
    i = 624
    while i < n:
        k = min(227, n - i)
        y = np.concatenate([sym[i - 623 : i - 623 + k, :31], sym[i - 624 : i - 624 + k, 31:32]], axis=1)
        x = sym[i - 227 : i - 227 + k].copy()
        x[:, :31] ^= y[:, 1:]          # y >> 1
        for b in range(32):            # (y & 1) * MATRIX_A
            if ma[b]:
                x[:, b] ^= y[:, 0]
        sym[i : i + k] = x
        i += k
    return sym[624:]


def _symbolic_temper(x: np.ndarray) -> np.ndarray:
    y = x.copy()
    y[:, :21] ^= x[:, 11:]                                   # y ^= y >> 11
    for sh, mask in ((7, 0x9D2C5680), (15, 0xEFC60000)):     # y ^= (y << sh) & mask
        t = y.copy()
        for b in range(32):
            if (mask >> b) & 1 and b >= sh:
                y[:, b] ^= t[:, b - sh]
    t = y.copy()
    y[:, :14] ^= t[:, 18:]                                   # y ^= y >> 18
    return y


def recover_window(a_obs: np.ndarray, bound: float, max_move: float, n_obs: int = 6000, device: str = "cuda"):
    """a_obs: observed (moved) lora_A values in draw order. Returns (624 words before the first
    draw, number of equations, number of free unknowns)."""
    u = (a_obs[:n_obs].astype(np.float64) + bound) / (2 * bound)
    du = max_move / (2 * bound)
    zt = _symbolic_temper(_symbolic_stream(n_obs))
    rows, rhs = [], []
    for k in range(1, 9):
        lo, hi = np.floor((u - du) * 2**k), np.floor((u + du) * 2**k)
        ok = np.nonzero((lo == hi) & (lo >= 0) & (lo < 2**k))[0]
        rows.append(zt[ok, 24 - k])
        rhs.append((lo[ok].astype(np.int64) & 1).astype(np.uint64))
    A = np.concatenate(rows)
    b = np.concatenate(rhs)
    Mx = torch.from_numpy(np.concatenate([A, b[:, None]], axis=1).view(np.int64)).to(device)
    E = Mx.shape[0]
    r, pivots = 0, []
    for col in range(W * 64):
        w, s = col // 64, col % 64
        bits = (Mx[r:, w] >> s) & 1
        nz = torch.nonzero(bits)
        if nz.numel() == 0:
            continue
        p = r + int(nz[0])
        if p != r:
            Mx[[r, p]] = Mx[[p, r]]
        m = ((Mx[:, w] >> s) & 1).bool()
        m[r] = False
        Mx[m] ^= Mx[r]
        pivots.append((col, r))
        r += 1
        if r == E:
            break
    left = Mx[r:]
    if bool((left[:, :W] == 0).all(dim=1).logical_and(left[:, W] != 0).any()):
        raise ValueError("inconsistent equations: max_move too small or wrong model of the draws")
    sol = np.zeros(W * 64, dtype=np.uint8)
    rhs_col = (Mx[:, W].cpu().numpy() & 1)
    for col, row in pivots:
        sol[col] = rhs_col[row]
    words = np.zeros(624, dtype=np.uint64)
    for k in range(624):
        for bb in range(32):
            words[k] |= np.uint64(int(sol[32 * k + bb])) << np.uint64(bb)
    return words.astype(np.uint32), E, W * 64 - len(pivots)


def regenerate(window: np.ndarray, n: int) -> np.ndarray:
    """Tempered outputs after the window (output 0 = first draw of the observed tensor)."""
    return temper(extend(window, n)[624:])
