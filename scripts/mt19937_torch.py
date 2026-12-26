"""Exact copy of PyTorch's CPU random generator (MT19937) and of how it turns
32-bit outputs into float32 uniform values (low 24 bits / 2**24, computed in
double, x*(to-from)+from, cast to float32). Used to recover LoRA starting weights.
"""
import math
import numpy as np

N, M = 624, 397
MATRIX_A, UPPER, LOWER = np.uint32(0x9908B0DF), np.uint32(0x80000000), np.uint32(0x7FFFFFFF)


def init_genrand(seed: int) -> np.ndarray:
    s = np.zeros(N, dtype=np.uint64)
    s[0] = seed & 0xFFFFFFFF
    for i in range(1, N):
        s[i] = (1812433253 * (int(s[i - 1]) ^ (int(s[i - 1]) >> 30)) + i) & 0xFFFFFFFF
    return s.astype(np.uint32)


def extend(words: np.ndarray, n_more: int) -> np.ndarray:
    """Untempered stream: words[-624:] are the last 624 words; append n_more by the recurrence
    x[i] = x[i-227] ^ (y >> 1) ^ (y & 1) * MATRIX_A, y = upper(x[i-624]) | lower(x[i-623])."""
    out = np.empty(len(words) + n_more, dtype=np.uint32)
    out[: len(words)] = words
    i = len(words)
    end = len(out)
    while i < end:
        k = min(227, end - i)  # x[i..i+k) depends only on words at least 227 back
        y = (out[i - 624 : i - 624 + k] & UPPER) | (out[i - 623 : i - 623 + k] & LOWER)
        out[i : i + k] = out[i - 227 : i - 227 + k] ^ (y >> np.uint32(1)) ^ ((y & np.uint32(1)) * MATRIX_A)
        i += k
    return out


def temper(x: np.ndarray) -> np.ndarray:
    y = x ^ (x >> np.uint32(11))
    y ^= (y << np.uint32(7)) & np.uint32(0x9D2C5680)
    y ^= (y << np.uint32(15)) & np.uint32(0xEFC60000)
    return y ^ (y >> np.uint32(18))


def uniform_f32(z: np.ndarray, frm: float, to: float) -> np.ndarray:
    frm32, to32 = np.float32(frm), np.float32(to)
    x = (z & np.uint32(0xFFFFFF)).astype(np.float64) * (1.0 / (1 << 24))
    return (x * (np.float64(to32) - np.float64(frm32)) + np.float64(frm32)).astype(np.float32)


def kaiming_bound(fan_in: int) -> float:  # nn.init.kaiming_uniform_(w, a=sqrt(5))
    gain = math.sqrt(2.0 / (1 + 5))
    return math.sqrt(3.0) * gain / math.sqrt(fan_in)


def stream_from_seed(seed: int, n: int) -> np.ndarray:
    """Tempered outputs 0..n-1 after torch.manual_seed(seed) (first twist happens on first draw)."""
    s = init_genrand(seed)
    return temper(extend(s, n)[N:])
