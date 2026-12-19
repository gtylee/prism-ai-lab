"""A trained, differentiable single-head associative-recall control.

Keys and queries have separate learned embeddings; values are one-hot.
This is NOT a language model or full transformer. It isolates one computation.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Batch:
    keys: np.ndarray
    values: np.ndarray
    query: np.ndarray
    target: np.ndarray


def sample(rng, n, slots, vocab=32):
    if not 2 <= slots <= vocab or n < 1:
        raise ValueError("require 2 <= slots <= vocab and n >= 1")
    keys = np.stack([rng.choice(vocab, slots, replace=False) for _ in range(n)])
    values = np.stack([rng.choice(vocab, slots, replace=False) for _ in range(n)])
    j = rng.integers(slots, size=n)
    return Batch(keys, values, keys[np.arange(n), j], j)


class Recall:
    def __init__(self, seed=0, vocab=32, width=16):
        self.vocab, self.width = vocab, width
        rng = np.random.default_rng(seed)
        self.q = rng.normal(0, .2, (vocab, width))
        self.k = rng.normal(0, .2, (vocab, width))

    def attention(self, b):
        z = np.einsum("bd,bsd->bs", self.q[b.query], self.k[b.keys]) / np.sqrt(self.width)
        z -= z.max(axis=1, keepdims=True)
        p = np.exp(z)
        return p / p.sum(axis=1, keepdims=True)

    def predict(self, b, *, attention=None):
        p = self.attention(b) if attention is None else attention
        return b.values[np.arange(len(b.query)), p.argmax(axis=1)]

    def step(self, b, lr=.8):
        p = self.attention(b)
        ix = np.arange(len(b.query))
        loss = -np.log(np.maximum(p[ix, b.target], 1e-300)).mean()
        dz = p.copy()
        dz[ix, b.target] -= 1
        dz /= len(b.query) * np.sqrt(self.width)
        dq, dk = np.zeros_like(self.q), np.zeros_like(self.k)
        np.add.at(dq, b.query, np.einsum("bs,bsd->bd", dz, self.k[b.keys]))
        np.add.at(dk, b.keys, dz[..., None] * self.q[b.query, None, :])
        self.q -= lr * dq
        self.k -= lr * dk
        return float(loss)

    def evaluate(self, b):
        i = np.arange(len(b.query))
        p = self.attention(b)
        truth = b.values[i, b.target]
        corrupt_slot = (b.target + 1) % b.keys.shape[1]
        corrupted = Batch(b.keys, b.values, b.keys[i, corrupt_slot], b.target)
        p_bad = self.attention(corrupted)
        # Restore the clean attention vector only, retaining corrupted query.
        patched = self.predict(corrupted, attention=p)
        return {
            "accuracy": float(np.mean(self.predict(b) == truth)),
            "target_attention": float(p[i, b.target].mean()),
            "uniform_attention_accuracy_expected": 1 / b.keys.shape[1],
            "corrupted_accuracy_against_original": float(np.mean(self.predict(corrupted) == truth)),
            "corrupted_accuracy_against_changed_query": float(np.mean(self.predict(corrupted) == b.values[i, corrupt_slot])),
            "patched_accuracy_against_original": float(np.mean(patched == truth)),
            "patched_target_attention": float(p[i, b.target].mean()),
            "corrupted_target_attention": float(p_bad[i, b.target].mean()),
        }
