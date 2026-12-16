"""A tiny classifier, LoRA adapters, and manual backprop — all numpy.

Architecture (fixed):
  tokens -> hashed bag-of-words (256 dims, FROZEN)
         -> frozen random projection (256 -> 64, tanh)
         -> hidden layer  W1 (64 -> 32, ReLU)
         -> output layer  W2 (32 -> 4)

LoRA (Hu et al., 2021) is applied to W1 and W2. For a frozen base weight
W, the adapted weight is W' = W + (alpha / r) * B @ A, where A is
(r x in) Gaussian-initialised and B is (out x r) zero-initialised, so the
adapter starts as an exact no-op. During fine-tuning ONLY A and B receive
gradients; W, the biases, the hash features and the projection never move.
That is the whole point of the method, and the harness proves it with a
bit-exact hash of the base weights before and after training.

Gradients are hand-derived (no autograd): softmax cross-entropy at the
output, ReLU derivative at the hidden layer, and the chain rule through
the low-rank product for dA / dB.
"""
import hashlib

import numpy as np

VOCAB_HASH_DIM = 256
PROJ_DIM = 64
HIDDEN_DIM = 96
N_CLASSES = 4


def featurize(texts, proj):
    """Hashed bag-of-words -> frozen projection -> tanh features."""
    x = np.zeros((len(texts), VOCAB_HASH_DIM))
    for i, text in enumerate(texts):
        for tok in text.lower().split():
            # Stable hash (md5), NOT builtin hash(): that is randomised
            # per process and would make every run see different features.
            digest = hashlib.md5(tok.encode()).digest()
            x[i, int.from_bytes(digest[:4], "little") % VOCAB_HASH_DIM] += 1.0
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    x = x / np.maximum(norms, 1e-9)
    return np.tanh(x @ proj)


def make_projection(seed=7):
    rng = np.random.default_rng(seed)
    return rng.normal(0.0, 1.0 / np.sqrt(VOCAB_HASH_DIM), (VOCAB_HASH_DIM, PROJ_DIM))


class BaseModel:
    def __init__(self, seed=11):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, 1.0 / np.sqrt(PROJ_DIM), (PROJ_DIM, HIDDEN_DIM))
        self.b1 = np.zeros(HIDDEN_DIM)
        self.W2 = rng.normal(0, 1.0 / np.sqrt(HIDDEN_DIM), (HIDDEN_DIM, N_CLASSES))
        self.b2 = np.zeros(N_CLASSES)

    def weights_hash(self):
        h = hashlib.sha256()
        for w in (self.W1, self.b1, self.W2, self.b2):
            h.update(np.ascontiguousarray(w).tobytes())
        return h.hexdigest()

    def param_count(self):
        return int(self.W1.size + self.b1.size + self.W2.size + self.b2.size)


class LoRAAdapter:
    """Low-rank adapters for W1 and W2 of a BaseModel."""

    def __init__(self, rank, alpha=None, seed=23):
        self.rank = rank
        self.alpha = float(alpha if alpha is not None else rank)
        rng = np.random.default_rng(seed + rank)
        self.A1 = rng.normal(0, 0.05, (PROJ_DIM, rank))
        self.B1 = np.zeros((rank, HIDDEN_DIM))
        self.A2 = rng.normal(0, 0.05, (HIDDEN_DIM, rank))
        self.B2 = np.zeros((rank, N_CLASSES))

    @property
    def scale(self):
        return self.alpha / self.rank

    def param_count(self):
        return int(self.A1.size + self.B1.size + self.A2.size + self.B2.size)

    def delta_W1(self):
        return self.scale * (self.A1 @ self.B1)

    def delta_W2(self):
        return self.scale * (self.A2 @ self.B2)


def forward(base, feats, adapter=None):
    """Returns (logits, cache). adapter=None is the plain base model."""
    dW1 = adapter.delta_W1() if adapter is not None else 0.0
    dW2 = adapter.delta_W2() if adapter is not None else 0.0
    z1 = feats @ (base.W1 + dW1) + base.b1
    h = np.maximum(z1, 0.0)
    logits = h @ (base.W2 + dW2) + base.b2
    cache = (feats, z1, h)
    return logits, cache


def predict(base, feats, adapter=None):
    logits, _ = forward(base, feats, adapter)
    return np.argmax(logits, axis=1)


def _softmax_ce(logits, y):
    z = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(z)
    probs = exp / exp.sum(axis=1, keepdims=True)
    n = len(y)
    loss = -np.log(np.maximum(probs[np.arange(n), y], 1e-12)).mean()
    dlogits = probs
    dlogits[np.arange(n), y] -= 1.0
    dlogits /= n
    return loss, dlogits


def adapter_loss_and_grads(base, adapter, feats, y):
    """Loss and analytic gradients wrt (A1, B1, A2, B2). Used by
    train_lora and by the finite-difference gradient check in tests."""
    logits, (x, z1, h) = forward(base, feats, adapter)
    loss, dlogits = _softmax_ce(logits, y)
    dh = dlogits @ (base.W2 + adapter.delta_W2()).T
    d_delta2 = h.T @ dlogits
    s = adapter.scale
    dA2 = s * (d_delta2 @ adapter.B2.T)
    dB2 = s * (adapter.A2.T @ d_delta2)
    dz1 = dh * (z1 > 0)
    d_delta1 = x.T @ dz1
    dA1 = s * (d_delta1 @ adapter.B1.T)
    dB1 = s * (adapter.A1.T @ d_delta1)
    return loss, (dA1, dB1, dA2, dB2)


def adapter_loss(base, adapter, feats, y):
    logits, _ = forward(base, feats, adapter)
    loss, _ = _softmax_ce(logits, y)
    return loss


def train_lora(base, adapter, feats, y, epochs=300, lr=0.5, seed=31):
    """Full-batch gradient descent on A/B only. Base is never written to."""
    losses = []
    for _ in range(epochs):
        loss, (dA1, dB1, dA2, dB2) = adapter_loss_and_grads(base, adapter, feats, y)
        losses.append(loss)
        adapter.A1 -= lr * dA1
        adapter.B1 -= lr * dB1
        adapter.A2 -= lr * dA2
        adapter.B2 -= lr * dB2
    return losses


def train_full(base, feats, y, epochs=300, lr=0.5):
    """Full fine-tune upper bound: every base weight is trainable.

    Mutates a COPY's worth of weights by training `base` in place is NOT
    done here — callers pass a dedicated model instance for this arm.
    """
    losses = []
    for _ in range(epochs):
        logits, (x, z1, h) = forward(base, feats, None)
        loss, dlogits = _softmax_ce(logits, y)
        losses.append(loss)
        dh = dlogits @ base.W2.T
        dW2 = h.T @ dlogits
        db2 = dlogits.sum(axis=0)
        dz1 = dh * (z1 > 0)
        dW1 = x.T @ dz1
        db1 = dz1.sum(axis=0)
        base.W2 -= lr * dW2
        base.b2 -= lr * db2
        base.W1 -= lr * dW1
        base.b1 -= lr * db1
    return losses


def train_base(model, feats, y, epochs=300, lr=0.5):
    """'Pretraining': full training on the source distribution."""
    return train_full(model, feats, y, epochs=epochs, lr=lr)


def merged_weights(base, adapter):
    """W + deltaW for both layers — the deploy-time merged model."""
    return (base.W1 + adapter.delta_W1(), base.b1,
            base.W2 + adapter.delta_W2(), base.b2)


def predict_merged(weights, feats):
    W1, b1, W2, b2 = weights
    h = np.maximum(feats @ W1 + b1, 0.0)
    return np.argmax(h @ W2 + b2, axis=1)


def save_adapter(adapter, path):
    np.savez(path, A1=adapter.A1, B1=adapter.B1, A2=adapter.A2, B2=adapter.B2,
             rank=adapter.rank, alpha=adapter.alpha)


def load_adapter(path):
    d = np.load(path)
    ad = LoRAAdapter(rank=int(d["rank"]), alpha=float(d["alpha"]))
    ad.A1, ad.B1, ad.A2, ad.B2 = d["A1"], d["B1"], d["A2"], d["B2"]
    return ad
