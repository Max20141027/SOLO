from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

__all__ = ["ShapeNet"]

KERNEL = 5
PAD = 2
POOL_OUT = 8
BRANCH_CHANNELS = ((2, 16), (16, 16), (16, 32), (32, 32), (32, 64))
POOL_AFTER = (1, 3)
HIDDEN = 128
DROPOUT = 0.3
BRANCHES = ("l", "g")


def _conv_forward(x, w, b):
    n, c, length = x.shape
    xp = np.pad(x, ((0, 0), (0, 0), (PAD, PAD)))
    cols = (
        sliding_window_view(xp, KERNEL, axis=2)
        .transpose(0, 2, 1, 3)
        .reshape(n * length, c * KERNEL)
    )
    out = cols @ w.reshape(w.shape[0], -1).T + b
    return out.reshape(n, length, -1).transpose(0, 2, 1), cols


def _conv_backward(dout, cols, w, shape):
    n, c, length = shape
    d2 = dout.transpose(0, 2, 1).reshape(n * length, -1)
    dw = (d2.T @ cols).reshape(w.shape)
    db = d2.sum(axis=0)
    dcols = (d2 @ w.reshape(w.shape[0], -1)).reshape(n, length, c, KERNEL)
    dxp = np.zeros((n, c, length + 2 * PAD), dtype=dout.dtype)
    for k in range(KERNEL):
        dxp[:, :, k : k + length] += dcols[:, :, :, k].transpose(0, 2, 1)
    return dxp[:, :, PAD : PAD + length], dw, db


def _pool2_forward(x):
    n, c, length = x.shape
    half = length // 2
    r = x[:, :, : 2 * half].reshape(n, c, half, 2)
    arg = r.argmax(axis=3)
    return np.take_along_axis(r, arg[..., None], axis=3)[..., 0], arg


def _pool2_backward(dout, arg, shape):
    n, c, length = shape
    half = length // 2
    dr = np.zeros((n, c, half, 2), dtype=dout.dtype)
    np.put_along_axis(dr, arg[..., None], dout[..., None], axis=3)
    dx = np.zeros(shape, dtype=dout.dtype)
    dx[:, :, : 2 * half] = dr.reshape(n, c, 2 * half)
    return dx


def _adaptive_bounds(length):
    return [
        (math.floor(i * length / POOL_OUT), math.ceil((i + 1) * length / POOL_OUT))
        for i in range(POOL_OUT)
    ]


def _adaptive_forward(x):
    bounds = _adaptive_bounds(x.shape[2])
    out = np.empty((*x.shape[:2], POOL_OUT), dtype=x.dtype)
    args = []
    for i, (s, e) in enumerate(bounds):
        seg = x[:, :, s:e]
        a = seg.argmax(axis=2)
        out[:, :, i] = np.take_along_axis(seg, a[..., None], axis=2)[..., 0]
        args.append(a + s)
    return out, np.stack(args, axis=2)


def _adaptive_backward(dout, arg, shape):
    dx = np.zeros(shape, dtype=dout.dtype)
    n, c = shape[:2]
    ni, ci = np.meshgrid(np.arange(n), np.arange(c), indexing="ij")
    for i in range(POOL_OUT):
        np.add.at(dx, (ni, ci, arg[:, :, i]), dout[:, :, i])
    return dx


class ShapeNet:
    def __init__(self, params: dict[str, np.ndarray]):
        self.params = params

    @classmethod
    def init(cls, rng: np.random.Generator, dtype=np.float32) -> ShapeNet:
        p: dict[str, np.ndarray] = {}
        for br in BRANCHES:
            for i, (cin, cout) in enumerate(BRANCH_CHANNELS):
                bound = 1.0 / math.sqrt(cin * KERNEL)
                p[f"{br}{i}.w"] = rng.uniform(-bound, bound, (cout, cin, KERNEL)).astype(dtype)
                p[f"{br}{i}.b"] = rng.uniform(-bound, bound, cout).astype(dtype)
        fin = 2 * BRANCH_CHANNELS[-1][1] * POOL_OUT
        for name, (i, o) in (("h0", (fin, HIDDEN)), ("h1", (HIDDEN, 1))):
            bound = 1.0 / math.sqrt(i)
            p[f"{name}.w"] = rng.uniform(-bound, bound, (o, i)).astype(dtype)
            p[f"{name}.b"] = rng.uniform(-bound, bound, o).astype(dtype)
        return cls(p)

    @classmethod
    def load(cls, path: Path) -> ShapeNet:
        with np.load(path) as z:
            params = {k: z[k] for k in z.files}
        expected = set(cls.init(np.random.default_rng(0)).params)
        if set(params) != expected:
            raise ValueError("shape model file has unexpected weights")
        return cls(params)

    def save(self, path: Path) -> None:
        np.savez(path, **self.params)

    def _branch(self, br, x, cache):
        for i in range(len(BRANCH_CHANNELS)):
            shape = x.shape
            x, cols = _conv_forward(x, self.params[f"{br}{i}.w"], self.params[f"{br}{i}.b"])
            relu = x > 0
            x = x * relu
            cache.append(("conv", i, cols, shape, relu))
            if i in POOL_AFTER:
                shape = x.shape
                x, arg = _pool2_forward(x)
                cache.append(("pool", i, arg, shape, None))
        shape = x.shape
        x, arg = _adaptive_forward(x)
        cache.append(("adaptive", 0, arg, shape, None))
        return x.reshape(x.shape[0], -1)

    def forward(self, local, global_, *, train=False, rng=None):
        cl: list = []
        cg: list = []
        f = np.concatenate([self._branch("l", local, cl), self._branch("g", global_, cg)], axis=1)
        h = f @ self.params["h0.w"].T + self.params["h0.b"]
        relu = h > 0
        h = h * relu
        drop = None
        if train:
            drop = (rng.random(h.shape) >= DROPOUT).astype(h.dtype) / (1.0 - DROPOUT)
            h = h * drop
        z = (h @ self.params["h1.w"].T + self.params["h1.b"])[:, 0]
        return z, (cl, cg, f, relu, drop, h)

    def _branch_backward(self, br, d, cache, grads):
        for kind, i, a, shape, relu in reversed(cache):
            if kind == "adaptive":
                d = _adaptive_backward(d.reshape(shape[0], shape[1], POOL_OUT), a, shape)
            elif kind == "pool":
                d = _pool2_backward(d, a, shape)
            else:
                d = d * relu
                d, dw, db = _conv_backward(d, a, self.params[f"{br}{i}.w"], shape)
                grads[f"{br}{i}.w"] = dw
                grads[f"{br}{i}.b"] = db

    def backward(self, dz, cache):
        cl, cg, f, relu, drop, h = cache
        g: dict[str, np.ndarray] = {}
        dz2 = dz[:, None]
        g["h1.w"] = dz2.T @ h
        g["h1.b"] = dz2.sum(axis=0)
        dh = dz2 @ self.params["h1.w"]
        if drop is not None:
            dh = dh * drop
        dh = dh * relu
        hidden_in = f
        g["h0.w"] = dh.T @ hidden_in
        g["h0.b"] = dh.sum(axis=0)
        df = dh @ self.params["h0.w"]
        half = df.shape[1] // 2
        self._branch_backward("l", df[:, :half], cl, g)
        self._branch_backward("g", df[:, half:], cg, g)
        return g

    def predict(self, local, global_, batch=1024):
        out = []
        for i in range(0, local.shape[0], batch):
            z, _ = self.forward(local[i : i + batch], global_[i : i + batch])
            out.append(1.0 / (1.0 + np.exp(-z.astype(np.float64))))
        return np.concatenate(out) if out else np.zeros(0)
