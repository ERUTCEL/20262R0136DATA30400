"""Iterated inverted softmax (Sinkhorn) over sparse top-K ensemble candidates; val R@10."""
import numpy as np, itertools
d = np.load("checkpoints/sink_cands.npz"); I, V, gold = d["I"], d["V"].astype(np.float64), d["gold"]
nv = len(gold); ncat = len(d["item_ids"]); flat = I.ravel()
def col_lse(L):
    m = np.full(ncat, -np.inf); np.maximum.at(m, flat, L.ravel())
    s = np.zeros(ncat); np.add.at(s, flat, np.exp(L.ravel() - m[flat]))
    out = np.where(np.isfinite(m), m + np.log(np.maximum(s, 1e-300)), 0.0); return out
def row_lse(L):
    m = L.max(1, keepdims=True); return m + np.log(np.exp(L - m).sum(1, keepdims=True))
def r10(S):
    S = S[:nv]; hit = I[:nv] == gold[:, None]; ok = hit.any(1)
    g = np.where(hit, S, -np.inf).max(1)
    return float(((S > g[:, None]).sum(1) < 10)[ok].sum() / nv)
print("raw", r10(V))
for beta in (10, 20, 30):
    for alpha in (0.5, 1.0):
        L = beta * V; res = []
        for it in range(6):
            L = L - alpha * col_lse(L)[flat].reshape(L.shape); res.append(round(r10(L), 4))
            L = L - row_lse(L)
        print(f"beta {beta} alpha {alpha} iters", res, flush=True)
