"""Proxy: current memory (MEM) vs memory with inverted softmax over the query bank (MEMIS).
score = META + lam * (X - tau) on memory candidates, X in {MEM, MEMIS}; tau grid from percentiles of X."""
import sys
import numpy as np

d = np.load(sys.argv[1])
I, META, gold, seen, nv = d["I"], d["META"].astype(np.float64), d["gold"], d["seen"], int(d["nv"])
pad = I < 0
hit = I[:nv] == gold[:, None]
okc = hit.any(1)


def r10(S):
    S = S[:nv]
    g = np.where(hit, S, -np.inf).max(1)
    r = ((S > g[:, None]).sum(1) < 10) & okc
    return round(r.mean(), 4), round(r[seen].mean(), 4), round(r[~seen].mean(), 4)


def top1_mem(S, has):
    t = S.argmax(1)
    h = has[np.arange(len(t)), t]
    return round(h[:nv].mean(), 3), round(h[nv:].mean(), 3)


print("no memory", r10(np.where(pad, -np.inf, META)))
for name in ("MEM", "MEMIS"):
    X = d[name].astype(np.float64)
    has = ~np.isnan(X)
    Xz = np.nan_to_num(X)
    taus = np.percentile(X[has], [80, 85, 90, 93, 95, 97, 98, 99])
    best = None
    for lam in (0.3, 0.5, 0.7, 1.0, 1.5):
        for tau in taus:
            S = np.where(pad, -np.inf, META + lam * has * (Xz - tau))
            r = r10(S)
            if best is None or r[0] > best[0][0]:
                best = (r, lam, round(tau, 3), top1_mem(S, has))
    print(f"{name}: best R@10 all/seen/unseen {best[0]} at lam {best[1]} tau {best[2]} | top-1 memory share proxy/test {best[3]}", flush=True)
