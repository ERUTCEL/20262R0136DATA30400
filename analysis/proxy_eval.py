"""Grid over review memory (lam, tau) and Sinkhorn on the test-like proxy (proxy_cands.npz).

score = META + lam * (MEM - tau) where the candidate has a memory      (current method: make_sub_ens)
Sinkhorn: L = beta * score, then `iters` x (column log-sum-exp normalisation with weight alpha
[, row normalisation]) over ALL rows (proxy + real test bank), as in analysis/sinkhorn_sub.py.
mode 'full' normalises score incl. memory; mode 'meta' normalises META and adds memory after.
R@10 is reported on proxy rows: all / seen half / unseen half; plus the share of top-1 predictions
that are memory products (proxy rows and real test rows).
"""
import sys
import numpy as np

d = np.load(sys.argv[1])
I, META, MEM, gold, seen, nv = d["I"], d["META"].astype(np.float64), d["MEM"].astype(np.float64), d["gold"], d["seen"], int(d["nv"])
ncat = len(d["item_ids"])
pad = I < 0
flat = np.where(pad, ncat, I).ravel()          # pads go to a dummy column
has = ~np.isnan(MEM)
MEMz = np.nan_to_num(MEM)
hit = I[:nv] == gold[:, None]
okc = hit.any(1)


def r10(S):
    S = S[:nv]
    g = np.where(hit, S, -np.inf).max(1)
    r = ((S > g[:, None]).sum(1) < 10) & okc
    return round(r.mean(), 4), round(r[seen].mean(), 4), round(r[~seen].mean(), 4)


def top1_mem(S):
    t = S.argmax(1)
    h = has[np.arange(len(t)), t]
    return round(h[:nv].mean(), 3), round(h[nv:].mean(), 3)


def col_lse(L):
    v = L.ravel()
    m = np.full(ncat + 1, -np.inf)
    np.maximum.at(m, flat, v)
    s = np.zeros(ncat + 1)
    ok = np.isfinite(v)
    np.add.at(s, flat[ok], np.exp(v[ok] - m[flat[ok]]))
    return np.where(np.isfinite(m), m + np.log(np.maximum(s, 1e-300)), 0.0)


def row_lse(L):
    m = L.max(1, keepdims=True)
    return m + np.log(np.exp(L - m).sum(1, keepdims=True))


def base(lam, tau):
    return np.where(pad, -np.inf, META + lam * has * (MEMz - tau))


def sink(lam, tau, beta, alpha, iters, mode):
    X = base(lam, tau) if mode == "full" else np.where(pad, -np.inf, META)
    L = beta * X
    for it in range(iters):
        if it:
            L = L - row_lse(L)
        L = L - alpha * col_lse(L)[flat].reshape(L.shape)
    if mode == "meta":
        L = L / beta + lam * has * (MEMz - tau)
    return L


print("memory-sim stats on proxy rows: gold (seen) mean", round(np.nanmean(np.where(hit[seen], MEM[:nv][seen], np.nan)), 3),
      "| best memory cand, unseen rows mean", round(np.nanmean(np.nanmax(MEM[:nv][~seen], 1)), 3),
      "| best memory cand, test rows: mean", round(np.nanmean(np.nanmax(MEM[nv:], 1)), 3), flush=True)
print("no memory", r10(base(0, 0)), flush=True)
print("== memory grid (lam, tau): R@10 all/seen/unseen | top-1 is memory product: proxy/test")
best = None
for lam in (0.3, 0.5, 0.7, 1.0):
    for tau in (0.30, 0.34, 0.38, 0.42, 0.46, 0.50, 0.54):
        S = base(lam, tau)
        r = r10(S)
        print(lam, tau, r, top1_mem(S), flush=True)
        if best is None or r[0] > best[0][0]:
            best = (r, lam, tau)
print("best memory", best, flush=True)
_, lam, tau = best
print("== Sinkhorn on top of best memory (lam %g tau %g)" % (lam, tau))
for mode in ("full", "meta"):
    for beta in (3, 5, 10, 20):
        for alpha in (0.15, 0.3, 0.5):
            res = [r10(sink(lam, tau, beta, alpha, k, mode)) for k in (1, 2)]
            print(mode, beta, alpha, res, flush=True)
