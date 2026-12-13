"""Gated review memory on the proxy: apply memory only to rows whose product is probably in memory.

Gate features per row (no labels): m1 = best memory similarity, gap = m1 - second best memory sim,
d = m1 - best metadata score. Reports separability (AUC seen vs unseen), the oracle gate, and
threshold gates. score = META + lam * gate * has * (MEM - tau).
"""
import sys
import numpy as np

exec(open("analysis/proxy_eval.py", encoding="utf-8").read().split('print("memory-sim stats')[0])

Ms = np.where(has, MEM, -np.inf)
srt = -np.sort(-Ms, 1)
m1, m2 = srt[:, 0], srt[:, 1]
meta1 = np.where(pad, -np.inf, META).max(1)
feats = {"m1": m1, "gap": m1 - m2, "m1-meta1": m1 - meta1}


def auc(x, y):
    o = np.argsort(x)
    r = np.empty(len(x))
    r[o] = np.arange(len(x))
    n1 = y.sum()
    return (r[y].sum() - n1 * (n1 - 1) / 2) / (n1 * (len(y) - n1))


for k, f in feats.items():
    print(f"AUC seen-vs-unseen {k}: {auc(f[:nv], seen):.3f}", flush=True)


def gated(lam, tau, gate):
    return np.where(pad, -np.inf, META + lam * gate[:, None] * has * (MEMz - tau))


print("ungated lam .5 tau .42", r10(gated(0.5, 0.42, np.ones(len(I)))), flush=True)
og = np.concatenate([seen.astype(float), np.zeros(len(I) - nv)])
for lam, tau in ((0.5, 0.42), (0.7, 0.34), (1.0, 0.3), (1.0, 0.2)):
    print("oracle gate", lam, tau, r10(gated(lam, tau, og)), flush=True)
print("== threshold gates: feature, quantile thr (share gated on proxy/test), lam, tau -> R@10 all/seen/unseen")
res = []
for k, f in feats.items():
    for q in (0.3, 0.4, 0.5, 0.6, 0.7):
        thr = np.quantile(f[:nv], q)
        g = (f > thr).astype(float)
        for lam, tau in ((0.5, 0.42), (0.7, 0.34), (1.0, 0.3)):
            r = r10(gated(lam, tau, g))
            res.append((r[0], k, q, round(g[:nv].mean(), 2), round(g[nv:].mean(), 2), lam, tau, r))
for x in sorted(res, reverse=True)[:15]:
    print(x[1:], flush=True)
print("== soft gate sigmoid((gap - c) / s)")
for c in np.quantile(feats["gap"][:nv], [0.3, 0.4, 0.5, 0.6]):
    for s in (0.01, 0.02, 0.04):
        g = 1 / (1 + np.exp(-(feats["gap"] - c) / s))
        for lam, tau in ((0.7, 0.34), (1.0, 0.3)):
            print(round(c, 3), s, lam, tau, r10(gated(lam, tau, g)), "gate mean proxy/test", round(g[:nv].mean(), 2), round(g[nv:].mean(), 2), flush=True)
