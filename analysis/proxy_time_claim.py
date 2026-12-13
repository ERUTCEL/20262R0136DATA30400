"""On top of the timestamp memory (Kaggle 0.838): (1) richer time features, (2) a capacity penalty on
train products only (each train product answers at most one test query).

  python analysis/proxy_time_claim.py <repo root> checkpoints/proxy_cands.npz

base  S = META + [memory] * (lam * (MEM - tau) + wt * near)
(1)   + [memory] * (wo * overlap + wm * med)
      overlap = |[min_q, max_q] & [min_m, max_m]| / min(span_q, span_m)   (0..1)
(2)   claim: L = beta * S; on memory products only, subtract alpha * logsumexp over ALL rows (proxy + real
      test rows) of L in that column, i.e. one inverted-softmax / Sinkhorn step restricted to train products.
"""
import sys
import numpy as np

src = open("analysis/proxy_time.py", encoding="utf-8").read().split("def evalS")[0]
sys.argv = [sys.argv[0], sys.argv[1], sys.argv[2]]
exec(src)
exec("def evalS" + open("analysis/proxy_time.py", encoding="utf-8").read().split("def evalS")[1].split("print(")[0])

# overlap feature
qmin = np.array([min(t) for t in q_ts]); qmax = np.array([max(t) for t in q_ts])
mmin = marr.min(1); mmax = marr.max(1)
ov = np.zeros((N, K))
inter = np.minimum(qmax[r_idx], mmax[m]) - np.maximum(qmin[r_idx], mmin[m])
span = np.maximum(np.minimum(qmax[r_idx] - qmin[r_idx], mmax[m] - mmin[m]), 1.0)
ov[r_idx, c_idx] = np.clip(inter / span, -1, 1)
F["ov"] = ov

LAM, TAU, WT = 0.5, 0.22, 0.025
base = lambda wo=0.0, wm=0.0, tau=TAU, wt=WT: np.where(pad, -np.inf, META + has * (LAM * (MEMz - tau) + wt * F["near"] + wo * F["ov"] + wm * F["med"]))
print("columns: R@10 all / seen / unseen / seen gold is top memory product", flush=True)
print("time memory (wt .025 tau .22)", evalS(base()), flush=True)
print("== (1) richer time features")
res = []
for wo in (0.0, 0.02, 0.05, 0.1):
    for wm in (0.0, 0.01, 0.02):
        for tau in (0.18, 0.22, 0.26):
            res.append((evalS(base(wo, wm, tau)), wo, wm, tau))
for r in sorted(res, key=lambda x: -x[0][0])[:6]:
    print("wo %.2f wm %.2f tau %.2f" % r[1:], r[0], flush=True)
best = max(res, key=lambda x: x[0][0])
S0 = base(best[1], best[2], best[3])
print("== (2) capacity penalty on train products, on top of", best[1:], flush=True)
flatm = np.where(has, I, -1)
cols = np.where(flatm >= 0, flatm, len(item_ids)).ravel()


def col_lse(L):
    v = np.where(has, L, -np.inf).ravel()
    mx = np.full(len(item_ids) + 1, -np.inf)
    np.maximum.at(mx, cols, v)
    ok = np.isfinite(v)
    sm = np.zeros(len(item_ids) + 1)
    np.add.at(sm, cols[ok], np.exp(v[ok] - mx[cols[ok]]))
    return np.where(np.isfinite(mx), mx + np.log(np.maximum(sm, 1e-300)), 0.0)


for beta in (10, 20, 40):
    for alpha in (0.1, 0.25, 0.5, 1.0):
        L = beta * S0
        pen = col_lse(L)[cols].reshape(L.shape)
        pen = pen - np.median(pen[has])          # keep the average memory level, penalise contested products
        S = np.where(has, S0 - alpha * pen / beta, S0)
        print("beta %d alpha %.2f" % (beta, alpha), evalS(S), flush=True)
