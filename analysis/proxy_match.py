"""Decomposed design on the test-like proxy: global 1:1 matching (test query <-> train product) + retrieval
among non-train products. Reuses proxy_time.py's features (ensemble META, MEM, timestamp 'near').

pair score  P = META + a * MEM + wt * near          (memory candidates only)
matching    greedy over all rows (proxy + real test rows): highest P first, each row and each train product
            used once, only pairs with P > theta (else the row stays unmatched = 'not a train product')
final top10 matched row:   [matched product, (2nd best memory product)] + best non-train products by META
            unmatched row: best non-train products by META (train products excluded)
"""
import sys
import numpy as np

exec(open(sys.argv[3], encoding="utf-8").read().split('def evalS')[0])   # proxy_time.py: loads data, builds F, has, pad
near = F["near"]
nonmem = np.where(pad | has, -np.inf, META)          # retrieval among non-train products
order_nm = np.argsort(-nonmem, 1)[:, :10]
hitg = I[:nv] == gold[:, None]


def run(a, wt, theta, slots2):
    P = np.where(has, META + a * MEMz + wt * near, -np.inf)
    rows, cols = np.where(np.isfinite(P))
    vals = P[rows, cols]
    keep = vals > theta
    rows, cols, vals = rows[keep], cols[keep], vals[keep]
    o = np.argsort(-vals)
    row_used = np.zeros(N, bool); item_used = {}
    match = np.full(N, -1)
    for r, c in zip(rows[o], cols[o]):
        it = I[r, c]
        if row_used[r] or it in item_used:
            continue
        row_used[r] = True; item_used[it] = r; match[r] = c
    # evaluate proxy rows
    ok = np.zeros(nv, bool)
    for r in range(nv):
        g = gold[r]
        if match[r] >= 0:
            picks = [I[r, match[r]]]
            if slots2:
                cand = np.where(has[r], P[r], -np.inf); cand[match[r]] = -np.inf
                b = cand.argmax()
                if np.isfinite(cand[b]): picks.append(I[r, b])
            picks += [I[r, j] for j in order_nm[r] if I[r, j] not in picks][: 10 - len(picks)]
        else:
            picks = [I[r, j] for j in order_nm[r]]
        ok[r] = g in picks
    m = match[:nv] >= 0
    correct = np.array([match[r] >= 0 and I[r, match[r]] == gold[r] for r in range(nv)])
    return (round(ok.mean(), 4), round(ok[seen].mean(), 4), round(ok[~seen].mean(), 4),
            "seen matched-correct %.3f wrong %.3f none %.3f | unseen falsely matched %.3f | test rows matched %.3f" % (
                correct[seen].mean(), (m & ~correct)[seen].mean(), (~m)[seen].mean(), m[~seen].mean(), (match[nv:] >= 0).mean()))


print("reference: current 0.6525 / time-best 0.6965 (R@10 all)", flush=True)
r0 = np.where(pad, -np.inf, nonmem)
print("retrieval only, train products excluded for every row:", flush=True)
okx = np.array([gold[r] in [I[r, j] for j in order_nm[r]] for r in range(nv)])
print("   R@10 all %.4f seen %.4f unseen %.4f" % (okx.mean(), okx[seen].mean(), okx[~seen].mean()), flush=True)
Pall = np.where(has, META + 0.5 * MEMz + 0.025 * near, -np.inf)
print("P percentiles of each row's best memory pair:", np.round(np.percentile(Pall.max(1), [10, 30, 50, 70, 90]), 3), flush=True)
for a in (0.5, 1.0):
    for wt in (0.025, 0.04):
        Pm = np.where(has, META + a * MEMz + wt * near, -np.inf).max(1)
        for q in (20, 35, 50, 65):
            theta = np.percentile(Pm, q)
            for s2 in (False, True):
                print(a, wt, "theta@p%d" % q, "2slots" if s2 else "1slot", run(a, wt, theta, s2), flush=True)
