"""Timestamp features for review memory on the test-like proxy (ensemble B+D+E+F, proxy_cands2.npz).

Reproduces export_embeddings.py's review split (random.Random(42)) so every proxy query (val q3)
and memory entry (val m2 for the seen half, train m2 for the 18k train products) gets the exact
timestamps of the reviews behind its embedding. Test rows use their 5 reviews.
Features for (query, memory product), in days:
  med  = -log1p(|median_q - median_m|)
  near = -log1p(min over review pairs |t_q - t_m|)
score = META + lam * (MEM - tau) + wt * feature   (memory candidates only)
"""
import json, random, sys
import numpy as np

ROOT, NPZ = sys.argv[1], sys.argv[2]
d = np.load(NPZ)
I, META, MEM, gold, seen, nv = d["I"], d["META"].astype(np.float64), d["MEM"].astype(np.float64), d["gold"], d["seen"], int(d["nv"])
item_ids, mem_items = d["item_ids"], d["mem_items"]
load = lambda n: json.load(open(f"{ROOT}/data/{n}", encoding="utf-8"))
full = {q["query_id"]: q["reviews"] for q in load("train_gold.json")}
val, tr, te = load("val_split.json"), load("train_split.json"), load("test_queries.json")
DAY = 86400000.0
rng = random.Random(42)
q_ts, vm2_ts = [], []
for q in val:
    idx = list(range(5))
    rng.shuffle(idx)
    ts = [r["timestamp"] / DAY for r in full[q["query_id"]]]
    q_ts.append([ts[i] for i in sorted(idx[:3])])
    vm2_ts.append([ts[i] for i in sorted(idx[3:])])
tm2_ts = []
for q in tr:
    ts = [r["timestamp"] / DAY for r in full[q["query_id"]]]
    tm2_ts.append([ts[i] for i in sorted(rng.sample(range(5), 2))])
q_ts += [[r["timestamp"] / DAY for r in q["reviews"]] for q in te]
mem_ts = tm2_ts + [vm2_ts[i] for i in np.where(seen)[0]]
assert len(mem_ts) == len(mem_items) and len(q_ts) == I.shape[0]
mem_of = np.full(len(item_ids), -1)
mem_of[mem_items] = np.arange(len(mem_items))

N, K = I.shape
qmed = np.array([np.median(t) for t in q_ts])
mmed = np.array([np.median(t) for t in mem_ts])
qarr = np.full((N, 5), np.nan); [qarr.__setitem__((i, slice(0, len(t))), t) for i, t in enumerate(q_ts)]
marr = np.array(mem_ts)
mi = np.where(I >= 0, mem_of[np.maximum(I, 0)], -1)
has = mi >= 0
F = {"med": np.zeros((N, K)), "near": np.zeros((N, K))}
r_idx, c_idx = np.where(has)
m = mi[r_idx, c_idx]
F["med"][r_idx, c_idx] = -np.log1p(np.abs(qmed[r_idx] - mmed[m]))
diff = np.abs(qarr[r_idx][:, :, None] - marr[m][:, None, :])
F["near"][r_idx, c_idx] = -np.log1p(np.nanmin(diff.reshape(len(m), -1), 1))
pad = I < 0
MEMz = np.nan_to_num(MEM)
hit = I[:nv] == gold[:, None]
okc = hit.any(1)


def evalS(S):
    S = S[:nv]
    g = np.where(hit, S, -np.inf).max(1)
    rank = (S > g[:, None]).sum(1)
    r = (rank < 10) & okc
    Sm = np.where(has[:nv], S, -np.inf)          # rank among memory products only (seen rows)
    rm = (Sm > g[:, None]).sum(1)
    r1 = ((rm < 1) & okc)[seen].mean()
    return round(r.mean(), 4), round(r[seen].mean(), 4), round(r[~seen].mean(), 4), round(r1, 3)


def score(lam, tau, wt, f):
    return np.where(pad, -np.inf, META + has * (lam * (MEMz - tau) + (wt * F[f] if wt else 0)))


print("columns: R@10 all / seen / unseen / seen: gold is the top memory product", flush=True)
print("no memory          ", evalS(np.where(pad, -np.inf, META)))
print("current lam.5 tau.426", evalS(score(0.5, 0.426, 0, "med")))
res = []
for f in ("med", "near"):
    for wt in (0.01, 0.02, 0.04, 0.08):
        for lam in (0.5, 0.7, 1.0):
            for tau in (0.30, 0.34, 0.38, 0.42, 0.46):
                r = evalS(score(lam, tau, wt, f))
                res.append((r[0], f, wt, lam, tau, r))
for x in sorted(res, reverse=True)[:12]:
    print(x[1:], flush=True)
for f in ("med", "near"):
    b = max((x for x in res if x[1] == f), key=lambda x: x[0])
    print("best", f, b[1:], flush=True)
