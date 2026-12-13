"""Confident test-query <-> train-product pairs (5 vs 5 reviews) for self-training a review-set encoder.

Input: checkpoints/claim_scores.npz from  DUMP=... WO=0.05 VARIANTS="check_dump:20:0" make_sub_claim.py
(timestamp memory, overlap 0.05, no capacity step). A pair (q, c) is kept when c is q's best train product,
q is also c's best query (mutual best), and the margin s1 - s2 over q's second train product is large.
The top --n pairs by margin are written with their timestamp agreement for inspection.
  python analysis/make_pseudo_pairs.py <repo root> --n 5000 --out checkpoints/pseudo_pairs.json
"""
import argparse, json, os, sys
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("root"); ap.add_argument("--n", type=int, default=5000); ap.add_argument("--out", default="checkpoints/pseudo_pairs.json")
args = ap.parse_args()
os.chdir(args.root)
d = np.load("checkpoints/claim_scores.npz")
MI, MS, mem_ids, qids = d["MI"], d["MS"], d["mem_ids"], d["qids"]
o = np.argsort(-MS, 1)
best = np.take_along_axis(MI, o[:, :1], 1)[:, 0]
s1 = np.take_along_axis(MS, o[:, :1], 1)[:, 0]
s2 = np.take_along_axis(MS, o[:, 1:2], 1)[:, 0]
margin = s1 - s2
# mutual best: q must be the highest-scoring query for its best product
top_q = {}
for q in range(len(qids)):
    c = best[q]
    if c not in top_q or s1[q] > s1[top_q[c]]:
        top_q[c] = q
mutual = np.array([top_q[best[q]] == q for q in range(len(qids))])
cand = np.where(mutual)[0]
cand = cand[np.argsort(-margin[cand])][: args.n]
DAY = 86400000.0
gold = {q["item_id"]: q["reviews"] for q in json.load(open("data/train_gold.json", encoding="utf-8"))}
test = {q["query_id"]: q["reviews"] for q in json.load(open("data/test_queries.json", encoding="utf-8"))}
pairs, inter = [], []
for q in cand:
    tq = np.array([r["timestamp"] for r in test[qids[q]]]) / DAY
    tm = np.array([r["timestamp"] for r in gold[mem_ids[best[q]]]]) / DAY
    inter.append(not (tq.min() > tm.max() or tq.max() < tm.min()))
    pairs.append({"query_id": str(qids[q]), "item_id": str(mem_ids[best[q]]), "margin": round(float(margin[q]), 4)})
print(f"mutual-best queries {mutual.mean():.3f}; kept {len(pairs)}; margin range {margin[cand].min():.3f}..{margin[cand].max():.3f}; "
      f"review dates interleave for {np.mean(inter):.3f} (random pairs: 0.40, confident pairs: 0.96)", flush=True)
for k in (1000, 2000, 3000, 4000, 5000):
    print(f"  top-{k}: interleaved {np.mean(inter[:k]):.3f}", flush=True)
json.dump(pairs, open(args.out, "w", encoding="utf-8"))
print("wrote", args.out, flush=True)
