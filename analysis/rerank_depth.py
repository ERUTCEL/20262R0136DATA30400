"""Step 2: existing reranker over fine-tuned dense top-200 (no exclusion) on a val subset.

Reports, for candidate depth K in {50,100,200}: dense-only, reranker-only, and
rank-fused Recall@10, plus rescue rate (gold at dense rank 11..K ending in top-10)
and loss rate (gold in dense top-10 pushed out of top-10).
"""
import json
import sys
import time

sys.path.insert(0, "src")
import torch
from sentence_transformers.cross_encoder import CrossEncoder

from data_utils import load_catalog, load_train_gold
from dense_retrieval import load_query_format

N = int(sys.argv[1]) if len(sys.argv) > 1 else 300
RERANKER = "checkpoints/ce_v2"
DEPTHS = [50, 100, 200]
WEIGHTS = [0.0, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, None]  # None = dense only
K0 = 60
torch.set_num_threads(8)

val = load_train_gold("data/val_split.json")[:N]
runs = json.load(open("checkpoints/val_top500_runs.json"))["ft_dense"]
catalog = load_catalog()
fmt = load_query_format(RERANKER)
ce = CrossEncoder(RERANKER, max_length=fmt["max_length"])
if torch.cuda.is_available():
    ce.model.half()
wpr = fmt["words_per_review"]

scores = {}
t0 = time.time()
for n, inst in enumerate(val, 1):
    cands = runs[inst.query_id][:200]
    q = inst.to_text(wpr)
    s = ce.predict([[q, catalog[c].to_text()] for c in cands], batch_size=64, show_progress_bar=False)
    scores[inst.query_id] = [float(x) for x in s]
    if n in (5, 50) or n % 100 == 0:
        el = time.time() - t0
        print(f"{n}/{len(val)} queries, {n * 200 / el:.1f} pairs/s, eta {(len(val) - n) * el / n / 60:.1f} min", flush=True)
json.dump({"n": N, "scores": scores}, open(f"checkpoints/val_ce2_top200_n{N}.json", "w"))


def final_top10(cands, s, w):
    if w is None:
        return cands[:10]
    order = sorted(range(len(cands)), key=lambda i: -s[i])
    ce_rank = {cands[i]: r for r, i in enumerate(order)}
    fused = {c: 1.0 / (K0 + ce_rank[c]) + w / (K0 + r) for r, c in enumerate(cands)}
    return sorted(fused, key=fused.get, reverse=True)[:10]


print(f"\n== ce_v2 over fine-tuned dense candidates, val subset n={N}, no exclusion ==")
print("depth  weight     R@10   rescue(11..K->top10)   loss(top10->out)")
for K in DEPTHS:
    for w in WEIGHTS:
        hit = resc_n = resc_d = loss_n = loss_d = 0
        for inst in val:
            cands = runs[inst.query_id][:K]
            s = scores[inst.query_id][:K]
            top = final_top10(cands, s, w)
            g = inst.item_id
            hit += g in top
            if g in cands:
                r = cands.index(g)
                if r < 10:
                    loss_d += 1
                    loss_n += g not in top
                else:
                    resc_d += 1
                    resc_n += g in top
        label = "dense" if w is None else ("CE only" if w == 0 else f"w={w}")
        print(f"{K:5d}  {label:8s} {hit / len(val):7.4f}   {resc_n:4d}/{resc_d:<4d} ({resc_n / max(resc_d, 1):.2f})      "
              f"{loss_n:4d}/{loss_d:<4d} ({loss_n / max(loss_d, 1):.2f})")
