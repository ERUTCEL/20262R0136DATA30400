"""Success / failure cases of the final ensemble on val (for the report's case study).

  python analysis/case_study.py > analysis/case_study.txt

Scores: B 0.3 + D 0.3 + E 0.2 + F 0.2, inverted softmax over the val+test bank (no memory: val
products have none). Prints, for a few confident successes and a few failures (gold outside the
top 10), the five reviews (first 40 words), the gold product and the top-3 predicted products.
"""
import json, sys
import numpy as np
sys.path.insert(0, "analysis"); sys.path.insert(0, "src")
from fusion_v7 import bank_lse, load
from data_utils import load_catalog
from biencoder_v7 import review_texts

EMBS = ["checkpoints/emb7_B", "checkpoints/emb9_D", "checkpoints/emb10_E", "checkpoints/emb11_F"]
W = [0.3, 0.3, 0.2, 0.2]; BETA, ALPHA = 20.0, 0.5
val = json.load(open("data/val_split.json", encoding="utf-8"))
sc = 0
for w, e in zip(W, EMBS):
    cat, item_ids = load(e, "catalog"); va, _ = load(e, "val"); qt, _ = load(e, "test")
    sc = sc + w * (va @ cat.T - (ALPHA / BETA) * bank_lse(np.vstack([va, qt]), cat, BETA)[None, :])
pos = {i: k for k, i in enumerate(item_ids)}
gold = np.array([pos[q["item_id"]] for q in val])
g = sc[np.arange(len(val)), gold]
rank = (sc > g[:, None]).sum(1)
top = np.argsort(-sc, 1)[:, :3]
margin = g - np.where(top[:, 0] == gold, sc[np.arange(len(val)), top[:, 1]], sc[np.arange(len(val)), top[:, 0]])
catalog = load_catalog()
clip = lambda t, n: " ".join(str(t).split()[:n])

def show(i, tag):
    q = val[i]
    print(f"\n=== {tag}: {q['query_id']}  gold rank {rank[i] + 1}  category {q.get('category_path')}")
    for k, r in enumerate(review_texts(q), 1):
        print(f"  review {k}: {clip(r, 40)}")
    print(f"  GOLD  {item_ids[gold[i]]}: {clip(catalog[item_ids[gold[i]]].to_text(), 45)}")
    for k, j in enumerate(top[i], 1):
        print(f"  top{k} {item_ids[j]} ({sc[i, j]:.3f}){' *' if j == gold[i] else ''}: {clip(catalog[item_ids[j]].to_text(), 45)}")

rng = np.random.RandomState(42)
succ = np.where((rank == 0) & (margin > 0.08))[0]
fail_near = np.where((rank >= 10) & (rank < 30))[0]
fail_far = np.where(rank >= 200)[0]
print(f"val R@10 {np.mean(rank < 10):.4f}; confident successes {len(succ)}, near misses (rank 11-30) {len(fail_near)}, "
      f"far misses (rank > 200) {len(fail_far)}")
for i in rng.choice(succ, 3, replace=False): show(i, "SUCCESS")
for i in rng.choice(fail_near, 3, replace=False): show(i, "FAILURE (near miss)")
for i in rng.choice(fail_far, 2, replace=False): show(i, "FAILURE (far miss)")
