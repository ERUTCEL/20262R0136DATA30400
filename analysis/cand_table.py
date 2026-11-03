"""Step 1+3: candidate recall table (no exclusion), complementarity, unions. Saves top-500 runs."""
import json
import sys

sys.path.insert(0, "src")
import bm25_baseline
import dense_retrieval as dr
from data_utils import load_train_gold

KS = [10, 50, 100, 200, 500]
DEPTH = 500
val = load_train_gold("data/val_split.json")
gold = {i.query_id: i.item_id for i in val}


def dense_run(name):
    m = dr.SentenceTransformer(name)
    embs, ids = dr.encode_catalog(m, cache_name=dr.cache_name_for(name))
    return dr.rank_instances(m, embs, ids, val, k=DEPTH, words_per_review=dr.query_words_per_review(name))


runs = {
    "base_dense": dense_run(dr.DEFAULT_MODEL),
    "ft_dense": dense_run("checkpoints/biencoder_ft"),
}
bm, bm_ids = bm25_baseline.build_index()
runs["bm25"] = bm25_baseline.rank_instances(bm, bm_ids, val, k=DEPTH)
json.dump(runs, open("checkpoints/val_top500_runs.json", "w"))


def rec(run, k):
    return sum(gold[q] in run[q][:k] for q in gold) / len(gold)


print("\n== Recall@k on val, 50k catalog, NO exclusion ==")
print("method".ljust(12) + "".join(f"R@{k}".rjust(9) for k in KS))
for name, run in runs.items():
    print(name.ljust(12) + "".join(f"{rec(run, k):9.4f}" for k in KS))


def rank_of(run, q):
    try:
        return run[q].index(gold[q])
    except ValueError:
        return None


print("\n== Complementarity @200 (base vs fine-tuned dense) ==")
both = only_base = only_ft = 0
for q in gold:
    b = gold[q] in runs["base_dense"][q][:200]
    f = gold[q] in runs["ft_dense"][q][:200]
    both += b and f
    only_base += b and not f
    only_ft += f and not b
print(f"both {both}, only base {only_base}, only fine-tuned {only_ft} (of {len(gold)})")


def union_recall(parts):
    hits, sizes = 0, []
    for q in gold:
        s = set()
        for name, k in parts:
            s.update(runs[name][q][:k])
        sizes.append(len(s))
        hits += gold[q] in s
    return hits / len(gold), sum(sizes) / len(sizes)


print("\n== Union candidate sets ==")
for parts in [
    [("ft_dense", 200)],
    [("ft_dense", 150), ("base_dense", 50)],
    [("ft_dense", 150), ("bm25", 50)],
    [("ft_dense", 100), ("base_dense", 50), ("bm25", 50)],
    [("ft_dense", 200), ("base_dense", 100), ("bm25", 100)],
    [("ft_dense", 500)],
]:
    r, size = union_recall(parts)
    print(f"{' + '.join(f'{n}@{k}' for n, k in parts):45s} recall {r:.4f}  avg size {size:.0f}")
