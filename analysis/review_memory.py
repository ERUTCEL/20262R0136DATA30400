"""E2: is review-to-review similarity useful for products seen in train?

About 40% of test products also have a train instance (five other reviews of
the same product). val products never occur in train_split, so the effect is
measured with a split-review proxy using the existing fine-tuned bi-encoder
(zero-shot for review-to-review matching):

  query            = 3 random reviews of a val instance            (val_q3)
  memory of items  = 2 random reviews for every train_split item   (train_m2)
                     and, in the SEEN track only, the other 2 reviews of the
                     val product                                    (val_m2)

  score_j = cos(q, metadata_j) + lam * (cos(q, memory_j) - tau)   if j has memory
          = cos(q, metadata_j)                                    otherwise

SEEN track  : the gold item has memory (models a test product that is in train)
UNSEEN track: the gold item has no memory, 18k distractors do (harm check)
(lam, tau) are tuned on half of the val queries and reported on the other half.
The real setting has 5-vs-5 reviews, so this proxy is pessimistic for SEEN.
Needs checkpoints/emb_v7/*.npy from analysis/encode_queries.py.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from config import CKPT_DIR, DATA_DIR  # noqa: E402

EMB = os.path.join(CKPT_DIR, "emb_v7")
CAT = os.path.join(CKPT_DIR, "catalog_emb_checkpoints_biencoder_ft.npy")
P_SEEN = 0.40


def r_at(scores, gold_idx, k=10):
    g = scores[np.arange(len(gold_idx)), gold_idx][:, None]
    return (scores > g).sum(1) < k


def main():
    cat = np.load(CAT).astype(np.float32)
    item_ids = json.load(open(CAT.replace(".npy", "_ids.json"), encoding="utf-8"))
    pos = {iid: i for i, iid in enumerate(item_ids)}
    val = json.load(open(os.path.join(DATA_DIR, "val_split.json"), encoding="utf-8"))
    gold = np.array([pos[q["item_id"]] for q in val])
    q3 = np.load(os.path.join(EMB, "val_q3.npy"))
    vm = np.load(os.path.join(EMB, "val_m2.npy"))
    tm = np.load(os.path.join(EMB, "train_m2.npy"))
    tm_idx = np.array([pos[i] for i in json.load(open(os.path.join(EMB, "train_m2_ids.json")))])

    meta = q3 @ cat.T                       # (2000, 50000)
    mem_train = q3 @ tm.T                   # (2000, 18000)
    mem_gold = (q3 * vm).sum(1)             # (2000,) query vs. its own product's 2 held-out reviews
    n = len(val)
    rows = np.arange(n)
    rng = np.random.default_rng(42)
    perm = rng.permutation(n)
    tune, test = perm[: n // 2], perm[n // 2 :]

    base = r_at(meta, gold)
    print(f"metadata only, 3-review queries: R@10 tune {base[tune].mean():.4f} test {base[test].mean():.4f}")
    # memory alone on the SEEN track: rank of the gold's memory among 18k + 1 memories
    mem_rank = (mem_train > mem_gold[:, None]).sum(1)
    print(f"memory only (SEEN track, 18001 memories): R@1 {(mem_rank < 1).mean():.4f} R@10 {(mem_rank < 10).mean():.4f} R@100 {(mem_rank < 100).mean():.4f}")

    best = None
    for lam in (0.25, 0.5, 1.0, 1.5, 2.0, 3.0):
        for tau in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
            s = meta.copy()
            s[:, tm_idx] += lam * (mem_train - tau)
            unseen = r_at(s, gold)
            s[rows, gold] += lam * (mem_gold - tau)
            seen = r_at(s, gold)
            mix = P_SEEN * seen[tune].mean() + (1 - P_SEEN) * unseen[tune].mean()
            row = (mix, lam, tau, seen[test].mean(), unseen[test].mean(), seen[tune].mean(), unseen[tune].mean())
            if best is None or mix > best[0]:
                best = row
            print(f"lam={lam} tau={tau}: tune seen {row[5]:.4f} unseen {row[6]:.4f} mix {mix:.4f}", flush=True)
    mix, lam, tau, seen_t, unseen_t, _, _ = best
    print(f"BEST lam={lam} tau={tau} (tuned on half): held-out seen {seen_t:.4f} unseen {unseen_t:.4f} "
          f"mix {P_SEEN * seen_t + (1 - P_SEEN) * unseen_t:.4f} vs metadata-only {base[test].mean():.4f}")


if __name__ == "__main__":
    main()
