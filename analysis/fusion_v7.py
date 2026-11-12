"""Offline (CPU) analysis of an exported bi-encoder (src/export_embeddings.py).

  python analysis/fusion_v7.py --emb checkpoints/emb7_B

1. val Recall@K of the raw cosine ranking (unseen-product track, 5 reviews).
2. Hubness / one-to-one correction: inverted softmax over the val+test query
   bank,  s'_ij = beta * s_ij - alpha * logsumexp_i'(beta * s_i'j).
3. Review memory, split-review proxy (see analysis/review_memory.py):
     score_j = meta_j + has_memory_j * lam * (mem_j - tau)
   SEEN = gold has 2 held-out reviews as memory, UNSEEN = it has none; 18k train
   products always have a 2-review memory. (lam, tau) tuned on half of val,
   reported on the other half, with and without the correction of step 2.
"""
import argparse
import json
import os

import numpy as np

P_SEEN = 0.40


def load(emb, name):
    x = np.load(os.path.join(emb, f"{name}.npy")).astype(np.float32)
    ids = json.load(open(os.path.join(emb, f"{name}_ids.json"), encoding="utf-8"))
    return x, ids


def ranks(scores, gold):
    g = scores[np.arange(len(gold)), gold][:, None]
    return (scores > g).sum(1)


def rec(scores, gold, ks=(1, 5, 10, 50, 100)):
    r = ranks(scores, gold)
    return {k: round(float((r < k).mean()), 4) for k in ks}


def bank_lse(bank, cat, beta, chunk=2000):
    lse = np.full(cat.shape[0], -np.inf, dtype=np.float64)
    for s in range(0, len(bank), chunk):
        b = beta * (bank[s : s + chunk] @ cat.T).astype(np.float64)
        m = np.maximum(lse, b.max(0))
        lse = m + np.log(np.exp(lse - m) + np.exp(b - m).sum(0))
    return lse.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", required=True)
    ap.add_argument("--val", default="data/val_split.json")
    args = ap.parse_args()

    cat, item_ids = load(args.emb, "catalog")
    pos = {iid: i for i, iid in enumerate(item_ids)}
    val = json.load(open(args.val, encoding="utf-8"))
    gold = np.array([pos[q["item_id"]] for q in val])
    qv, _ = load(args.emb, "val")
    qt, _ = load(args.emb, "test")
    sv = qv @ cat.T
    print("1. raw cosine           ", rec(sv, gold), flush=True)

    best = (0, None, None)
    bank = np.vstack([qv, qt])
    lses = {}
    for beta in (10, 20, 30, 40):
        lses[beta] = bank_lse(bank, cat, beta)
        for alpha in (0.25, 0.5, 0.75, 1.0):
            r = rec(beta * sv - alpha * lses[beta][None, :], gold)
            print(f"2. IS beta={beta} alpha={alpha}", r, flush=True)
            if r[10] > best[0]:
                best = (r[10], beta, alpha)
    _, beta, alpha = best
    print(f"   best IS: beta={beta} alpha={alpha} R@10={best[0]}", flush=True)

    # 3. review memory proxy
    q3, _ = load(args.emb, "val_q3")
    vm, _ = load(args.emb, "val_m2")
    tm, tm_ids = load(args.emb, "train_m2")
    tm_idx = np.array([pos[i] for i in tm_ids])
    mem_train = q3 @ tm.T
    mem_gold = (q3 * vm).sum(1)
    mr = (mem_train > mem_gold[:, None]).sum(1)
    print(f"3. memory only (3 vs 2 reviews, 18,001 memories): R@1 {(mr < 1).mean():.4f} R@10 {(mr < 10).mean():.4f} R@100 {(mr < 100).mean():.4f}")
    n = len(val)
    rows = np.arange(n)
    perm = np.random.default_rng(42).permutation(n)
    tune, test = perm[: n // 2], perm[n // 2 :]
    # query bank for the 3-review track: the 3-review val queries + test queries
    lse3 = bank_lse(np.vstack([q3, qt]), cat, beta)
    for name, meta in [("raw", q3 @ cat.T), ("IS", (beta * (q3 @ cat.T) - alpha * lse3[None, :]) / beta)]:
        base = ranks(meta, gold) < 10
        res = None
        for lam in (0.1, 0.25, 0.5, 0.75, 1.0, 1.5):
            for tau in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
                s = meta.copy()
                s[:, tm_idx] += lam * (mem_train - tau)
                unseen = ranks(s, gold) < 10
                s[rows, gold] += lam * (mem_gold - tau)
                seen = ranks(s, gold) < 10
                mix = P_SEEN * seen[tune].mean() + (1 - P_SEEN) * unseen[tune].mean()
                if res is None or mix > res[0]:
                    res = (mix, lam, tau, seen[test].mean(), unseen[test].mean())
        _, lam, tau, s_t, u_t = res
        print(f"3. memory fusion on {name}: metadata-only held-out {base[test].mean():.4f} | lam={lam} tau={tau}: "
              f"seen {s_t:.4f} unseen {u_t:.4f} mix {P_SEEN * s_t + (1 - P_SEEN) * u_t:.4f}", flush=True)


if __name__ == "__main__":
    main()
