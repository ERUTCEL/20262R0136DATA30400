"""Dense-only test submissions from an exported bi-encoder (no reranker).

  python analysis/make_sub_v7.py --emb checkpoints/emb7_B --tag B

Writes submissions/kaggle/10_v7<tag>_dense_is.csv      (inverted-softmax correction over the test bank)
       submissions/kaggle/11_v7<tag>_dense_is_mem.csv  (+ review memory of all 20k train_gold products)

score_j = cos(q, meta_j) - (alpha/beta) * lse_j + has_memory_j * lam * (cos(q, memory_j) - tau)
Memory of a train product = embedding of its five train reviews (train_split
from train.npy, val products from val.npy). lam comes from the 3-vs-2 proxy.
tau cannot be transferred (5-vs-5 similarities are higher than 3-vs-2), so it is
calibrated without labels to keep the share of train products among top-1
predictions near the known prior (see --target).
"""
import argparse
import csv
import json
import os

import numpy as np

from fusion_v7 import bank_lse, load

BETA, ALPHA, LAM, TAU = 20.0, 0.5, 0.5, 0.5


def write(path, qids, item_ids, top):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["query_id"] + [f"item_id_{i}" for i in range(1, 11)])
        for q, row in zip(qids, top):
            w.writerow([q] + [item_ids[j] for j in row])
    print("wrote", path, len(qids), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--target", type=float, default=0.42, help="share of top-1 predictions that are train products")
    ap.add_argument("--tau", type=float, default=None, help="fixed tau (skips the calibration choice)")
    ap.add_argument("--lam", type=float, default=LAM)
    ap.add_argument("--mem-name", default="11", help="file number of the memory submission")
    args = ap.parse_args()
    cat, item_ids = load(args.emb, "catalog")
    pos = {iid: i for i, iid in enumerate(item_ids)}
    qt, qids = load(args.emb, "test")
    tr, tr_ids = load(args.emb, "train")
    va, _ = load(args.emb, "val")
    val_items = [q["item_id"] for q in json.load(open("data/val_split.json", encoding="utf-8"))]
    mem = np.vstack([tr, va])
    mem_idx = np.array([pos[i] for i in tr_ids + val_items])
    assert len(set(mem_idx.tolist())) == len(mem_idx) == 20000

    # tau calibration without labels: about 40% of test products are train products (20k of 50k,
    # confirmed by the exclusion experiment), so tau is chosen such that the share of test queries
    # whose top-1 is a train product stays near TARGET instead of being inflated by the memory boost.
    lse = bank_lse(qt, cat, BETA)
    in_mem_mask = np.zeros(len(item_ids), dtype=bool)
    in_mem_mask[mem_idx] = True
    sample = np.random.default_rng(42).choice(len(qt), 4000, replace=False)
    base_s = qt[sample] @ cat.T - (ALPHA / BETA) * lse[None, :]
    mem_s = qt[sample] @ mem.T
    tau, best_gap = None, 9.0
    for t in np.arange(0.40, 0.95, 0.02):
        sc = base_s.copy()
        sc[:, mem_idx] += args.lam * (mem_s - t)
        rate = in_mem_mask[sc.argmax(1)].mean()
        print(f"  tau {t:.2f}: top-1 is a train product for {rate:.3f}", flush=True)
        if abs(rate - args.target) < best_gap:
            tau, best_gap = float(t), abs(rate - args.target)
    if args.tau is not None:
        tau = args.tau
    print(f"chosen tau {tau:.2f} (target {args.target})", flush=True)

    top_is, top_mem, moved = [], [], 0
    for s in range(0, len(qt), 2000):
        sc = qt[s : s + 2000] @ cat.T - (ALPHA / BETA) * lse[None, :]
        a = np.argsort(-sc, axis=1)[:, :10]
        sc[:, mem_idx] += args.lam * (qt[s : s + 2000] @ mem.T - tau)
        b = np.argsort(-sc, axis=1)[:, :10]
        moved += int((a[:, 0] != b[:, 0]).sum())
        top_is.append(a)
        top_mem.append(b)
    top_is, top_mem = np.vstack(top_is), np.vstack(top_mem)
    in_mem = set(mem_idx.tolist())
    print(f"top-1 changed by memory for {moved} of {len(qt)} queries; top-1 is a train product: "
          f"IS {np.mean([t in in_mem for t in top_is[:, 0]]):.3f}, IS+mem {np.mean([t in in_mem for t in top_mem[:, 0]]):.3f} (base rate 0.400)")
    os.makedirs("submissions/kaggle", exist_ok=True)
    if args.tau is None:
        write(f"submissions/kaggle/10_v7{args.tag}_dense_is.csv", qids, item_ids, top_is)
        write(f"submissions/kaggle/11_v7{args.tag}_dense_is_mem.csv", qids, item_ids, top_mem)
    else:
        write(f"submissions/kaggle/{args.mem_name}_v7{args.tag}_dense_is_mem_tau{int(round(tau * 100))}_lam{int(round(args.lam * 100))}.csv", qids, item_ids, top_mem)


if __name__ == "__main__":
    main()
