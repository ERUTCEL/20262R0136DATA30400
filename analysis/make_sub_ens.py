"""Test submission from a weighted ensemble of exported bi-encoders (dense only).

  python analysis/make_sub_ens.py --embs checkpoints/emb7_B checkpoints/emb9_D --weights 0.4 0.6 --out submissions/2022130213_final.csv

Per model:  s_m = cos(q, meta) - (alpha/beta) * lse_m  +  has_memory * lam * (cos(q, memory) - tau)
Final:      sum_m w_m * s_m      (raw cosine scale, no per-query normalisation)
Memory = five train reviews of each of the 20k train_gold products. Before writing the
test file the same mixture (without memory, val+test bank) is evaluated on val.
"""
import argparse
import csv
import json
import os

import numpy as np

from fusion_v7 import bank_lse, load, rec

BETA, ALPHA = 20.0, 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embs", nargs="+", required=True)
    ap.add_argument("--weights", nargs="+", type=float, required=True)
    ap.add_argument("--name", help="writes submissions/kaggle/<name>.csv")
    ap.add_argument("--out", help="explicit output path (overrides --name)")
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--tau", type=float, default=0.48)
    args = ap.parse_args()
    if not (args.name or args.out):
        ap.error("give --name or --out")
    val = json.load(open("data/val_split.json", encoding="utf-8"))
    val_items = [q["item_id"] for q in val]

    models = []
    for emb in args.embs:
        cat, item_ids = load(emb, "catalog")
        qt, qids = load(emb, "test")
        tr, tr_ids = load(emb, "train")
        va, _ = load(emb, "val")
        models.append(dict(cat=cat, qt=qt, va=va, mem=np.vstack([tr, va]), lse=bank_lse(qt, cat, BETA),
                           lse_val=bank_lse(np.vstack([va, qt]), cat, BETA)))
    pos = {iid: i for i, iid in enumerate(item_ids)}
    mem_idx = np.array([pos[i] for i in tr_ids + val_items])
    gold = np.array([pos[i] for i in val_items])

    sv = sum(w * (m["va"] @ m["cat"].T - (ALPHA / BETA) * m["lse_val"][None, :]) for w, m in zip(args.weights, models))
    print("val (no memory), weights", args.weights, rec(sv, gold), flush=True)

    top, n_train = [], 0
    in_mem = np.zeros(len(item_ids), dtype=bool)
    in_mem[mem_idx] = True
    for s in range(0, len(qids), 2000):
        sc = 0
        for w, m in zip(args.weights, models):
            q = m["qt"][s : s + 2000]
            part = q @ m["cat"].T - (ALPHA / BETA) * m["lse"][None, :]
            part[:, mem_idx] += args.lam * (q @ m["mem"].T - args.tau)
            sc = sc + w * part
        t = np.argsort(-sc, axis=1)[:, :10]
        n_train += int(in_mem[t[:, 0]].sum())
        top.append(t)
    top = np.vstack(top)
    print(f"top-1 is a train product for {n_train / len(qids):.3f}", flush=True)
    path = args.out or f"submissions/kaggle/{args.name}.csv"
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["query_id"] + [f"item_id_{i}" for i in range(1, 11)])
        for q, row in zip(qids, top):
            w.writerow([q] + [item_ids[j] for j in row])
    print("wrote", path, len(qids), flush=True)


if __name__ == "__main__":
    main()
