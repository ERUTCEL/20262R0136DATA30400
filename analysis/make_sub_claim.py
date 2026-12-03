"""Ensemble submission with a hard one-to-one step ("claiming") on top of make_sub_ens.py.

  python analysis/make_sub_claim.py --embs checkpoints/emb7_B checkpoints/emb9_D checkpoints/emb10_E \
      --weights 0.2 0.4 0.4 --claim 0.07 --name 30_ensBDE_claim07

Scores are those of make_sub_ens.py (inverted softmax + train-review memory). Test queries describe
distinct products, so a query whose top-1 beats its top-2 by at least --claim "claims" that product,
and the claimed products are removed from the lists of all other queries (a product claimed by
several queries stays available to each of them). On val, margin >= 0.07 has top-1 precision 0.967
(18% of the queries). Each query keeps its 200 best candidates, so memory stays small.
"""
import argparse
import csv
import json
import os

import numpy as np

from fusion_v7 import bank_lse, load

BETA, ALPHA, KEEP = 20.0, 0.5, 200


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embs", nargs="+", required=True)
    ap.add_argument("--weights", nargs="+", type=float, required=True)
    ap.add_argument("--claim", nargs="+", type=float, required=True, help="margin thresholds, one file each")
    ap.add_argument("--name", required=True, help="file prefix; the threshold is appended")
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--tau", type=float, default=0.48)
    args = ap.parse_args()
    val = json.load(open("data/val_split.json", encoding="utf-8"))
    models = []
    for emb in args.embs:
        cat, item_ids = load(emb, "catalog")
        qt, qids = load(emb, "test")
        tr, tr_ids = load(emb, "train")
        va, _ = load(emb, "val")
        models.append(dict(cat=cat, qt=qt, mem=np.vstack([tr, va]), lse=bank_lse(qt, cat, BETA)))
        print("loaded", emb, flush=True)
    pos = {iid: i for i, iid in enumerate(item_ids)}
    mem_idx = np.array([pos[i] for i in tr_ids + [q["item_id"] for q in val]])

    cand, cs = [], []
    for s in range(0, len(qids), 2000):
        sc = 0
        for w, m in zip(args.weights, models):
            q = m["qt"][s : s + 2000]
            part = q @ m["cat"].T - (ALPHA / BETA) * m["lse"][None, :]
            part[:, mem_idx] += args.lam * (q @ m["mem"].T - args.tau)
            sc = sc + w * part
        idx = np.argpartition(-sc, KEEP, axis=1)[:, :KEEP]
        val_ = np.take_along_axis(sc, idx, 1)
        o = np.argsort(-val_, axis=1)
        cand.append(np.take_along_axis(idx, o, 1))
        cs.append(np.take_along_axis(val_, o, 1))
    cand, cs = np.vstack(cand), np.vstack(cs)
    margin = cs[:, 0] - cs[:, 1]

    for t in args.claim:
        claimers = margin >= t
        owner_count = np.bincount(cand[claimers, 0], minlength=len(item_ids))
        claimed = owner_count > 0
        rows = []
        for i in range(len(qids)):
            keep = ~claimed[cand[i]]
            if claimers[i]:
                keep[0] = True          # its own claim
            row = cand[i][keep][:10]
            if len(row) < 10:           # never happens with 200 candidates, kept for safety
                row = np.concatenate([row, [j for j in cand[i] if j not in row][: 10 - len(row)]])
            rows.append(row)
        changed = np.mean([set(r) != set(c[:10]) for r, c in zip(rows, cand)])
        path = f"submissions/kaggle/{args.name}{int(round(t * 100)):02d}.csv"
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["query_id"] + [f"item_id_{k}" for k in range(1, 11)])
            for q, row in zip(qids, rows):
                w.writerow([q] + [item_ids[j] for j in row])
        print(f"claim {t}: {claimers.sum()} claimers, {claimed.sum()} claimed products, "
              f"top-10 changed for {changed:.3f} of the queries -> {path}", flush=True)


if __name__ == "__main__":
    main()
