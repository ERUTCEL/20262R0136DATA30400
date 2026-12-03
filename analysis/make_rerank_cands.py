"""Candidate lists for the cross-encoder reranker (src/rerank_ce.py), from the B+D+E ensemble.

  python analysis/make_rerank_cands.py --out checkpoints/rerank_cands.json

Scores follow make_sub_ens.py: weighted sum over models of cosine - (alpha/beta) * logsumexp over
the query bank (inverted softmax), plus the train-review memory for test queries only.
- train (train_split, 18k): top-30 without memory (the query's own reviews are in the memory);
  the gold is removed and the rest are hard negatives for training.
- val (2k): top-50 without memory (val products have no memory), with the ensemble scores.
- test: top-50 with memory, exactly the scores of the submitted ensemble.
"""
import argparse
import json

import numpy as np

from fusion_v7 import bank_lse, load, rec

BETA, ALPHA = 20.0, 0.5


def topk(scores, k):
    idx = np.argpartition(-scores, k, axis=1)[:, :k]
    s = np.take_along_axis(scores, idx, 1)
    o = np.argsort(-s, axis=1)
    return np.take_along_axis(idx, o, 1), np.take_along_axis(s, o, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embs", nargs="+", default=["checkpoints/emb7_B", "checkpoints/emb9_D", "checkpoints/emb10_E"])
    ap.add_argument("--weights", nargs="+", type=float, default=[0.2, 0.4, 0.4])
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--tau", type=float, default=0.48)
    ap.add_argument("--k-train", type=int, default=30)
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    val = json.load(open("data/val_split.json", encoding="utf-8"))
    ms = []
    for e in args.embs:
        cat, item_ids = load(e, "catalog")
        qt, qids = load(e, "test")
        tr, tr_ids = load(e, "train")
        va, _ = load(e, "val")
        tq, tq_ids = load(e, "train")    # train_split queries (all 5 reviews), in train_split order
        ms.append(dict(cat=cat, qt=qt, va=va, tq=tq, mem=np.vstack([tr, va]),
                       lse=bank_lse(qt, cat, BETA), lsev=bank_lse(np.vstack([va, qt]), cat, BETA)))
        print("loaded", e, flush=True)
    pos = {iid: i for i, iid in enumerate(item_ids)}
    mem_idx = np.array([pos[i] for i in tr_ids + [q["item_id"] for q in val]])
    train = json.load(open("data/train_split.json", encoding="utf-8"))
    assert [t["item_id"] for t in train] == tq_ids
    W = args.weights

    def score(name, lse_name, s, e, memory):
        sc = 0
        for w, m in zip(W, ms):
            q = m[name][s:e]
            part = q @ m["cat"].T - (ALPHA / BETA) * m[lse_name][None, :]
            if memory:
                part[:, mem_idx] += args.lam * (q @ m["mem"].T - args.tau)
            sc = sc + w * part
        return sc

    out = {"item_ids_note": "candidate ids are catalog item_ids", "weights": W, "embs": args.embs}
    # train: hard negatives
    neg = []
    hit = 0
    for s in range(0, len(train), 2000):
        idx, _ = topk(score("tq", "lse", s, s + 2000, False), args.k_train + 1)
        for t, row in zip(train[s : s + 2000], idx):
            ids = [item_ids[j] for j in row]
            hit += t["item_id"] in ids[:10]
            neg.append([i for i in ids if i != t["item_id"]][: args.k_train])
    out["train"] = [{"query_id": t["query_id"], "item_id": t["item_id"], "negatives": n} for t, n in zip(train, neg)]
    print(f"train: gold in ensemble top-10 for {hit / len(train):.3f} (models were trained on these queries)", flush=True)
    # val
    sv = score("va", "lsev", 0, len(val), False)
    gold = np.array([pos[q["item_id"]] for q in val])
    print("val ensemble", rec(sv, gold), flush=True)
    idx, sc = topk(sv, args.k)
    out["val"] = [{"query_id": q["query_id"], "item_id": q["item_id"], "cands": [item_ids[j] for j in r], "ens": [round(float(x), 5) for x in c]}
                  for q, r, c in zip(val, idx, sc)]
    # test
    out["test"] = []
    for s in range(0, len(qids), 2000):
        idx, sc = topk(score("qt", "lse", s, s + 2000, True), args.k)
        out["test"] += [{"query_id": q, "cands": [item_ids[j] for j in r], "ens": [round(float(x), 5) for x in c]}
                        for q, r, c in zip(qids[s : s + 2000], idx, sc)]
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f)
    print("wrote", args.out, len(out["train"]), len(out["val"]), len(out["test"]), flush=True)


if __name__ == "__main__":
    main()
