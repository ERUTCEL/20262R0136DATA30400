"""Pseudo-labelled test queries for self-training, from the final ensemble's confident predictions.

  python analysis/make_pseudo.py --embs checkpoints/emb7_B checkpoints/emb9_D checkpoints/emb10_E \
      checkpoints/emb11_F --weights 0.3 0.3 0.2 0.2 --margin 0.07 --out sagemaker/train_pseudo.json

Scores are those of make_sub_ens.py (inverted softmax + train-review memory). A test query whose top-1
beats its top-2 by at least --margin is labelled with its top-1 product. The val precision of the same
rule (scores without memory, val products have none) is printed as an estimate of label quality.
Output rows have the train_split.json format (query_id, item_id, reviews, category_path); the category
is copied from train_gold.json when the product has a train instance, else left empty.
"""
import argparse
import json
import os

import numpy as np

from fusion_v7 import bank_lse, load

BETA, ALPHA = 20.0, 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embs", nargs="+", required=True)
    ap.add_argument("--weights", nargs="+", type=float, required=True)
    ap.add_argument("--margin", type=float, default=0.07)
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--tau", type=float, default=0.48)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    val = json.load(open("data/val_split.json", encoding="utf-8"))
    gold_cat = {r["item_id"]: r.get("category_path") for r in json.load(open("data/train_gold.json", encoding="utf-8"))}
    test_raw = {q["query_id"]: q for q in json.load(open("data/test_queries.json", encoding="utf-8"))}

    models = []
    for emb in args.embs:
        cat, item_ids = load(emb, "catalog")
        qt, qids = load(emb, "test")
        tr, tr_ids = load(emb, "train")
        va, _ = load(emb, "val")
        models.append(dict(cat=cat, qt=qt, qv=va, mem=np.vstack([tr, va]), lse=bank_lse(qt, cat, BETA)))
        print("loaded", emb, flush=True)
    pos = {iid: i for i, iid in enumerate(item_ids)}
    mem_idx = np.array([pos[i] for i in tr_ids + [q["item_id"] for q in val]])

    def top2(name):
        n = len(models[0]["qt" if name == "test" else "qv"])
        best, marg = np.zeros(n, dtype=np.int64), np.zeros(n, dtype=np.float32)
        for s in range(0, n, 2000):
            sc = 0
            for w, m in zip(args.weights, models):
                q = m["qt" if name == "test" else "qv"][s : s + 2000]
                part = q @ m["cat"].T - (ALPHA / BETA) * m["lse"][None, :]
                if name == "test":
                    part[:, mem_idx] += args.lam * (q @ m["mem"].T - args.tau)
                sc = sc + w * part
            i2 = np.argpartition(-sc, 2, axis=1)[:, :2]
            v2 = np.take_along_axis(sc, i2, 1)
            o = np.argsort(-v2, axis=1)
            i2, v2 = np.take_along_axis(i2, o, 1), np.take_along_axis(v2, o, 1)
            best[s : s + 2000], marg[s : s + 2000] = i2[:, 0], v2[:, 0] - v2[:, 1]
        return best, marg

    vb, vm = top2("val")
    gold = np.array([pos[q["item_id"]] for q in val])
    for t in (0.03, 0.05, 0.07, 0.1):
        sel = vm >= t
        print(f"val margin>={t}: share {sel.mean():.3f} precision {(vb[sel] == gold[sel]).mean():.3f}")

    tb, tm = top2("test")
    sel = np.where(tm >= args.margin)[0]
    rows = []
    for i in sel:
        iid = item_ids[tb[i]]
        q = test_raw[qids[i]]
        rows.append({"query_id": q["query_id"], "item_id": iid, "reviews": q["reviews"],
                     "category_path": gold_cat.get(iid)})
    n_mem = sum(r["item_id"] in gold_cat for r in rows)
    n_dup = len(rows) - len({r["item_id"] for r in rows})
    print(f"test margin>={args.margin}: {len(rows)} pseudo labels ({len(rows) / len(qids):.3f}), "
          f"{n_mem} train products, {len(rows) - n_mem} new products, {n_dup} duplicate products")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(rows, f)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
