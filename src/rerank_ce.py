"""Cross-encoder reranker over the bi-encoder ensemble's candidates (learning to rank, listwise).

  python src/rerank_ce.py --cands checkpoints/rerank_cands.json --out checkpoints/ce11 \
      --base-model cross-encoder/ms-marco-electra-base --epochs 2

Candidates come from analysis/make_rerank_cands.py (B+D+E ensemble): 30 hard negatives per
train_split query, top-50 with ensemble scores for val and test.

Training: each step takes --groups-per-step queries; a group is (query, gold product) plus
--negs negatives sampled from that query's 30 ensemble negatives, scored jointly, and a softmax
cross-entropy puts the gold first (listwise). Groups are back-propagated one by one (exact
gradient accumulation), fp16 autocast, linear warm-up / decay.

After every epoch the 2,000 val queries are reranked: Recall@10 of the cross-encoder alone and of
the fusion  z(ensemble) + w * z(cross-encoder)  (per-query z-scores, best w on a grid) are logged;
the best fused checkpoint is kept. At the end the val and test candidates are scored with the
best checkpoint: <out>/ce_val.npy, <out>/ce_test.npy (rows follow the candidate file).
With --gate g the run ends after epoch 1 (exit code 3, no test scoring) unless the fused val
Recall@10 beats the ensemble alone by at least g, so a reranker that does not help costs one epoch.
"""
import sys
import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from biencoder_v7 import fmt_reviews, review_texts
from config import DATA_DIR, SEED, set_seed
from data_utils import load_catalog

W_GRID = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0)


def clip_words(text, n):
    w = text.split()
    return " ".join(w[:n])


def zs(x):
    return (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)


def recall10(scores, gold_pos):
    """gold_pos[i] = column of the gold among the candidates, -1 if it is not a candidate."""
    r = np.full(len(scores), False)
    ok = gold_pos >= 0
    g = scores[ok, gold_pos[ok]][:, None]
    r[ok] = (scores[ok] > g).sum(1) < 10
    return float(r.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cands", required=True)
    ap.add_argument("--base-model", default="cross-encoder/ms-marco-electra-base")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--negs", type=int, default=15)
    ap.add_argument("--groups-per-step", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-length", type=int, default=384)
    ap.add_argument("--words-per-review", type=int, default=40)
    ap.add_argument("--product-words", type=int, default=200)
    ap.add_argument("--score-batch", type=int, default=100)
    ap.add_argument("--gate", type=float, default=None, help="minimum fused val gain after epoch 1, else stop")
    ap.add_argument("--no-fp16", action="store_true")
    ap.add_argument("--max-steps", type=int, default=0, help="smoke test: stop each epoch after this many steps")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N train / val / test queries")
    args = ap.parse_args()
    set_seed()
    os.makedirs(args.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = dev == "cuda" and not args.no_fp16

    C = json.load(open(args.cands, encoding="utf-8"))
    if args.limit:
        for k in ("train", "val", "test"):
            C[k] = C[k][: args.limit]
    catalog = load_catalog()
    ptext = lambda i: clip_words(catalog[i].to_text(), args.product_words)
    load = lambda n: {q["query_id"]: q for q in json.load(open(os.path.join(DATA_DIR, n), encoding="utf-8"))}
    raw = {**load("train_split.json"), **load("val_split.json"), **load("test_queries.json")}
    qtext = lambda qid, rng=None: fmt_reviews(review_texts(raw[qid]), args.words_per_review, rng)

    tok = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForSequenceClassification.from_pretrained(args.base_model, num_labels=1).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(C["train"]) / args.groups_per_step)
    if args.max_steps:
        steps_per_epoch = min(steps_per_epoch, args.max_steps)
    total = steps_per_epoch * args.epochs
    warm = max(1, int(0.06 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (total - s) / max(1, total - warm)))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    def logits(q, products):
        feats = tok([q] * len(products), products, truncation="longest_first", max_length=args.max_length,
                    padding=True, return_tensors="pt").to(dev)
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            return model(**feats).logits.squeeze(-1).float()

    @torch.no_grad()
    def score(rows):
        model.eval()
        out = np.zeros((len(rows), len(rows[0]["cands"])), dtype=np.float32)
        for i, r in enumerate(rows):
            q = qtext(r["query_id"])
            prods = [ptext(c) for c in r["cands"]]
            for s in range(0, len(prods), args.score_batch):
                out[i, s : s + args.score_batch] = logits(q, prods[s : s + args.score_batch]).cpu().numpy()
        model.train()
        return out

    val = C["val"]
    gold_pos = np.array([r["cands"].index(r["item_id"]) if r["item_id"] in r["cands"] else -1 for r in val])
    ens_val = np.array([r["ens"] for r in val], dtype=np.float32)
    base = recall10(ens_val, gold_pos)
    print(f"train {len(C['train'])} queries, val {len(val)} (gold among candidates {np.mean(gold_pos >= 0):.4f}, "
          f"ensemble R@10 {base:.4f}), test {len(C['test'])}, device {dev}", flush=True)

    rng = random.Random(SEED)
    history, best, step, t0 = [], -1.0, 0, time.time()
    model.train()
    for epoch in range(args.epochs):
        order = list(range(len(C["train"])))
        rng.shuffle(order)
        run, n = 0.0, 0
        for b in range(steps_per_epoch):
            grp = order[b * args.groups_per_step : (b + 1) * args.groups_per_step]
            if not grp:
                break
            for gi in grp:
                r = C["train"][gi]
                negs = rng.sample(r["negatives"], min(args.negs, len(r["negatives"])))
                lg = logits(qtext(r["query_id"], rng), [ptext(r["item_id"])] + [ptext(c) for c in negs])
                loss = F.cross_entropy(lg[None, :], torch.zeros(1, dtype=torch.long, device=dev)) / len(grp)
                scaler.scale(loss).backward()
                run += loss.item() * len(grp)
                n += 1
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
            step += 1
            if step == 50:
                per = (time.time() - t0) / 50
                print(f"~{per:.2f}s/step -> about {per * total / 60:.0f} min of training in total (+ scoring)", flush=True)
            if step % 500 == 0:
                print(f"step {step}/{total} loss {run / max(1, n):.4f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
        ce = score(val)
        res = {"epoch": epoch + 1, "loss": round(run / max(1, n), 4), "min": round((time.time() - t0) / 60, 1),
               "ensemble_R@10": round(base, 4), "ce_R@10": round(recall10(ce, gold_pos), 4)}
        fused = {w: recall10(zs(ens_val) + w * zs(ce), gold_pos) for w in W_GRID}
        w_best = max(fused, key=fused.get)
        res.update({"fused_R@10": round(fused[w_best], 4), "w": w_best,
                    "fused_grid": {str(w): round(v, 4) for w, v in fused.items()}})
        if fused[w_best] > best:
            best = fused[w_best]
            model.save_pretrained(args.out)
            tok.save_pretrained(args.out)
            np.save(os.path.join(args.out, "ce_val.npy"), ce)
            res["saved"] = True
        print(json.dumps(res), flush=True)
        history.append(res)
        with open(os.path.join(args.out, "train_log.json"), "w", encoding="utf-8") as f:
            json.dump({"args": vars(args), "history": history}, f, indent=1)
        if epoch == 0 and args.gate is not None and fused[w_best] - base < args.gate:
            print(f"GATE_FAILED: fused val R@10 {fused[w_best]:.4f} vs ensemble {base:.4f} (needed +{args.gate})", flush=True)
            sys.exit(3)

    # score test with the best checkpoint
    model = AutoModelForSequenceClassification.from_pretrained(args.out).to(dev)
    t1 = time.time()
    ce_test = score(C["test"])
    np.save(os.path.join(args.out, "ce_test.npy"), ce_test.astype(np.float16))
    with open(os.path.join(args.out, "test_ids.json"), "w", encoding="utf-8") as f:
        json.dump([r["query_id"] for r in C["test"]], f)
    print(f"scored test {ce_test.shape} in {(time.time() - t1) / 60:.1f} min; best fused val R@10 {best:.4f}", flush=True)


if __name__ == "__main__":
    main()
