"""Review-set <-> review-set encoder for the train-product memory (self-training on test pairs).

The memory channel asks "are these two sets of reviews about the same product?". The bi-encoders were
trained for reviews <-> product text; this script fine-tunes one of them (default: arm D) on review-set
pairs only:
  - confident test-query <-> train-product pairs (5 vs 5 reviews, analysis/make_pseudo_pairs.py);
    test reviews may be used for training under the assignment rules;
  - train_split products split into 3 vs 2 reviews (a new random split every epoch).
Loss: CachedMultipleNegativesRankingLoss (in-batch negatives, gradient cache), both directions.
Before and after training it reports the 3-vs-2 val proxy: for every val product, rank of its own 2
held-out reviews among the 2-review memories of all 20k train_gold products (R@1, R@10).
Then it exports embeddings in export_embeddings.py's layout (test, train, val, val_q3, val_m2, train_m2).

  python src/review_match.py --base checkpoints/bi9_D --pairs checkpoints/pseudo_pairs.json \
      --out checkpoints/rm15 --emb-out checkpoints/emb15_R --epochs 2
"""
import argparse, json, os, random, time
import numpy as np
import torch
from sentence_transformers import InputExample, SentenceTransformer, losses
from torch.utils.data import DataLoader

from biencoder_v7 import encode, fmt_reviews, review_texts
from config import DATA_DIR, SEED, set_seed


def proxy_eval(model, val, train, wpr, rng_seed=SEED):
    rng = random.Random(rng_seed)
    q3, m2 = [], []
    for q in val:
        idx = list(range(5)); rng.shuffle(idx); t = review_texts(q)
        q3.append(fmt_reviews([t[i] for i in sorted(idx[:3])], wpr)); m2.append(fmt_reviews([t[i] for i in sorted(idx[3:])], wpr))
    tm2 = [fmt_reviews([review_texts(q)[i] for i in sorted(rng.sample(range(5), 2))], wpr) for q in train]
    a = encode(model, q3); b = encode(model, m2 + tm2)
    s = a @ b.T
    rank = (s > s[torch.arange(len(val)), torch.arange(len(val))][:, None]).sum(1)
    return {"R@1": round((rank < 1).float().mean().item(), 4), "R@10": round((rank < 10).float().mean().item(), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="checkpoints/bi9_D")
    ap.add_argument("--pairs", default="checkpoints/pseudo_pairs.json")
    ap.add_argument("--out", default="checkpoints/rm15")
    ap.add_argument("--emb-out", default="checkpoints/emb15_R")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--mini-batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--wpr", type=int, default=50)
    ap.add_argument("--max-seq-length", type=int, default=384)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N of every set")
    args = ap.parse_args()
    set_seed()
    load = lambda n: json.load(open(os.path.join(DATA_DIR, n), encoding="utf-8"))
    train, val, test = load("train_split.json"), load("val_split.json"), load("test_queries.json")
    gold = {q["item_id"]: q for q in load("train_gold.json")}
    tq = {q["query_id"]: q for q in test}
    pairs = json.load(open(args.pairs, encoding="utf-8"))
    if args.limit:
        train, val, test, pairs = train[: args.limit], val[: args.limit], test[: args.limit], pairs[: args.limit]
        pairs = [p for p in pairs if p["query_id"] in tq]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(args.base, device=dev)
    model.max_seq_length = args.max_seq_length
    t0 = time.time()
    print("before:", proxy_eval(model, val, train, args.wpr), flush=True)
    rng = random.Random(SEED)
    for epoch in range(args.epochs):
        ex = []
        for p in pairs:
            a = fmt_reviews(review_texts(tq[p["query_id"]]), args.wpr, rng)
            b = fmt_reviews(review_texts(gold[p["item_id"]]), args.wpr, rng)
            ex += [InputExample(texts=[a, b]), InputExample(texts=[b, a])]
        for q in train:
            t = review_texts(q); idx = list(range(len(t))); rng.shuffle(idx)
            a, b = fmt_reviews([t[i] for i in idx[:3]], args.wpr, rng), fmt_reviews([t[i] for i in idx[3:]], args.wpr, rng)
            ex += [InputExample(texts=[a, b]), InputExample(texts=[b, a])]
        rng.shuffle(ex)
        dl = DataLoader(ex, shuffle=False, batch_size=args.batch_size, drop_last=True)
        loss = losses.CachedMultipleNegativesRankingLoss(model, mini_batch_size=args.mini_batch)
        model.fit(train_objectives=[(dl, loss)], epochs=1, warmup_steps=int(0.06 * len(dl)) if epoch == 0 else 0,
                  optimizer_params={"lr": args.lr}, use_amp=dev == "cuda", show_progress_bar=False)
        print(f"epoch {epoch + 1}: {len(ex)} pairs, {(time.time() - t0) / 60:.1f} min,", proxy_eval(model, val, train, args.wpr), flush=True)
    model.save(args.out)
    os.makedirs(args.emb_out, exist_ok=True)
    rng = random.Random(SEED)   # same review splits as export_embeddings.py
    q3, m2 = [], []
    for q in val:
        idx = list(range(5)); rng.shuffle(idx); t = review_texts(q)
        q3.append(fmt_reviews([t[i] for i in sorted(idx[:3])], args.wpr)); m2.append(fmt_reviews([t[i] for i in sorted(idx[3:])], args.wpr))
    tm2 = [fmt_reviews([review_texts(q)[i] for i in sorted(rng.sample(range(5), 2))], args.wpr) for q in train]
    sets = {
        "test": ([q["query_id"] for q in test], [fmt_reviews(review_texts(q), args.wpr) for q in test]),
        "train": ([q["item_id"] for q in train], [fmt_reviews(review_texts(q), args.wpr) for q in train]),
        "val": ([q["query_id"] for q in val], [fmt_reviews(review_texts(q), args.wpr) for q in val]),
        "val_q3": ([q["query_id"] for q in val], q3),
        "val_m2": ([q["item_id"] for q in val], m2),
        "train_m2": ([q["item_id"] for q in train], tm2),
    }
    for name, (ids, texts) in sets.items():
        np.save(os.path.join(args.emb_out, f"{name}.npy"), encode(model, texts).numpy().astype(np.float16))
        json.dump(ids, open(os.path.join(args.emb_out, f"{name}_ids.json"), "w", encoding="utf-8"))
        print("wrote", name, flush=True)
    print(f"done ({(time.time() - t0) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
