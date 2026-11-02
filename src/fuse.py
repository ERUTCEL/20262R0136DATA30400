"""Blend reranker ranks with first-stage retrieval ranks.

The cross-encoder alone throws away the retriever's opinion; when the two
disagree, the retriever is often right. Final score per candidate:

    1 / (K0 + reranker_rank) + w / (K0 + retrieval_rank)

`w` is tuned on val (scores dumped by `predict.py --scores-out`) and the
best value is then applied to the test-set dump to write the submission.
"""
import argparse
import json

from config import TOP_K
from data_utils import load_train_gold
from predict import write_submission

K0 = 60
WEIGHTS = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0]


def fuse(scored: dict, w: float) -> dict[str, list[str]]:
    out = {}
    for qid, entry in scored.items():
        cands, scores = entry["candidates"], entry["scores"]
        order = sorted(range(len(cands)), key=lambda i: -scores[i])
        ce_rank = {cands[i]: r for r, i in enumerate(order)}
        final = {cid: 1.0 / (K0 + ce_rank[cid]) + w / (K0 + r) for r, cid in enumerate(cands)}
        out[qid] = sorted(final, key=final.get, reverse=True)[:TOP_K]
    return out


def recall(preds: dict, gold: dict) -> float:
    return sum(gold[q] in preds[q] for q in gold) / len(gold)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-scores", required=True)
    ap.add_argument("--val-gold", required=True)
    ap.add_argument("--test-scores", default=None)
    ap.add_argument("--csv-out", default=None)
    args = ap.parse_args()

    with open(args.val_scores, encoding="utf-8") as f:
        val_scored = json.load(f)
    gold = {inst.query_id: inst.item_id for inst in load_train_gold(args.val_gold)}

    results = {w: recall(fuse(val_scored, w), gold) for w in WEIGHTS}
    for w, r in results.items():
        print(f"w={w:<4} Recall@10={r:.4f}")
    best_w = max(results, key=results.get)
    print(f"best w={best_w} (Recall@10={results[best_w]:.4f}; w=0 is reranker-only {results[0.0]:.4f})")

    if args.test_scores:
        with open(args.test_scores, encoding="utf-8") as f:
            test_scored = json.load(f)
        write_submission(fuse(test_scored, best_w), args.csv_out)
        print(f"wrote fused submission -> {args.csv_out}")


if __name__ == "__main__":
    main()
