"""Recall@k of a candidate generator: the ceiling any reranker on top can reach."""
import argparse

from candidates import generate_candidates, load_exclude_items
from config import set_seed
from data_utils import load_train_gold
from dense_retrieval import DEFAULT_MODEL


def main():
    set_seed()
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", required=True)
    ap.add_argument("--method", choices=["bm25", "dense", "hybrid"], required=True)
    ap.add_argument("--dense-model", default=DEFAULT_MODEL)
    ap.add_argument("--exclude-items", nargs="*", default=[])
    ap.add_argument("--ks", type=int, nargs="+", default=[10, 30, 50, 100])
    args = ap.parse_args()

    instances = load_train_gold(args.queries)
    cands = generate_candidates(
        args.method,
        instances,
        k=max(args.ks),
        exclude=load_exclude_items(args.exclude_items),
        dense_model=args.dense_model,
    )
    row = "  ".join(
        f"R@{k}={sum(i.item_id in cands[i.query_id][:k] for i in instances) / len(instances):.4f}" for k in args.ks
    )
    print(f"{args.method} ({args.dense_model}, exclude={bool(args.exclude_items)}): {row}")


if __name__ == "__main__":
    main()
