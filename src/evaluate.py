"""Offline Recall@10 — the same metric Kaggle scores, computed locally."""
import json


def recall_at_k(predictions: dict[str, list[str]], gold: dict[str, str], k: int = 10) -> float:
    hits = 0
    for qid, true_id in gold.items():
        pred = predictions.get(qid, [])[:k]
        if true_id in pred:
            hits += 1
    return hits / len(gold)


def load_predictions_json(path: str) -> dict[str, list[str]]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


if __name__ == "__main__":
    import argparse

    from data_utils import load_train_gold

    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True, help="JSON: {query_id: [item_id, ...]}")
    ap.add_argument("--gold", required=True, help="val_split.json style file with item_id labels")
    ap.add_argument("--k", type=int, default=10)
    args = ap.parse_args()

    preds = load_predictions_json(args.predictions)
    gold_instances = load_train_gold(args.gold)
    gold = {inst.query_id: inst.item_id for inst in gold_instances}
    score = recall_at_k(preds, gold, k=args.k)
    print(f"Recall@{args.k} = {score:.4f} over {len(gold)} instances")
