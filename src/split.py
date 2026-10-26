"""Carve a local validation split out of train_gold.json.

The Kaggle leaderboard only tells us Recall@10 on the real test set, so we
need our own held-out split to iterate quickly offline. Splitting by
query_id (not by item_id) mirrors the real test setup: distinct review
quintuples, catalog is shared.
"""
import json
import random

from config import DATA_DIR, SEED, TRAIN_GOLD_PATH, set_seed
from data_utils import load_train_gold

VAL_FRACTION = 0.1


def main():
    set_seed(SEED)
    instances = load_train_gold(TRAIN_GOLD_PATH)
    idx = list(range(len(instances)))
    random.Random(SEED).shuffle(idx)
    n_val = int(len(idx) * VAL_FRACTION)
    val_idx, train_idx = set(idx[:n_val]), set(idx[n_val:])

    def dump(path, keep_idx):
        rows = [
            {
                "query_id": inst.query_id,
                "reviews": inst.reviews,
                "item_id": inst.item_id,
                "category_path": inst.category_path,
            }
            for i, inst in enumerate(instances)
            if i in keep_idx
        ]
        with open(path, "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False)
        print(f"wrote {len(rows)} rows -> {path}")

    dump(f"{DATA_DIR}/train_split.json", train_idx)
    dump(f"{DATA_DIR}/val_split.json", val_idx)


if __name__ == "__main__":
    main()
