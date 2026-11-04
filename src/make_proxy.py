"""Proxy validation for the train-review memory channel.

val products never occur in train_split, so plain val cannot show whether
matching against known reviews helps. Proxy: every val instance is queried
with its last 3 reviews; for a seeded half of val, the first 2 reviews are
added to the memory (as if that product had a train instance). The other
half has no memory entry, mirroring test, where only some products were
seen in train. Weaker than test (3 vs 5 query reviews, 2 vs 5 memory
reviews), so report it separately from val/Kaggle.
"""
import json
import random

from config import DATA_DIR, SEED, set_seed
from data_utils import load_train_gold

MEMORY_SHARE = 0.5
N_MEMORY_REVIEWS = 2


def main():
    set_seed()
    val = load_train_gold(f"{DATA_DIR}/val_split.json")
    rng = random.Random(SEED)
    with_memory = set(rng.sample([i.query_id for i in val], int(len(val) * MEMORY_SHARE)))

    queries, memory = [], []
    for inst in val:
        queries.append({"query_id": inst.query_id, "item_id": inst.item_id, "reviews": inst.reviews[N_MEMORY_REVIEWS:]})
        if inst.query_id in with_memory:
            memory.append({"query_id": f"MEM_{inst.query_id}", "item_id": inst.item_id, "reviews": inst.reviews[:N_MEMORY_REVIEWS]})

    for name, rows in [("proxy_queries", queries), ("proxy_memory", memory)]:
        with open(f"{DATA_DIR}/{name}.json", "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False)
        print(f"wrote {len(rows)} rows -> {DATA_DIR}/{name}.json")
    with open(f"{DATA_DIR}/proxy_groups.json", "w", encoding="utf-8") as f:
        json.dump(sorted(with_memory), f)


if __name__ == "__main__":
    main()
