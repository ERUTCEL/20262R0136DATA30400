"""Dense bi-encoder retrieval baseline.

Encodes catalog metadata and review text with a pretrained sentence
embedding model (not fine-tuned on Amazon data, per the honor code) and
ranks products by cosine similarity. Catalog embeddings are cached to
checkpoints/ since re-encoding 50k products is the slow part.
"""
import argparse
import json
import os

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from config import CATALOG_PATH, CKPT_DIR, TOP_K, set_seed
from data_utils import load_catalog, load_test_queries, load_train_gold

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


QUERY_FORMAT_FILE = "query_format.json"


def save_query_format(model_dir: str, words_per_review: int, **extra) -> None:
    with open(os.path.join(model_dir, QUERY_FORMAT_FILE), "w", encoding="utf-8") as f:
        json.dump({"words_per_review": words_per_review, **extra}, f)


def load_query_format(model_dir: str) -> dict:
    path = os.path.join(model_dir, QUERY_FORMAT_FILE)
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def query_words_per_review(model_name: str):
    """Query formatting a fine-tuned model was trained with (None = full concat)."""
    return load_query_format(model_name).get("words_per_review") or None


def cache_name_for(model_name: str) -> str:
    if model_name == DEFAULT_MODEL:
        return "catalog_emb.npy"
    slug = os.path.normpath(model_name).replace(os.sep, "_").replace("/", "_").replace(":", "")
    return f"catalog_emb_{slug}.npy"


def encode_catalog(model: SentenceTransformer, catalog_path: str = CATALOG_PATH, cache_name: str = "catalog_emb.npy"):
    cache_path = os.path.join(CKPT_DIR, cache_name)
    ids_path = cache_path.replace(".npy", "_ids.json")
    if os.path.exists(cache_path) and os.path.exists(ids_path):
        embs = np.load(cache_path)
        with open(ids_path, "r", encoding="utf-8") as f:
            item_ids = json.load(f)
        return embs, item_ids

    catalog = load_catalog(catalog_path)
    item_ids = list(catalog.keys())
    texts = [catalog[iid].to_text() for iid in item_ids]
    embs = model.encode(texts, batch_size=128, show_progress_bar=True, normalize_embeddings=True)
    os.makedirs(CKPT_DIR, exist_ok=True)
    np.save(cache_path, embs)
    with open(ids_path, "w", encoding="utf-8") as f:
        json.dump(item_ids, f)
    return embs, item_ids


def rank_instances(
    model, catalog_embs, item_ids, instances, k: int = TOP_K, batch_size: int = 64, words_per_review=None
):
    predictions = {}
    catalog_t = torch.tensor(catalog_embs)
    for start in tqdm(range(0, len(instances), batch_size), desc="Dense scoring"):
        batch = instances[start : start + batch_size]
        texts = [inst.to_text(words_per_review) for inst in batch]
        q_embs = model.encode(texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False)
        q_t = torch.tensor(q_embs)
        sims = q_t @ catalog_t.T
        top_vals, top_idx = torch.topk(sims, k=k, dim=1)
        for inst, idx_row in zip(batch, top_idx):
            predictions[inst.query_id] = [item_ids[i] for i in idx_row.tolist()]
    return predictions


def main():
    set_seed()
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--is-test", action="store_true")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    args = ap.parse_args()

    model = SentenceTransformer(args.model)
    catalog_embs, item_ids = encode_catalog(model, cache_name=cache_name_for(args.model))

    loader = load_test_queries if args.is_test else load_train_gold
    instances = loader(args.queries)
    predictions = rank_instances(
        model, catalog_embs, item_ids, instances, words_per_review=query_words_per_review(args.model)
    )

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(predictions, f)
    print(f"wrote predictions for {len(predictions)} instances -> {args.out}")


if __name__ == "__main__":
    main()
