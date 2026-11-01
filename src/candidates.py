"""Shared candidate-generation helper: BM25 or dense retrieval, same output shape.

Used by both ltr_finetune.py (hard-negative mining) and predict.py
(reranking input) so the two always build candidates the same way.
"""
from typing import Literal

import bm25_baseline
import dense_retrieval
from config import TOP_K
from data_utils import ReviewInstance


def generate_candidates(
    method: Literal["bm25", "dense"],
    instances: list[ReviewInstance],
    k: int = TOP_K,
) -> dict[str, list[str]]:
    if method == "bm25":
        bm25, item_ids = bm25_baseline.build_index()
        return bm25_baseline.rank_instances(bm25, item_ids, instances, k=k)
    if method == "dense":
        model = dense_retrieval.SentenceTransformer(dense_retrieval.DEFAULT_MODEL)
        catalog_embs, item_ids = dense_retrieval.encode_catalog(model)
        return dense_retrieval.rank_instances(model, catalog_embs, item_ids, instances, k=k)
    raise ValueError(f"unknown candidate method: {method!r} (expected 'bm25' or 'dense')")
