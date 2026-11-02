"""Shared candidate generation (BM25, dense, or hybrid RRF), same output shape.

Used by both ltr_finetune.py (hard-negative mining) and predict.py
(reranking input) so the two always build candidates the same way.

`exclude` drops item IDs that cannot be answers: every train_gold instance
has a distinct product and val products never occur in train_split, so
products that already serve as a train label are not test targets.
"""
from collections import Counter
from typing import Iterable, Literal, Optional

import bm25_baseline
import dense_retrieval
from config import TOP_K
from data_utils import ReviewInstance, load_train_gold

RRF_K0 = 60
HYBRID_DEPTH = 200


def load_exclude_items(paths: Optional[Iterable[str]]) -> set[str]:
    out: set[str] = set()
    for p in paths or []:
        out.update(inst.item_id for inst in load_train_gold(p))
    return out


def _filtered(raw: dict[str, list[str]], exclude: set[str], k: int) -> dict[str, list[str]]:
    return {qid: [iid for iid in ids if iid not in exclude][:k] for qid, ids in raw.items()}


def _raw_k(k: int, exclude: set[str]) -> int:
    # ~40% of the catalog is excluded at most, so 3x over-fetch leaves k survivors
    return k * 3 + 50 if exclude else k


def _bm25(instances, k, exclude):
    bm25, item_ids = bm25_baseline.build_index()
    raw = bm25_baseline.rank_instances(bm25, item_ids, instances, k=_raw_k(k, exclude))
    return _filtered(raw, exclude, k)


def _dense(instances, k, exclude, dense_model):
    model = dense_retrieval.SentenceTransformer(dense_model)
    catalog_embs, item_ids = dense_retrieval.encode_catalog(model, cache_name=dense_retrieval.cache_name_for(dense_model))
    raw = dense_retrieval.rank_instances(
        model,
        catalog_embs,
        item_ids,
        instances,
        k=_raw_k(k, exclude),
        words_per_review=dense_retrieval.query_words_per_review(dense_model),
    )
    return _filtered(raw, exclude, k)


def rrf_fuse(runs: list[dict[str, list[str]]], k: int, k0: int = RRF_K0) -> dict[str, list[str]]:
    fused = {}
    for qid in runs[0]:
        scores: Counter = Counter()
        for run in runs:
            for rank, iid in enumerate(run[qid]):
                scores[iid] += 1.0 / (k0 + rank)
        fused[qid] = [iid for iid, _ in scores.most_common(k)]
    return fused


def generate_candidates(
    method: Literal["bm25", "dense", "hybrid"],
    instances: list[ReviewInstance],
    k: int = TOP_K,
    exclude: Optional[set[str]] = None,
    dense_model: str = dense_retrieval.DEFAULT_MODEL,
) -> dict[str, list[str]]:
    exclude = exclude or set()
    if method == "bm25":
        return _bm25(instances, k, exclude)
    if method == "dense":
        return _dense(instances, k, exclude, dense_model)
    if method == "hybrid":
        depth = max(k, HYBRID_DEPTH)
        return rrf_fuse([_bm25(instances, depth, exclude), _dense(instances, depth, exclude, dense_model)], k)
    raise ValueError(f"unknown candidate method: {method!r} (expected 'bm25', 'dense' or 'hybrid')")
