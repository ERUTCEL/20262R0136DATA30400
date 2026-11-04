"""Train-review memory: match a query's reviews against labelled review instances.

Kaggle showed that roughly half of the test products also have a train
instance, so five other reviews of the answer -- written in the same
register as the query -- already sit in train_gold.json with their item_id.
Each labelled instance becomes one memory entry; a query is scored against
every entry and the entries' item_ids are returned in rank order.
"""
from typing import Literal

import torch
from sentence_transformers import SentenceTransformer

import bm25_baseline
import dense_retrieval
from data_utils import ReviewInstance


def _dedupe(ids: list[str], k: int) -> list[str]:
    return list(dict.fromkeys(ids))[:k]


def _dense(entries, queries, k, model_name):
    model = SentenceTransformer(model_name)
    wpr = dense_retrieval.query_words_per_review(model_name)
    item_ids = [e.item_id for e in entries]
    E = torch.tensor(
        model.encode([e.to_text(wpr) for e in entries], batch_size=128, normalize_embeddings=True, show_progress_bar=True)
    )
    out = {}
    for s in range(0, len(queries), 256):
        batch = queries[s : s + 256]
        Q = torch.tensor(model.encode([q.to_text(wpr) for q in batch], batch_size=128, normalize_embeddings=True))
        top = torch.topk(Q @ E.T, k=min(2 * k, len(entries)), dim=1).indices.tolist()
        for q, row in zip(batch, top):
            out[q.query_id] = _dedupe([item_ids[i] for i in row], k)
    return out


def _bm25(entries, queries, k):
    import bm25s

    retriever = bm25s.BM25()
    retriever.index([bm25_baseline.tokenize(e.to_text()) for e in entries])
    raw = bm25_baseline.rank_instances(retriever, [e.item_id for e in entries], queries, k=min(2 * k, len(entries)))
    return {qid: _dedupe(ids, k) for qid, ids in raw.items()}


def memory_rank(
    entries: list[ReviewInstance],
    queries: list[ReviewInstance],
    method: Literal["dense", "bm25"],
    k: int,
    dense_model: str = dense_retrieval.DEFAULT_MODEL,
) -> dict[str, list[str]]:
    if method == "dense":
        return _dense(entries, queries, k, dense_model)
    if method == "bm25":
        return _bm25(entries, queries, k)
    raise ValueError(f"unknown memory method: {method!r}")
