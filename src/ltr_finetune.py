"""Fine-tune a cross-encoder reranker with a learning-to-rank objective.

Candidate generation (BM25) proposes N candidates per training instance;
the true product is the positive, the rest are hard negatives (lexically
similar but wrong -- exactly the confusions Recall@10 cares about). The
cross-encoder is trained pointwise (BCE over query-product relevance) on
these pairs, which in aggregate learns to rank the positive above the
hard negatives -- the standard pairwise/listwise-adjacent LTR setup for
reranking when only query-level relevance labels (not graded relevance)
are available.
"""
import argparse
import random

from sentence_transformers import InputExample
from sentence_transformers.cross_encoder import CrossEncoder
from torch.utils.data import DataLoader
from tqdm import tqdm

import dense_retrieval
from candidates import generate_candidates
from config import CKPT_DIR, CROSS_ENCODER_MAX_LENGTH, SEED, set_seed
from data_utils import load_catalog, load_train_gold

DEFAULT_BASE_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
N_CANDIDATES = 20
N_NEGATIVES = 2


def build_training_examples(
    train_path: str,
    n_candidates: int = N_CANDIDATES,
    n_negatives: int = N_NEGATIVES,
    candidate_method: str = "bm25",
    dense_model: str = dense_retrieval.DEFAULT_MODEL,
    words_per_review: int | None = None,
):
    catalog = load_catalog()
    instances = load_train_gold(train_path)
    rng = random.Random(SEED)

    candidates_by_query = generate_candidates(candidate_method, instances, k=n_candidates, dense_model=dense_model)

    examples = []
    for inst in tqdm(instances, desc="Mining hard negatives"):
        query_text = inst.to_text(words_per_review)
        candidate_ids = candidates_by_query[inst.query_id]

        pos_text = catalog[inst.item_id].to_text()
        examples.append(InputExample(texts=[query_text, pos_text], label=1.0))

        negatives = [cid for cid in candidate_ids if cid != inst.item_id]
        rng.shuffle(negatives)
        for neg_id in negatives[:n_negatives]:
            neg_text = catalog[neg_id].to_text()
            examples.append(InputExample(texts=[query_text, neg_text], label=0.0))
    return examples


def main():
    set_seed()
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True, help="train_split.json (or full train_gold.json)")
    ap.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--n-candidates", type=int, default=N_CANDIDATES)
    ap.add_argument("--n-negatives", type=int, default=N_NEGATIVES)
    ap.add_argument("--candidate-method", choices=["bm25", "dense", "hybrid"], default="bm25")
    ap.add_argument("--dense-model", default=dense_retrieval.DEFAULT_MODEL)
    ap.add_argument("--words-per-review", type=int, default=0, help="0 = full concatenation")
    ap.add_argument("--max-length", type=int, default=CROSS_ENCODER_MAX_LENGTH)
    ap.add_argument("--fp16", action="store_true", help="mixed precision (CUDA only)")
    ap.add_argument("--out", default=f"{CKPT_DIR}/ltr_cross_encoder")
    args = ap.parse_args()

    examples = build_training_examples(
        args.train,
        n_candidates=args.n_candidates,
        n_negatives=args.n_negatives,
        candidate_method=args.candidate_method,
        dense_model=args.dense_model,
        words_per_review=args.words_per_review or None,
    )
    print(f"built {len(examples)} training pairs")

    model = CrossEncoder(args.base_model, num_labels=1, max_length=args.max_length)
    loader = DataLoader(examples, shuffle=True, batch_size=args.batch_size)
    model.fit(train_dataloader=loader, epochs=args.epochs, warmup_steps=100, output_path=args.out, use_amp=args.fp16)
    # CrossEncoder.fit's SaveModelCallback only saves on_evaluate with an
    # evaluator + save_best_model=True (unlike SentenceTransformer.fit, it
    # does NOT save after training otherwise) -- save explicitly.
    model.save(args.out)
    dense_retrieval.save_query_format(args.out, args.words_per_review, max_length=args.max_length)
    print(f"saved fine-tuned reranker -> {args.out}")


if __name__ == "__main__":
    main()
