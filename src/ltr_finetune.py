"""Fine-tune a cross-encoder reranker with a learning-to-rank objective.

A candidate generator proposes N candidates per training instance; the
true product is the positive and a sample of the rest are hard negatives
(products the retriever confuses with the answer -- exactly the mistakes
Recall@10 punishes). Two objectives:

- `bce` (pointwise): each (query, product) pair scored independently with
  binary cross-entropy.
- `listwise`: each query's positive and its hard negatives (plus a few
  in-batch positives of other queries) are scored together and a softmax
  cross-entropy pushes the positive to the top of that list
  (CrossEncoder MultipleNegativesRankingLoss / InfoNCE).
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
LISTWISE_IN_BATCH_NEGATIVES = 2


def build_groups(
    train_path: str,
    n_candidates: int = N_CANDIDATES,
    n_negatives: int = N_NEGATIVES,
    candidate_method: str = "bm25",
    dense_model: str = dense_retrieval.DEFAULT_MODEL,
    words_per_review: int | None = None,
) -> list[tuple[str, str, list[str]]]:
    """(query_text, positive_text, [negative_text x n_negatives]) per training instance."""
    catalog = load_catalog()
    instances = load_train_gold(train_path)
    rng = random.Random(SEED)

    candidates_by_query = generate_candidates(candidate_method, instances, k=n_candidates, dense_model=dense_model)

    groups = []
    for inst in tqdm(instances, desc="Mining hard negatives"):
        negatives = [cid for cid in candidates_by_query[inst.query_id] if cid != inst.item_id]
        rng.shuffle(negatives)
        groups.append(
            (
                inst.to_text(words_per_review),
                catalog[inst.item_id].to_text(),
                [catalog[cid].to_text() for cid in negatives[:n_negatives]],
            )
        )
    return groups


def train_bce(model: CrossEncoder, groups, args):
    examples = []
    for query, pos, negs in groups:
        examples.append(InputExample(texts=[query, pos], label=1.0))
        examples.extend(InputExample(texts=[query, neg], label=0.0) for neg in negs)
    print(f"built {len(examples)} training pairs")
    loader = DataLoader(examples, shuffle=True, batch_size=args.batch_size)
    model.fit(train_dataloader=loader, epochs=args.epochs, warmup_steps=100, output_path=args.out, use_amp=args.fp16)


def train_listwise(model: CrossEncoder, groups, args):
    from datasets import Dataset
    from sentence_transformers.cross_encoder import CrossEncoderTrainer, CrossEncoderTrainingArguments
    from sentence_transformers.cross_encoder.losses import MultipleNegativesRankingLoss

    n_neg = min(len(negs) for _, _, negs in groups)
    columns = {"query": [g[0] for g in groups], "positive": [g[1] for g in groups]}
    for j in range(n_neg):
        columns[f"negative_{j + 1}"] = [g[2][j] for g in groups]
    dataset = Dataset.from_dict(columns)
    print(f"built {len(dataset)} listwise groups (1 positive + {n_neg} hard + {LISTWISE_IN_BATCH_NEGATIVES} in-batch negatives)")

    training_args = CrossEncoderTrainingArguments(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        learning_rate=2e-5,
        warmup_ratio=0.1,
        fp16=args.fp16,
        seed=SEED,
        save_strategy="no",
        logging_steps=100,
        report_to="none",
    )
    trainer = CrossEncoderTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        loss=MultipleNegativesRankingLoss(model, num_negatives=LISTWISE_IN_BATCH_NEGATIVES),
    )
    trainer.train()


def main():
    set_seed()
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True, help="train_split.json (or full train_gold.json)")
    ap.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    ap.add_argument("--loss", choices=["bce", "listwise"], default="bce")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=32, help="pairs (bce) or query groups (listwise) per step")
    ap.add_argument("--n-candidates", type=int, default=N_CANDIDATES)
    ap.add_argument("--n-negatives", type=int, default=N_NEGATIVES)
    ap.add_argument("--candidate-method", choices=["bm25", "dense", "hybrid"], default="bm25")
    ap.add_argument("--dense-model", default=dense_retrieval.DEFAULT_MODEL)
    ap.add_argument("--words-per-review", type=int, default=0, help="0 = full concatenation")
    ap.add_argument("--max-length", type=int, default=CROSS_ENCODER_MAX_LENGTH)
    ap.add_argument("--fp16", action="store_true", help="mixed precision (CUDA only)")
    ap.add_argument("--out", default=f"{CKPT_DIR}/ltr_cross_encoder")
    args = ap.parse_args()

    groups = build_groups(
        args.train,
        n_candidates=args.n_candidates,
        n_negatives=args.n_negatives,
        candidate_method=args.candidate_method,
        dense_model=args.dense_model,
        words_per_review=args.words_per_review or None,
    )

    model = CrossEncoder(args.base_model, num_labels=1, max_length=args.max_length)
    if args.loss == "bce":
        train_bce(model, groups, args)
    else:
        train_listwise(model, groups, args)
    # CrossEncoder.fit's SaveModelCallback only saves on_evaluate with an
    # evaluator + save_best_model=True (unlike SentenceTransformer.fit, it
    # does NOT save after training otherwise) -- save explicitly.
    model.save(args.out)
    dense_retrieval.save_query_format(args.out, args.words_per_review, max_length=args.max_length)
    print(f"saved fine-tuned reranker -> {args.out}")


if __name__ == "__main__":
    main()
