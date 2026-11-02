"""Fine-tune the dense bi-encoder on (reviews, product) pairs.

The off-the-shelf encoder is the candidate generator for the reranker, so
its top-k recall caps the whole pipeline. Training uses
MultipleNegativesRankingLoss: every other product in the batch is an
in-batch negative, plus one hard negative per query mined from the base
encoder's own top-k (same-looking products it currently confuses).
"""
import argparse
import random

from sentence_transformers import InputExample, SentenceTransformer, losses
from torch.utils.data import DataLoader
from tqdm import tqdm

from candidates import generate_candidates
from config import CKPT_DIR, SEED, set_seed
from data_utils import load_catalog, load_train_gold
from dense_retrieval import DEFAULT_MODEL, save_query_format

HARD_NEG_POOL = 30


def build_examples(train_path: str, base_model: str, words_per_review: int):
    catalog = load_catalog()
    instances = load_train_gold(train_path)
    rng = random.Random(SEED)
    pools = generate_candidates("dense", instances, k=HARD_NEG_POOL, dense_model=base_model)

    examples = []
    for inst in tqdm(instances, desc="Building triplets"):
        negs = [cid for cid in pools[inst.query_id] if cid != inst.item_id]
        neg = rng.choice(negs)
        examples.append(
            InputExample(
                texts=[
                    inst.to_text(words_per_review),
                    catalog[inst.item_id].to_text(),
                    catalog[neg].to_text(),
                ]
            )
        )
    return examples


def main():
    set_seed()
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--base-model", default=DEFAULT_MODEL)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-seq-length", type=int, default=384)
    ap.add_argument("--words-per-review", type=int, default=50, help="0 = full concatenation")
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--out", default=f"{CKPT_DIR}/biencoder_ft")
    args = ap.parse_args()

    examples = build_examples(args.train, args.base_model, args.words_per_review)
    print(f"built {len(examples)} triplets")

    model = SentenceTransformer(args.base_model)
    model.max_seq_length = args.max_seq_length
    loader = DataLoader(examples, shuffle=True, batch_size=args.batch_size)
    loss = losses.MultipleNegativesRankingLoss(model)
    model.fit(
        train_objectives=[(loader, loss)],
        epochs=args.epochs,
        warmup_steps=int(0.1 * len(loader) * args.epochs),
        use_amp=args.fp16,
        show_progress_bar=True,
    )
    model.save(args.out)
    save_query_format(args.out, args.words_per_review)
    print(f"saved fine-tuned bi-encoder -> {args.out}")


if __name__ == "__main__":
    main()
