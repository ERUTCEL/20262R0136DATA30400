# Results Log

Running log of local (val_split, 2000 held-out train instances) and Kaggle
test-set progress for each pipeline stage. Updated as each stage finishes so
progress survives session restarts (background terminal jobs have been
getting killed by VSCode/session restarts mid-run -- this file is the
source of truth, not the terminal scrollback).

## Local val Recall@10

| Method | Recall@10 | Notes |
|---|---|---|
| Dummy (random) | - | not run; format sanity-check only |
| BM25 | **0.1825** | `bm25s`, catalog metadata as corpus, 5 reviews concatenated as query |
| Dense retrieval | **0.3440** | `sentence-transformers/all-MiniLM-L6-v2`, cosine sim, not fine-tuned on Amazon data |
| BM25 + LTR cross-encoder rerank | **0.2805** | top-50 BM25 candidates -> fine-tuned `cross-encoder/ms-marco-MiniLM-L-6-v2` rerank |
| BM25 top-50 recall ceiling | 0.3780 | max possible Recall@10 for the rerank row above -- reranker only recovers 0.2805/0.3780 = ~74% of what's reachable given these candidates. Headroom suggests the reranker is undertrained (3000 instances, 1 epoch, 2 negatives), not that BM25 candidates are the bottleneck -- trying more epochs/data next. |

## LTR fine-tuning run

- Base model: `cross-encoder/ms-marco-MiniLM-L-6-v2`
- Trained on `data/train_subset.json` -- a **deterministic 3,000-instance
  prefix** of the seeded-shuffle `train_split.json` (18,000 available),
  not the full train set. CPU-only training measured ~0.57s/example; the
  full 18k set (~5 examples/instance with 4 negatives) would take an
  estimated ~14 hours, which isn't practical given repeated session
  interruptions on this machine. This subsampling choice + the reasoning
  belongs in the report's "training process" / compute-constraints section.
- N_CANDIDATES=20 (BM25), N_NEGATIVES=2, max_length=256 tokens (reviews
  average ~380 words / product text ~226 words, so 256 tokens truncates
  but keeps cost bounded), batch_size=32, epochs=1.
- Result: loss 0.81 -> 0.56 over 282 steps (~57 min wall clock).
- Checkpoint: `checkpoints/ltr_cross_encoder/` (not committed -- gitignored
  model weights; regenerate via `src/ltr_finetune.py`).
- Bug fixed along the way: `CrossEncoder.fit()` in this sentence-transformers
  version does NOT save a checkpoint after training unless you pass an
  `evaluator` + `save_best_model=True` -- added an explicit `model.save()`
  call after `fit()` returns (see git log).

## Kaggle test-set predictions (19,858 queries)

| Method | Status | File |
|---|---|---|
| BM25 | done | `checkpoints/test_bm25.json` |
| Dense retrieval | done | `checkpoints/test_dense.json` |
| BM25 + LTR rerank (final submission) | pending (val rerank running now) | `checkpoints/val_rerank.json` -> then test |

## Known infra issues hit so far

- `rank_bm25` was ~10s/query against the 50k catalog (pure-Python inner
  loop) -- replaced with `bm25s` (sparse-matrix scoring), ~75ms/query.
- `CrossEncoder.fit()` needs `datasets` + `accelerate>=1.1.0` installed
  (not in the original requirements.txt) for its Trainer-based backend.
- This machine's background shell jobs get killed when the VSCode/Claude
  Code session restarts (observed multiple times) -- long-running jobs
  (LTR training, full-test-set reranking) need to be reconfirmed/rerun
  after any session gap, and this file + git commits are how to tell what
  actually finished vs. what silently died mid-run.

## Next steps

1. Rerun val-set reranking (`src/predict.py --queries data/val_split.json`)
   -> `checkpoints/val_rerank.json`, then `src/evaluate.py` for the third
   Recall@10 row above.
2. Rerun dense retrieval on `data/test_queries.json` -> `checkpoints/test_dense.json`.
3. Once val rerank Recall@10 looks reasonable, run `src/predict.py` on
   `data/test_queries.json --is-test` to produce the real submission CSV.
4. Submit to Kaggle, confirm STUDENT_ID / team name, then write up the report.
