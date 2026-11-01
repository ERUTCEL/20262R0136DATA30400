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
| BM25 + LTR cross-encoder rerank (CPU, 3k/1ep/2neg) | 0.2805 | top-50 BM25 candidates -> fine-tuned `cross-encoder/ms-marco-MiniLM-L-6-v2` rerank |
| BM25 + LTR cross-encoder rerank (GPU, full 18k/2ep/4neg) | 0.2895 | same setup, trained on SageMaker (L4 GPU) with the full train split instead of a 3k subset |
| BM25 top-50 recall ceiling | 0.3780 | max possible Recall@10 given these BM25 candidates |
| Dense + LTR cross-encoder rerank (CPU, 3k/1ep/2neg) | **0.3565** | top-20 dense-retrieval candidates (instead of BM25) -> same fine-tuning recipe, same 3k-instance scale as the first CPU baseline |

6x more training data + more epochs only moved Recall@10 from 0.2805 -> 0.2895 (+0.009), nowhere near the 0.3780 ceiling and still well below dense retrieval's 0.3440. This pointed at the **candidate generator**, not undertraining, as the bottleneck. Confirmed: swapping BM25 candidates for dense-retrieval candidates, at the *same* small training scale (3k instances, 1 epoch) that only got 0.2805 with BM25, jumps straight to 0.3565 -- beating both BM25+LTR (even its GPU/full-data run, 0.2895) and dense retrieval alone (0.3440). This is the new local-best method and confirms the hypothesis: BM25 candidate generation was the bottleneck, not the reranker or training scale. Worth trying next: scale this up the same way the BM25 variant was scaled (more training data/epochs on GPU) to see if it pushes further past 0.3565.

## LTR fine-tuning run

- Base model: `cross-encoder/ms-marco-MiniLM-L-6-v2`
- **CPU run** (`checkpoints/ltr_cross_encoder_cpu_ep3/`): `data/train_subset.json`,
  a deterministic 3,000-instance prefix of the seeded-shuffle `train_split.json`
  (18,000 available). N_CANDIDATES=20, N_NEGATIVES=2, max_length=256 tokens
  (reviews average ~380 words / product text ~226 words), batch_size=32,
  1 epoch. CPU-only training measured ~0.57s/example, so the full 18k set
  would have taken an estimated ~14 hours -- infeasible given repeated
  session interruptions. Loss 0.81 -> 0.56 over 282 steps (~57 min).
- **GPU run** (`checkpoints/ltr_cross_encoder/`, current): same base model,
  trained on a SageMaker notebook (1x NVIDIA L4 24GB) on the **full**
  `data/train_split.json` (18,000 instances), N_CANDIDATES=30, N_NEGATIVES=4,
  batch_size=64, 2 epochs, fp16. Val Recall@10 only moved 0.2805 -> 0.2895
  despite 6x the data -- see the note above the results table; the bottleneck
  looks like BM25 candidate generation, not training scale.
- Bug fixed along the way: `CrossEncoder.fit()` in this sentence-transformers
  version does NOT save a checkpoint after training unless you pass an
  `evaluator` + `save_best_model=True` -- added an explicit `model.save()`
  call after `fit()` returns (see git log).
- Both checkpoints are gitignored (model weights); regenerate via
  `src/ltr_finetune.py` or re-run the SageMaker/Colab notebooks under
  `sagemaker/` / `colab/`.
- **Dense-candidate run** (`checkpoints/ltr_cross_encoder_dense/`): same base
  model and recipe as the CPU run above, but candidates for both hard-negative
  mining and reranking come from `dense_retrieval.py` instead of
  `bm25_baseline.py` (`--candidate-method dense`, `N_CANDIDATES=20`, 1 epoch,
  `data/train_subset.json`, 3,000 instances). Loss 282 steps, ~52:42 wall
  time, final train_loss=0.7279. Val Recall@10 = **0.3565**, a new local best
  -- see the table above and the analysis note.

## Kaggle test-set predictions (19,858 queries)

| Method | Status | File |
|---|---|---|
| BM25 | done | `checkpoints/test_bm25.json` |
| Dense retrieval | done | `checkpoints/test_dense.json` |
| BM25 + LTR rerank | done, underperforms dense retrieval locally | `submissions/ltr_rerank_candidate.csv` |
| Dense + LTR rerank | **not yet generated -- current local best (0.3565), should be the actual submission** | - |

Dense + LTR rerank (0.3565) is now the local-best method, ahead of plain
dense retrieval (0.3440) and BM25+LTR (0.2895). Next: generate its
predictions over the real test set and use those for the Kaggle submission.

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

1. ~~Try reranking dense-retrieval candidates instead of BM25's.~~ Done --
   0.3565, new local best, confirms BM25 candidate generation was the
   bottleneck (see analysis above `candidates.py`).
2. Optionally scale the dense-candidate LTR run up the same way the BM25
   variant was scaled (more training data / epochs, GPU via SageMaker or
   Colab) to see if it pushes further past 0.3565.
3. Generate the real Kaggle test-set predictions with the dense-candidate
   reranker (`src/predict.py --candidate-method dense --reranker
   checkpoints/ltr_cross_encoder_dense --is-test ...`) and submit those as
   the actual Kaggle entry.
4. Set `STUDENT_ID` / Kaggle team name from `User_IDs.xlsx` before the final
   submission filename/team name is locked in.
5. Write up the 8-page report (results table now has all required methods +
   the candidate-generator bottleneck as case-study material).
