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
| Dense + LTR cross-encoder rerank (CPU, 3k/1ep/2neg) | 0.3565 | top-20 dense-retrieval candidates (instead of BM25) -> same fine-tuning recipe, same 3k-instance scale as the first CPU baseline |
| Dense + LTR cross-encoder rerank (GPU, full 18k/2ep/4neg) | 0.3770 | same dense-candidate setup, trained on SageMaker (L4 GPU) with the full train split instead of a 3k subset |
| Dense, train products excluded (no training) | 0.4310 | every train product is unique and no val product occurs in train_split, so train-labeled products are dropped from candidates |
| Hybrid RRF(BM25, dense), train products excluded (no training) | 0.4560 | candidate ceiling: R@30 0.638, R@50 0.708, R@100 0.805 |
| Hybrid + exclusion candidates -> same GPU reranker (top-30) | 0.4830 | no retraining; only the candidates changed |
| v2: fine-tuned bi-encoder candidates (retrieval order, no rerank) | 0.6545 | MNRL, 18k pairs, 3 ep, 384 tok, 50 words/review; candidate R@30 0.8175, R@50 0.8910 |
| v2: + retrained reranker (top-50, 512 tok, all 5 reviews) | 0.6895 | `checkpoints/ce_v2`, 7 negatives, 2 ep |
| v2: + reranker/retrieval rank fusion (w=0.7) | **0.7215** | `fuse.py`, w tuned on val (10-value grid, slight optimism) -- current best, `submissions/korea-dt-08_v2_fused.csv` |

6x more training data + more epochs only moved the BM25-candidate reranker from 0.2805 -> 0.2895 (+0.009), nowhere near the 0.3780 BM25-candidate ceiling and still well below dense retrieval's 0.3440. This pointed at the **candidate generator**, not undertraining, as the bottleneck. Confirmed: swapping BM25 candidates for dense-retrieval candidates, at the *same* small training scale (3k instances, 1 epoch) that only got 0.2805 with BM25, jumped straight to 0.3565. Scaling that up the same way the BM25 variant was scaled (full 18k instances, 2 epochs, GPU) pushed it further to **0.3770** -- here, unlike the BM25 case, more data/epochs *did* help meaningfully (+0.0205), because the candidates themselves are good enough that more training actually has something to learn from. This is the current local-best method and the one to submit to Kaggle.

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
- **Dense-candidate run (CPU, small-scale)** (`checkpoints/ltr_cross_encoder_dense/`):
  same base model and recipe as the CPU run above, but candidates for both
  hard-negative mining and reranking come from `dense_retrieval.py` instead
  of `bm25_baseline.py` (`--candidate-method dense`, `N_CANDIDATES=20`,
  1 epoch, `data/train_subset.json`, 3,000 instances). Loss 282 steps,
  ~52:42 wall time, final train_loss=0.7279. Val Recall@10 = 0.3565.
- **Dense-candidate run (GPU, full-scale)** (`checkpoints/ltr_cross_encoder_dense_full/`,
  current best): same dense-candidate setup, trained on SageMaker (1x NVIDIA
  L4 24GB) on the full `data/train_split.json` (18,000 instances),
  `N_CANDIDATES=30`, `N_NEGATIVES=4`, batch_size=64, 2 epochs, fp16. Val
  Recall@10 = **0.3770**.

## Kaggle test-set predictions (19,858 queries)

| Method | Status | File |
|---|---|---|
| BM25 | done | `checkpoints/test_bm25.json` |
| Dense retrieval | done | `checkpoints/test_dense.json` |
| BM25 + LTR rerank | done, underperforms dense retrieval locally | `submissions/ltr_rerank_candidate.csv` |
| Dense + LTR rerank (GPU, full-scale) | **done -- current best local Recall@10 (0.3770), use for Kaggle submission** | `submissions/ltr_rerank_dense_full.csv` |

Dense + LTR rerank, full-scale (0.3770) is the current local-best method,
ahead of the small-scale dense+LTR run (0.3565), plain dense retrieval
(0.3440), and BM25+LTR (0.2895). `submissions/ltr_rerank_dense_full.csv` is
ready; still needs the `query_id`/filename to match the real Kaggle format
and `STUDENT_ID` set before the actual submission.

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

0. **v2 done** (`sagemaker/improve_v2.ipynb`): val 0.7215. Submit
   `submissions/2022130213_final.csv` (= `korea-dt-08_v2_fused.csv`; the
   filename uses the student ID 2022130213, the Kaggle **team name** must be
   the User ID `korea-dt-08`) (checked: 19,858 rows, 10 unique
   catalog items each, no train-labeled items). The biggest single gain was
   fine-tuning the bi-encoder (candidate R@10 0.456 -> 0.6545). The exclusion
   prior relies on dataset structure; confirm it on Kaggle and state it in
   the report.
1. ~~Try reranking dense-retrieval candidates instead of BM25's.~~ Done --
   0.3565 at small scale, confirms BM25 candidate generation was the
   bottleneck (see analysis above `candidates.py`).
2. ~~Scale the dense-candidate LTR run up (full data, GPU).~~ Done --
   0.3770, current local best. `submissions/ltr_rerank_dense_full.csv` is
   the candidate Kaggle submission.
3. Set `STUDENT_ID` / Kaggle team name from `User_IDs.xlsx`, regenerate/rename
   the submission CSV accordingly, and double-check its column format against
   the real Kaggle sample submission (see note at top of `predict.py`).
4. Submit `submissions/ltr_rerank_dense_full.csv` (renamed as needed) to Kaggle.
5. Write up the 8-page report (results table now has all required methods +
   the candidate-generator bottleneck as case-study material, including this
   scale-up confirming more data helps once candidates aren't the bottleneck).
