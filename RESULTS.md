# Results Log

Source of truth for what has actually finished (background jobs on this
machine have died across session restarts; terminal scrollback is not
reliable). Val = `data/val_split.json`, 2,000 instances held out of
`train_gold.json` (products in val never appear in `train_split`).

## Kaggle leaderboard (public) vs. local val, Recall@10

| # | Method | val | Kaggle | File (`submissions/kaggle/`) |
|---|---|---|---|---|
| 1 | BM25 (`bm25s`, 5 reviews concatenated) | 0.1825 | 0.1981 | `1_bm25.csv` |
| 2 | Dense retrieval (`all-MiniLM-L6-v2`, off the shelf) | 0.3440 | 0.3569 | `2_dense.csv` |
| 3 | BM25 top-50 + LTR cross-encoder (pointwise BCE) | 0.2895 | 0.3229 | `3_bm25_ltr.csv` |
| 4 | Dense top-30 + LTR cross-encoder (pointwise BCE) | 0.3770 | 0.3951 | `4_dense_ltr.csv` |
| 5 | v2 reranker only (**with train-product exclusion**) | 0.6895 | 0.3388 | `5_v2_reranker_only.csv` |
| 6 | v2 reranker + rank fusion (**with exclusion**) | 0.7215 | 0.3539 | `6_v2_fused.csv` |
| 7 | **Fine-tuned bi-encoder, no exclusion** | 0.5730 | **0.5776** | `7_ft_dense_no_excl.csv` = `submissions/2022130213_final.csv` |
| 8 | Fine-tuned bi-encoder, with exclusion | 0.6545 | 0.3184 | `8_ft_dense_excl.csv` |

Without the exclusion, val tracks Kaggle closely (Kaggle is 0.005-0.03
higher for every method), so val is a trustworthy proxy -- except for
assumptions about how test products relate to train products, which val
cannot test by construction.

### Lesson: the train-product exclusion was wrong

Every train product is unique and no val product is in `train_split`, so
dropping train-labelled products from candidates looked like a free +8pp on
val. But that disjointness is guaranteed by how val was carved out of train,
not evidence about test. Rows 7 vs 8 isolate it: same model, exclusion only,
0.578 -> 0.318 on Kaggle. The exclusion removes ~45% of correct answers,
i.e. roughly half of the test products also have a train instance.
A nearest-train-query similarity test (`analysis/overlap.py`) did *not*
detect this overlap (test and val distributions are identical), so
review-quintuple similarity is not sensitive to "same product, different
reviews".

Implication: for ~half of test queries, five *other* reviews of the correct
product (and its item_id) are already in `train_gold.json`. Using train
reviews as a retrieval memory is the largest unused signal.

## Candidate recall on val, no exclusion (`analysis/cand_table.py`)

| Retriever | R@10 | R@50 | R@100 | R@200 | R@500 |
|---|---|---|---|---|---|
| Dense, off the shelf | 0.3440 | 0.6040 | 0.7350 | 0.8290 | 0.9110 |
| Dense, fine-tuned (v2 bi-encoder) | 0.5730 | 0.8090 | 0.8955 | 0.9430 | 0.9820 |
| BM25 | 0.1825 | 0.3780 | 0.4800 | 0.6065 | 0.7315 |

At @200 only 52/2000 golds are found by the base model but missed by the
fine-tuned one (280 the other way); unions with base dense or BM25 at a
fixed budget do not beat fine-tuned dense alone. Candidates are no longer
the bottleneck.

## Existing v2 reranker over fine-tuned dense candidates (`analysis/rerank_depth.py`, full val, GPU)

| Depth | Dense only | Reranker only | Fused w=1.0 | Rescue (CE only) | Loss (CE only) |
|---|---|---|---|---|---|
| 30 | 0.5730 | 0.6070 | 0.6240 | 212/327 (65%) | 144/1146 (13%) |
| 50 | 0.5730 | 0.6045 | 0.6275 | 242/472 (51%) | 179/1146 (16%) |
| 100 | 0.5730 | 0.5890 | 0.6345 | 255/645 (40%) | 223/1146 (19%) |
| 200 | 0.5730 | 0.5720 | 0.6350 | 244/740 (33%) | 246/1146 (21%) |

Rescue = gold at dense rank 11..K ends in the final top-10; loss = gold in
dense top-10 pushed out. The reranker alone drops too many already-correct
answers, and gets worse as depth grows. Fusion with the dense rank limits the
damage (best val 0.635 at depth 100-200). This reranker was trained on
hybrid+exclusion top-50 candidates with 7 random negatives -- a mismatch with
fine-tuned-dense top-200 candidates.

## Model provenance (honor code)

Checked model cards: `all-MiniLM-L6-v2` and `all-mpnet-base-v2` (same 32
training sets, none Amazon), `cross-encoder/ms-marco-MiniLM-L-6-v2` and
`-L-12-v2` (MS MARCO only). No Amazon product data.

## Known infra issues

- `rank_bm25` was ~10s/query on the 50k catalog -- replaced with `bm25s`.
- `CrossEncoder.fit()` only saves a checkpoint with an evaluator +
  `save_best_model`; `ltr_finetune.py` saves explicitly.
- This laptop's CPU encodes ~5 items/s at 384 tokens (50k catalog = 2.5 h):
  anything beyond small checks goes to SageMaker (1x L4, 24 GB).
- Large JupyterLab uploads can silently truncate; check the zip size on the
  SageMaker side before unzipping.

## Next steps

1. Rerank fine-tuned-dense top-100/200 (no exclusion) with fusion on the
   test set -- expected ~0.63.
2. Retrain the reranker on negatives mined from fine-tuned-dense top-200
   (hard + mid-rank mix), keep BCE as baseline vs. listwise.
3. Add a train-review memory channel (test reviews vs. train reviews ->
   item_id), validated on a proxy track since val cannot measure it.
4. For the final model, retrain on all 20k `train_gold` instances so every
   train product is covered.
5. Report: Kaggle table above (BM25 / dense / LTR all present), the
   exclusion failure as an analysis point.
