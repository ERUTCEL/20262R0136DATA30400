# Report Notes

Raw material for the 8-page report: what was tried, why, what happened, in
order. Numbers are Recall@10; "val" = 2,000 instances held out of
`train_gold.json` (`src/split.py`, seed 42), "Kaggle" = public leaderboard.
Up-to-date tables live in `RESULTS.md`.

## 1. Data facts worth stating

- Catalog: 50,000 products (title, store, features, description). Title
  always present (median 19 words); features 97% present (median 119 words);
  **description empty for 39.7%**; store usually one word.
- train_gold: 20,000 instances x 5 reviews, with item_id and category_path
  (500 leaf categories, all used). **Every train product is distinct.**
- test: 19,858 instances x 5 reviews. Review fields: text, rating,
  helpful_vote, verified_purchase, timestamp. Train and test reviews look
  alike (median ~50 words/review, mean rating 4.0, 89% verified).
- Concatenated 5 reviews: mean 390 words, median 297 -- longer than the
  256-token window of MiniLM, so naive concatenation silently drops reviews
  3-5.
- The exclusion experiment in Section 4 supports train/test product overlap.
  The proportion of test products seen in training is unknown.
- Only review `text` is used so far; rating/votes/verified/timestamp and
  category labels are unused.

## 2. Methods, in the order they were tried

### 2.1 BM25 (required baseline)
- Corpus = title + store + features + description; query = 5 reviews
  concatenated; lowercase alphanumeric tokens.
- `rank_bm25` took ~10 s/query on 50k documents (pure-Python scoring), too
  slow for ~40k queries; switched to `bm25s` (sparse-matrix scoring),
  ~75 ms/query.
- val 0.1825, Kaggle 0.1981.

### 2.2 Dense retrieval (required baseline)
- `sentence-transformers/all-MiniLM-L6-v2`, cosine similarity, catalog
  embeddings cached. Query = 5 reviews concatenated (truncated at 256 tokens).
- val 0.3440, Kaggle 0.3569. Nearly 2x BM25: reviews describe usage and
  experience ("fits my condo bathroom", "colors are true") rather than the
  catalog's spec vocabulary, so lexical overlap is weak.
- Encoding each review separately and averaging: +0.003 only.

### 2.3 Learning-to-rank cross-encoder (required)
- `cross-encoder/ms-marco-MiniLM-L-6-v2`, pointwise BCE: (reviews, gold
  product) = 1, (reviews, hard negative from the candidate list) = 0.
- On BM25 candidates: 3k instances / 1 epoch / 2 negatives (CPU) 0.2805;
  full 18k / 2 epochs / 4 negatives (GPU) 0.2895, Kaggle 0.3229.
  6x the data gave +0.009 -> not undertrained. BM25 top-50 contains the gold
  only 37.8% of the time, and plain dense retrieval (0.344) already beats
  BM25+LTR. **Candidate generation was the bottleneck.**
- Same recipe on dense candidates: 3k 0.3565; full 18k 0.3770, Kaggle
  0.3951. Here more data did help (+0.02) because the candidates contain the
  answer more often.
- CPU speed issue: uncapped pairs (~600 words) made training ~29 s/step;
  capping to 256 tokens + using all CPU threads gave 3.2x.
- Pitfall: `CrossEncoder.fit()` (this sentence-transformers version) does
  not save a checkpoint unless an evaluator with `save_best_model` is given;
  a 78-minute run was lost before adding an explicit `model.save()`.

### 2.4 Fine-tuning the bi-encoder (largest single gain)
- `biencoder_finetune.py`: MultipleNegativesRankingLoss (InfoNCE) on 18k
  (reviews, product) pairs; batch 64 -> 63 in-batch negatives + 1 hard
  negative per query mined from the base model's top-30; 3 epochs; fp16;
  max_seq_length 384; **each review clipped to its first 50 words and the 5
  joined with " | "** so all five fit (query format saved next to the model
  so inference matches training).
- val 0.3440 -> **0.5730**, Kaggle **0.5776**.
- Candidate recall (val, `analysis/cand_table.py`):

  | Retriever | R@10 | R@50 | R@100 | R@200 | R@500 |
  |---|---|---|---|---|---|
  | dense, base | 0.344 | 0.604 | 0.735 | 0.829 | 0.911 |
  | dense, fine-tuned | 0.573 | 0.809 | 0.896 | 0.943 | 0.982 |
  | BM25 | 0.183 | 0.378 | 0.480 | 0.607 | 0.732 |

  Fine-tuning improves every depth, not just the top 10. At @200, 52 golds
  are found only by the base model vs. 280 only by the fine-tuned one;
  unioning base dense or BM25 into the pool at a fixed size does not help.

### 2.5 Reranking fine-tuned dense candidates
- v2 reranker (`checkpoints/ce_v2`): same base cross-encoder, BCE, 7
  negatives, 2 epochs, 512 tokens, 50 words/review. (It was trained on
  hybrid+exclusion candidates -- see 2.6.)
- Rescue/loss analysis on val (`analysis/rerank_depth.py`): rescue = gold at
  retrieval rank 11..K ends in the final top 10; loss = gold already in the
  retrieval top 10 is pushed out.

  | Depth | Dense | Reranker only | Fused (w=1) | Rescue (CE) | Loss (CE) |
  |---|---|---|---|---|---|
  | 30 | 0.573 | 0.607 | 0.624 | 65% | 13% |
  | 100 | 0.573 | 0.589 | 0.635 | 40% | 19% |
  | 200 | 0.573 | 0.572 | 0.635 | 33% | 21% |

  The reranker rescues many golds but also drops many that retrieval already
  had, and gets worse with depth. Rank fusion
  `1/(60+rank_CE) + w/(60+rank_dense)` keeps most of both (best ~0.635).
  BCE scores are not calibrated probabilities, so ranks rather than raw
  scores are fused.

### 2.6 Failure: excluding train products (important for the discussion)
- Observation: all 20,000 train products are distinct and no val product
  occurs in train_split. Dropping train-labelled products from the
  candidates raised val from 0.347 to 0.431 (dense) and the full v2 system
  to **0.7215 on val**.
- Kaggle: v2 scored **0.3539**. Isolating with the same fine-tuned
  bi-encoder: no exclusion 0.5776 vs. exclusion **0.3184**.
- Why val was misleading: val was carved out of train, so "val products are
  never train products" holds by construction and says nothing about test.
  The public score dropped by 44.9% relative to the unfiltered ranking.
  Filtering also promotes alternative candidates, so the overlap rate cannot be read off this drop.
- A similarity-based overlap check (nearest-train-query cosine for test vs.
  val, `analysis/overlap.py`) showed identical distributions and failed to
  detect the overlap: five other reviews of the same product are not
  measurably closer than reviews of similar products at the instance level.
- Lesson: a validation split can only test assumptions it does not bake in;
  structural priors about the test set need a direct test (here, two Kaggle
  submissions differing only in that prior).

### 2.7 v4: reranking fine-tuned-dense candidates with fusion (Kaggle 0.65132)
- Pipeline: fine-tuned bi-encoder top-100 (no train-product exclusion) ->
  v2 cross-encoder scores each pool once -> weighted rank fusion with the
  dense rank. Val 0.6355 vs. dense alone 0.5730; Kaggle 0.65132 vs. 0.5776.
- Train-review memory (dense and BM25 over train reviews -> item_id) was
  added as extra pool/rank channels. Tuned on a proxy split (half of val gets
  2 reviews in memory), it got weight 0: mem_dense alone 0.217 and mem_bm25
  0.0865 Recall@10 on the proxy, far below dense (0.4625). Honest reading:
  this memory design did not help; it does not prove the real test overlap
  is useless, because the proxy gives memory only 2 reviews per product.
- Pool recall ceiling (val) is 0.8955, so the reranker/fusion still leaves
  ~26pp on the table.

### 2.8 v5: retrained listwise reranker (negative result, val 0.6265)
- Setup: same pools as v4 (fine-tuned dense top-100, no exclusion). New
  `ms-marco-MiniLM-L-6-v2` cross-encoder trained listwise (1 positive + 7 hard
  negatives from the fine-tuned dense top-50 + 2 in-batch negatives), 2 epochs
  on all 18k `train_split` queries, batch 4, max length 384 (batch 8 / length
  512 ran out of memory on a 15 GB T4: 80 pairs x 512 tokens).
- Result on val: reranker alone 0.5780 (v2: 0.5765), fused 0.6265 (v4: 0.6355).
  Not submitted. A 4,000-query / 1-epoch Colab pilot had already shown the same
  picture (fused 0.630 vs 0.632 on 500 val queries).
- Interpretation: matching the training negatives to the inference pools and
  switching to a listwise loss did not move the reranker; a 6-layer MiniLM
  cross-encoder seems to saturate around 0.58 alone. The gain over dense comes
  mostly from fusing the two rankings, so capacity (a larger reranker) or a
  better first stage is the next lever, not more tuning of this model.

### 2.9 In progress / not yet evaluated
- Train-review memory (`src/memory.py`): when test products have
  train reviews, match the query's reviews against train reviews (dense
  with the fine-tuned encoder, and BM25) and add those item_ids as a channel.
  Validated with a proxy split (`src/make_proxy.py`: half of val gets 2
  reviews in memory, queries use the other 3).
- Listwise reranker loss (softmax over 1 positive + 7 hard + 2 in-batch
  negatives, `ltr_finetune.py --loss listwise`): implemented and
  smoke-tested, not evaluated.
- Larger bi-encoder `all-mpnet-base-v2`: planned. `ms-marco-MiniLM-L-12-v2`
  rejected: same MS MARCO score as L6 (74.31 vs 74.30 NDCG@10) at half speed.

### 2.10 v7 bi-encoder recipe (`src/biencoder_v7.py`) and the final ensemble
- Custom contrastive loop: symmetric InfoNCE (scale 20), same-category batches
  (8 instances per fine category), one hard negative re-mined with the current
  model, review augmentation (shuffled order, random 50-word windows),
  review<->review loss (3 vs 2 reviews of a product), gradient cache so large
  encoders train at batch 64 on a 24 GB L4.
- Arms (val R@10 with inverted softmax): B MiniLM 0.647, D MPNet 0.715,
  E RoBERTa-large 0.709, F = E continued 0.7065.
- Inverted softmax over the test query bank (beta 20, alpha 0.5): one-to-one
  prior, B 0.6275 -> 0.647 on val, Kaggle 0.669.
- Train-review memory (lam 0.5, tau 0.48): Kaggle 0.669 -> 0.714 for arm B.
- Ensembles (val / Kaggle): B+C 0.7145 / 0.77127, B+D 0.732 / 0.78688,
  B+D+E 0.752 / 0.80179, **B+D+E+F 0.7535 / 0.80471 (final)**.
  Ensembling different backbones helps; continued checkpoints of the same
  backbone (C with D) add little.

### 2.11 Negative results after the final recipe (for the discussion)
- Cross-encoder reranker over the ensemble top-50 (`src/rerank_ce.py`,
  ms-marco-electra-base, listwise): the run failed on SageMaker; not used.
- Sparse Sinkhorn (iterated inverted softmax): val 0.752 -> 0.82, Kaggle
  0.796-0.76 (worse). Claim post-processing: written, not scored.
- BM25 fused into the ensemble: val unchanged (0.752 at best).
- Lesson: val products never have a train instance while some test
  products do, so one-to-one post-processing tuned on val does not transfer;
  model improvements (training, ensembling) moved val and Kaggle together.

### 2.12 Case study material
`analysis/case_study.py` -> `analysis/case_study.txt` (local output only, 18k B/D/E/F validation ensemble, no
memory): 311 confident successes, 260 near misses (gold rank 11-30), 28 far
misses (rank > 200) out of 2,000.
- Success TR00577 (shower curtain): "shabby chic", "ruffle", "84-inch",
  "cream" in the reviews match title/features of the gold I19498; margin 0.11.
- Success TR03207 (spatula): "Melamine" (rare, specific word) plus "pancake",
  "large surface" identify Ram-Pro melamine turner I49572.
- Near miss TR04729 (saucepan, rank 11): top-1/2 are other Circulon pans;
  reviews say brand and "saucepan" but not the straining lid/3 quart detail
  -> same-brand variant confusion.
- Near miss TR11302 (lunch bag, rank 18): reviews are generic ("spacious",
  "durable", "compartments"); dozens of insulated lunch bags fit equally.
- Far miss TR00413 (coffee table, rank 380): predictions are end tables with
  shelves; reviews talk about assembly, not the distinguishing features.

## 3. Setup / reproducibility details
- Seeds: `random`, `numpy`, `torch`, `torch.cuda` = 42 (`config.set_seed`).
- GPU: AWS SageMaker notebook, 1x NVIDIA L4 (24 GB), fp16.
- Model provenance (honor code): `all-MiniLM-L6-v2`, `all-mpnet-base-v2` and
  `all-roberta-large-v1` list their training datasets on the model cards, none
  from Amazon (re-checked 2026-12-03); `ms-marco-MiniLM-L-6/L-12` and
  `ms-marco-electra-base` trained on MS MARCO only.
- No LLM API calls.

## 4. Still to produce for the report
- Pipeline figure of the final system.
- Final Kaggle table (all required methods are already submitted: see
  `RESULTS.md`).
- Case studies from val dumps: one success (e.g. gold rescued from rank
  >10 by the reranker or memory) and one failure (e.g. confusion between
  near-identical variants of the same product line), with the review details
  that helped or misled.
- 1-2 sentences on the tropical floral shower curtain (assignment PDF,
  Figure 1) creating a relaxing bathroom atmosphere.

## File 77 (2026-12-17) — public leaderboard evidence for the final revision

| File | Encoders | Review metadata | Public Recall@10 |
|---|---|---|---:|
| 69 | B, D, E, F | Date proximity and overlap | 0.84640 |
| 76 | B20, D20, E, F | Same as 69 | 0.84590 |
| 77 | B20, D20, E, F | Equal blend of the date rule and a learned date/helpful-vote score | **0.86514** |

Only MiniLM and MPNet were refit on all 20,000 labelled products. Both ran for eight epochs. The two RoBERTa encoders retained their development weights. No independent validation score is available for this refit. The original 2,000 validation products entered training.

Files 76 and 77 share the encoders, weights (0.3, 0.3, 0.2, 0.2), shortlists and capacity correction. The metadata change raised public Recall@10 by 1.924 percentage points. The net gain over file 69 was 1.874 points. This comparison does not isolate the contribution of helpful votes alone. The classifier also changes how the dates are represented and scored.

For the 50 shortlisted training products per query, mix the fixed date and threshold terms equally with 0.05 times the clipped log likelihood ratio minus 0.225. Keep the review cosine term and recompute the capacity penalty. The classifier used 18,000 positive pairs and 72,000 within-category negatives. See FULL20_LOG.md for the 3-versus-2 proxy, limitations and CSV digests. The submitted file has SHA-256 efd866976a980994d5369cc5c272f16bc9f7b48504229e30e97462c1d6d30bfb.

## File 78 and E20 comparison (2026-12-17)

The same shortlist gave public Recall@10 of 0.86514, 0.86554 and 0.86383 at 50%, 75% and 100% learned evidence. File 78 gained 1.964 percentage points over file 76 and 1.914 over file 69. The 0.040-point gap over file 77 is small. The comparison changes the entire metadata correction, including date features. It does not identify the effect of helpful votes alone.

File 78 retained the original E and F encoders. The E20 experiment replaces E alone and keeps the 75% blend. Keep its result separate from the 18k validation analysis and the file 78 public score.

E20 mean training loss fell from 2.5340 to 1.6251 over four epochs on all 20,000 products. The unordered top-ten set changed for 9,120 of 19,858 queries relative to file 78 (45.93%). This measures prediction changes only. Measuring the effect on Recall@10 requires a public score for the E20 CSV. The run had no held-out validation set.

### File 81 public result (2026-12-17, 23:19 KST)

Replacing E with E20 raised public Recall@10 from 0.86554 to 0.86735 (+0.181 percentage points). B20, D20, the original F, all four weights and the 75% date/vote blend stayed fixed. The submission archive and current final CSV match the E20 comparison digest in FULL20_LOG.md. Use the five-digit scores to compute the difference before rounding the table entries to 0.8655 and 0.8674. File 81 is the reference for testing a later replacement of F alone.

### F20 training (2026-12-18 KST)

F20 continued from E20 for four epochs on 20,000 products at a learning rate of 1e-5. Mean training loss was 1.4150, 1.2875, 1.2713 and 1.3140. The final checkpoint was saved and embedding export began at 00:56:49. The third epoch had the lowest training loss. There was no held-out split for selecting an epoch. For comparison with file 81, keep B20, D20 and E20, the 0.3/0.3/0.2/0.2 weights and the 75% date/vote blend fixed and replace the original F with F20.

### Interpretation of the three-model candidates (2026-12-18)

The 75% variant reallocates the original F weight to E20. Compared with file 81, the unordered set of ten recommendations changed for 11,201 of 19,858 queries. This measures prediction differences only. A controlled test of F20 still requires its verified export and the 0.3/0.3/0.2/0.2 weights used for file 81. The AWS startup denial gives no evidence about the cause of the stop or the amount of GPU time left.

### Gap calibration and generalization (2026-12-18)

The full calibration rescued 47 queries and lost 25. Recall rose from 0.807 to 0.853 on the 1,000 queries with a matching memory and fell from 0.661 to 0.637 on the other 1,000. A constant offset with the same average memory allocation achieved 0.7410. The reference used the same shortlist and capacity correction. Calibration excluded missing targets during fitting and counted them as misses in evaluation. Several methods were explored on the same folds. The 3-vs-2 proxy uses older encoders, while the 5-vs-5 predictions use file 81 models. Do not add these gains to the public score.

In full20/competition81.json the sensitivity keys encode vote blend and memory-score offset. Entries give correct counts [total, with memory, without memory] for reference, half blend, full calibration and fixed share, in that order. These nine perturbations reuse the same queries.

### Removing the original F (public results, 2026-12-18)

File 81 to 82 held the 75% blend fixed and reallocated F's 0.2 to E20. Recall@10 fell by 0.403 percentage points (0.86735 to 0.86332). File 82 to 83 kept those three encoders and reduced the blend to 50%, losing another 0.080 points (0.86252). Only the first comparison isolates the F-to-E20 reallocation. Neither comparison evaluates F20 or the gap variants.

### Public comparison of query-specific allocation (files 84–86)

File 85 preserved the average number of training products per query (3.9801). Its top-ten sets differed from file 81 for 10,155 queries, and public Recall@10 rose from 0.86735 to 0.87108 (+0.373 percentage points). File 84 averaged 4.4422 training products and scored 0.86514. File 86 averaged 4.9675 and scored 0.86061 despite leading on the local proxy. The comparison of 85 and 86 isolates the common offset (+1.047 percentage points). The selected CSV matches file 85 byte for byte.

### Mean number of training products in the top ten (2026-12-18)

With the four encoders and the 75% date and vote blend held fixed, only the common offset on training products changed. Mean counts of 3.98, 3.50, 3.20 and 2.60 scored 0.87108, 0.87571, 0.87742 and 0.87712 on the public leaderboard. File 88 gained 0.634 percentage points over file 85 and led file 89 by 0.030 points. It changed the top-ten sets for 11,661 of 19,858 queries relative to file 85. The selected CSV matches the archived file 88.

The 3-vs-2 proxy at a target of 3.98 gave 1,486 hits out of 2,000. The earlier 0.7390 result used the proxy’s own reference mean of 3.1125. Test file 85 used 3.9801. Comparisons on the public leaderboard guided selection and do not establish private performance.

From the repository root, reuse the cache from cache81.py and the coefficients from competition81.json. The first command runs five-fold validation on the original split. The second builds the test candidates. The tuning script verifies that files 81, 85 and 86 reproduce exactly before writing test variants.

```bash
python full20/tune85.py . full20/proxy85.json
python full20/tune85.py . full20/slots85.json --cache full20/cache81.npz --targets 3.50 3.20 3.80 2.60 2.80
```

### Independent CPU reproduction of file 88 (2026-12-18)

The scoring run rebuilt the 18k/2k split and the score cache from the course files and released embeddings. It reused the fitted coefficients in `full20/competition81.json`. With Python 3.10.5, NumPy 2.2.6, SciPy 1.15.3 and scikit-learn 1.7.2, the output matched the archived file 88 byte for byte. A separate run of stage 9 used this new cache and the archived reference file 69. The test verifies scoring from exported embeddings. It does not test GPU retraining or measure private Recall@10.
