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
- Inferred from Kaggle (Section 4): roughly **half of the test products also
  have a train instance**.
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
  In reality about half of test products have a train instance; the
  exclusion deleted their answers.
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
- Train-review memory (`src/memory.py`): since ~half the test products have
  train reviews, match the query's reviews against train reviews (dense
  with the fine-tuned encoder, and BM25) and add those item_ids as a channel.
  Validated with a proxy split (`src/make_proxy.py`: half of val gets 2
  reviews in memory, queries use the other 3).
- Listwise reranker loss (softmax over 1 positive + 7 hard + 2 in-batch
  negatives, `ltr_finetune.py --loss listwise`): implemented and
  smoke-tested, not evaluated.
- Larger bi-encoder `all-mpnet-base-v2`: planned. `ms-marco-MiniLM-L-12-v2`
  rejected: same MS MARCO score as L6 (74.31 vs 74.30 NDCG@10) at half speed.

## 3. Setup / reproducibility details
- Seeds: `random`, `numpy`, `torch`, `torch.cuda` = 42 (`config.set_seed`).
- GPU: AWS SageMaker notebook, 1x NVIDIA L4 (24 GB), fp16.
- Model provenance (honor code): `all-MiniLM-L6-v2` and `all-mpnet-base-v2`
  list 32 training datasets, none from Amazon; `ms-marco-MiniLM-L-6/L-12`
  trained on MS MARCO only.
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
