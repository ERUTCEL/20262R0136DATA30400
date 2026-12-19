# Results Log

## Selected results · 2026-12-19 KST

| Run | Method | Validation | Public Recall@10 |
|---|---|---:|---:|
| 1 | BM25 | 0.1825 | 0.1981 |
| 3 | BM25 top 50 + MS MARCO cross-encoder | 0.2895 | 0.3229 |
| 93 | M0, frozen MS MARCO MiniLM-L12 cosine, Kaggle 60053657 | 0.3180 | 0.33789 |
| E | Cosine / inverted softmax | 0.7070 / 0.7090 | — |
| F | Cosine / inverted softmax | 0.7035 / 0.7065 | — |
| E+F | Equal weights, cosine / inverted softmax | 0.7030 / 0.7080 | — |
| 90 | `90_roberta_E20F_v75_s320.csv` · E20/F 0.5/0.5, 75%, 3.20 | — | 0.85426 |
| 91 | `91_roberta_E20F_v75.csv` · same, no offset | — | 0.85164 |
| 92 | `92_roberta_E20EF_v75_s320.csv` · E20/E/F 0.4/0.2/0.4, 75%, 3.20 | — | 0.85406 |
| M | 18k MS MARCO MiniLM + IS | 0.6130 | — |
| M + E | 0.3 / 0.7, IS | 0.7290 | — |
| M + E + F | 0.3 / 0.4 / 0.3, IS | 0.7255 | — |
| 94 | M 0.3 / E20 0.2 / F 0.5, γ 0.50, free, 3.99 slots | — | 0.85436 |
| 95 | M 0.3 / E20 0.2 / F 0.5, γ 0.50, 3.20 slots | — | 0.85899 |
| 96 | M 0.3 / E20 0.2 / F 0.5, γ 0.75, free, 4.16 slots | — | 0.85497 |
| 97 | M 0.3 / E20 0.2 / F 0.5, γ 0.75, 3.20 slots | — | 0.86312 |
| 98 | M 0.3 / E20 0.2 / F 0.5, γ 1.00, free, 4.44 slots | — | 0.85124 |
| 99 | M 0.3 / E20 0.2 / F 0.5, γ 1.00, 3.20 slots | — | 0.86393 |
| 100 | M 0.3 / E20 0.2 / F 0.5, γ 1.00, 2.60 slots | — | 0.86735 |
| 101 | M 0.3 / E20 0.2 / F 0.5, γ 1.00, 2.80 slots | — | 0.86695 |
| 102 | M 0.3 / E20 0.2 / F 0.5, γ 1.00, 3.00 slots | — | 0.86614 |
| 103 | M 0.3 / E20 0.2 / F 0.5, γ 1.00, 3.40 slots | — | 0.86242 |
| 104 | M 0.3 / E20 0.2 / F 0.5, γ 1.00, 3.60 slots | — | 0.86081 |
| 105 | M 0.3 / E20 0.2 / F 0.5, γ 1.00, 3.80 slots | — | 0.85869 |
| 106 | M 0.3 / E20 0.2 / F 0.5, γ 1.00, 4.00 slots | — | 0.85658 |
| 107 | M 0.3 / E20 0.2 / F 0.5, γ 0.75, 2.80 slots | — | 0.86504 |
| 108 | M 0.3 / E20 0.2 / F 0.5, γ 0.75, 3.00 slots | — | 0.86423 |
| 109 | M 0.3 / E20 0.4 / F 0.3, γ 1.00, 2.60 slots | — | 0.86745 |
| 110 | M 0.3 / E20 0.4 / F 0.3, γ 1.00, 2.80 slots | — | 0.86806 |
| 111 | M 0.3 / E20 0.4 / F 0.3, γ 1.00, 3.00 slots | — | 0.86755 |
| 112 | M 1.0, γ 0.75, 3.20 slots | — | 0.78316 |
| 113 | E20 1.0, γ 0.75, 3.20 slots | — | 0.84953 |
| 114 | F 1.0, γ 0.75, 3.20 slots | — | 0.84540 |
| RB | RoBERTa-base with IS | 0.6595 | — |
| M + E + F + RB | 0.1 / 0.2 / 0.3 / 0.4, IS | 0.7415 | — |
| 115 | M 0.3 / E20 0.4 / F 0.3, γ 1.00, 2.20 slots | — | 0.86574 |
| 116 | M 0.3 / E20 0.4 / F 0.3, γ 1.00, 2.40 slots | — | 0.86725 |
| 117 | M 0.3 / E20 0.7, γ 1.00, 2.60 slots | — | 0.86604 |
| 118 | M 0.3 / E20 0.7, γ 1.00, 2.80 slots | — | 0.86544 |
| 119 | M 0.3 / E20 0.5 / F 0.2, γ 1.00, 2.60 slots | — | 0.86836 |
| 120 | M 0.3 / E20 0.5 / F 0.2, γ 1.00, 2.80 slots | — | 0.86796 |
| 121 | M 0.4 / E20 0.3 / F 0.3, γ 1.00, 2.60 slots | — | 0.86695 |
| 122 | M 0.4 / E20 0.3 / F 0.3, γ 1.00, 2.80 slots | — | 0.86614 |
| 123 | M 0.2 / E20 0.5 / F 0.3, γ 1.00, 2.60 slots | — | 0.86745 |
| 124 | M 0.2 / E20 0.5 / F 0.3, γ 1.00, 2.80 slots | — | 0.86594 |
| 125 | M20 0.3 / E20 0.5 / F 0.2, γ 1.00, 2.40 slots | — | 0.86715 |
| 126 | M20 0.3 / E20 0.5 / F 0.2, γ 1.00, 2.60 slots | — | 0.86766 |
| 127 | M20 0.3 / E20 0.5 / F 0.2, γ 1.00, 2.80 slots | — | 0.86836 |
| 128 | M20 0.3 / E20 0.5 / F 0.2, γ 1.00, 3.00 slots | — | 0.86735 |
| 129 | M 0.2 / E20 0.4 / F 0.2 / RB 0.2, γ 1.00, 2.40 slots | — | 0.87219 |
| 130 | M 0.2 / E20 0.4 / F 0.2 / RB 0.2, γ 1.00, 2.60 slots | — | 0.87340 |
| 131 | M 0.2 / E20 0.4 / F 0.2 / RB 0.2, γ 1.00, 2.80 slots | — | 0.87350 |
| 132 | M 0.2 / E20 0.4 / F 0.2 / RB 0.2, γ 1.00, 3.00 slots | — | 0.87279 |
| 133 | M 0.3 / E20 0.4 / F 0.1 / RB 0.2, γ 1.00, 2.40 slots | — | 0.87168 |
| 134 | M 0.3 / E20 0.4 / F 0.1 / RB 0.2, γ 1.00, 2.60 slots | — | 0.87118 |
| 135 | M 0.3 / E20 0.4 / F 0.1 / RB 0.2, γ 1.00, 2.80 slots | — | 0.87148 |
| 136 | M 0.3 / E20 0.4 / F 0.1 / RB 0.2, γ 1.00, 3.00 slots | — | 0.87058 |
| 137 | M 0.1 / E20 0.2 / F 0.3 / RB 0.4, γ 1.00, 2.40 slots | — | 0.86594 |
| 138 | M 0.1 / E20 0.2 / F 0.3 / RB 0.4, γ 1.00, 2.60 slots | — | 0.86685 |
| 139 | M 0.1 / E20 0.2 / F 0.3 / RB 0.4, γ 1.00, 2.80 slots | — | 0.86675 |
| 140 | M 0.1 / E20 0.2 / F 0.3 / RB 0.4, γ 1.00, 3.00 slots | — | 0.86735 |
| 141 | M 0.2 / E20 0.1 / F 0.4 / RB 0.3, γ 1.00, 2.40 slots | — | 0.86866 |
| 142 | M 0.2 / E20 0.1 / F 0.4 / RB 0.3, γ 1.00, 2.60 slots | — | 0.86917 |
| 143 | M 0.2 / E20 0.1 / F 0.4 / RB 0.3, γ 1.00, 2.80 slots | — | 0.86937 |
| 144 | M 0.2 / E20 0.1 / F 0.4 / RB 0.3, γ 1.00, 3.00 slots | — | 0.86907 |
| 145 | M 0.1 / E20 0.4 / F 0.2 / RB 0.3, γ 1.00, 2.60 slots | — | 0.86967 |
| 146 | M 0.1 / E20 0.4 / F 0.2 / RB 0.3, γ 1.00, 2.80 slots | — | 0.87037 |
| 147 | M 0.2 / E20 0.4 / F 0.1 / RB 0.3, γ 1.00, 2.60 slots | — | 0.87078 |
| 148 | M 0.2 / E20 0.4 / F 0.1 / RB 0.3, γ 1.00, 2.80 slots | — | 0.87078 |
| 149 | M 0.2 / E20 0.5 / F 0.1 / RB 0.2, γ 1.00, 2.60 slots | — | 0.87178 |
| 150 | M 0.2 / E20 0.5 / F 0.1 / RB 0.2, γ 1.00, 2.80 slots | — | 0.87128 |
| **Final** | **File 131 predictions as `2022130213_final.csv`** | — | **0.87350** |

The final row identifies the same predictions as file 131. The manifests for [94–114](full20/submissions_94_114.json) and [115–150](full20/submissions_115_150.json) record each delivered hash and score. E20 includes the 2,000 validation products.
Scores are public leaderboard measurements. A private score is unavailable.

| Output | SHA-256 |
|---|---|
| 90 | `2b736bac57ec81cf33c38661b3a5503861f5bcef084de489c89e57ed916ec818` |
| 91 | `9be67632ea4953046eb52d88a7d14c51c9455d514dd8296dedf7e6d08fc2fc3a` |
| 92 | `c18245b23eeb60c2fd9aaf77b4de5bf1a5136bd24d4b3182c981467ba973b68b` |
| M0 | `be16173a50cb2aabe8955b55540c778ea556b7a86b784d34743efc5da5469f56` |
| 110 | `c4635db990b1d25c03552e6162b9fa52c33b02693166462a2f47547aaac29a4a` |
| 119 | `f450c55ffce81379b1d5b7b01b897a233ae06ee8b202500f4e29c3c376bf63b7` |
| 131 | `9b69be1a16d97b84f4ff4c310d1ba09500b26e2686e96b4ca3921b3e72d4f2de` |

## Pretrained models

The project permits general language modelling such as MLM on Amazon text. It excludes checkpoints
trained for downstream tasks such as retrieval or QA on Amazon data, even in a mixture.
The two affected training configurations include `amazon-qa-train-pairs.jsonl.gz` with weight 247.
The training scripts use sampling weights. The checkpoint revision and objective matter for this decision.

| Exact checkpoint | Evidence | Scope |
|---|---|---|
| `sentence-transformers/all-MiniLM-L6-v2` | [data_config.json](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/data_config.json) and [train_script.py](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/train_script.py) | † Excluded. Dense baseline 2, candidates for 4, B and B20 |
| `sentence-transformers/all-mpnet-base-v2` | [data_config.json](https://huggingface.co/sentence-transformers/all-mpnet-base-v2/blob/e8c3b32edf5434bc2275fc9bab85f82640a19130/data_config.json) and [train_script.py](https://huggingface.co/sentence-transformers/all-mpnet-base-v2/blob/e8c3b32edf5434bc2275fc9bab85f82640a19130/train_script.py) | † Excluded. C, D and D20 |
| [`FacebookAI/roberta-base`](https://huggingface.co/FacebookAI/roberta-base/blob/e2da8e2f811d1448a5b465c236feacd80ffbac7b/README.md) | Masked language modelling on BookCorpus, English Wikipedia, CC-News, OpenWebText and Stories | RB, mean pooling and course fine-tuning. No Amazon QA or retrieval objective is listed. |
| `sentence-transformers/all-roberta-large-v1` | [data_config.json](https://huggingface.co/sentence-transformers/all-roberta-large-v1/blob/cf74d8acd4f198de950bf004b262e6accfed5d2c/data_config.json) and [train_script.py](https://huggingface.co/sentence-transformers/all-roberta-large-v1/blob/cf74d8acd4f198de950bf004b262e6accfed5d2c/train_script.py) | No Amazon source listed in the configuration. E, F and E20 |
| sentence-transformers/[msmarco-MiniLM-L12-cos-v5](https://huggingface.co/sentence-transformers/msmarco-MiniLM-L12-cos-v5/blob/09660d808c6038205655b469ac62c39fe7288ed4/README.md) | The card documents MS MARCO training. The [configuration](https://huggingface.co/sentence-transformers/msmarco-MiniLM-L12-cos-v5/blob/09660d808c6038205655b469ac62c39fe7288ed4/config.json) points to the MS MARCO v3 encoder. | M0 frozen baseline and final arm M |
| [cross-encoder/ms-marco-MiniLM-L-6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2) | MS MARCO | File 3 uses BM25 candidates |
| [cross-encoder/ms-marco-MiniLM-L-12-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-12-v2) | MS MARCO | Historical reranker comparison |
| [cross-encoder/ms-marco-electra-base](https://huggingface.co/cross-encoder/ms-marco-electra-base) | MS MARCO | Historical reranker comparison |

† Retained for the experiment record only. This also excludes predictions from any intermediate candidate
generator or proxy trained with the affected encoders. We set aside file 2 and files 4–89, including
the 0.87742 version of `2022130213_final.csv` (file 88). File 1 and file 3 remain valid baselines.
The former per-query model in `competition81.json` was fitted on a B/D proxy. Its weights and cache
are outside the scoring path. Only the deterministic `match_share` function is imported from that module.

The authors document training for [MS MARCO v3](https://github.com/UKPLab/sentence-transformers/blob/v2.2.2/docs/pretrained-models/msmarco-v3.md)
and describe the cosine models in [MS MARCO v5](https://github.com/UKPLab/sentence-transformers/blob/v2.2.2/docs/pretrained-models/msmarco-v5.md)
as v3 with an added normalisation layer. The v3 entry and the v5 card identify MS MARCO passage retrieval.
The v5 card does not name an initial language-model revision. We rely on the documented downstream
training and make no claim of individual TA approval. The [RoBERTa card](https://huggingface.co/sentence-transformers/all-roberta-large-v1)
points to a weighted mixture. Its 123 configuration entries have no Amazon-named dataset.

## File 131 review · 2026-12-19 KST

The selected file uses M 0.20, E20 0.40, F 0.20 and RB 0.20. The reranking coefficient γ is 1.0.
The target is 2.80 training products per top ten, with 50 training and 60 other candidates.
The SHA-256 of the student file identifies the exact version. Earlier student files have the same name.

RB used the course split, eight epochs, batch 64, chunk 32, review weight 1.0 and negative mining at
zero-based epochs 0, 3 and 6. Training took about 245 minutes on a T4. Recall@10 before inverted softmax
at epochs 2, 4, 6 and 8 was 0.5910, 0.6305, 0.6450 and 0.6435. The best saved checkpoint was epoch 6.
With inverted softmax, RB alone achieved 0.6595 on the 2,000 validation queries without memory.

The best validation weights for M/E/F/RB were 0.1/0.2/0.3/0.4 at 0.7415. E20 includes all labels
so it cannot replace E in this validation comparison. With E20 and an offset target of 2.80,
these weights reached 0.86675 on the public leaderboard (139).

File 119 reached 0.86836 with M/E20/F at 0.3/0.5/0.2 and a mean of 2.60. Files 125–128 tested M20,
a separate eight-epoch refit of M on all 20,000 labelled products. Its best score was also 0.86836
(file 127, mean 2.80). The selected pipeline uses M trained on 18,000 products. In the generated
name `M20_E2040_F20_RB20_g100_s280`, `M20` means 20% weight on `emb_M`. The refit would use
the distinct key `emb_M20` and is excluded from the final run.

Compared with 110, file 131 moves 0.10 weight each from M and F to RB, adding 0.00544
at fixed E20 weight, γ and mean count. Against 119 the gain is 0.00514 with multiple changes.
The gap between 131 and 130 is 0.00010. Public selection may overstate private performance.
File 131 has 1,742 lists with no training product, 161 with ten and 1,658 distinct training items
at rank one for multiple queries. Relative to 110, 14,982 lists change membership and 21,872
items are replaced. These counts concern predictions only.

## Earlier file 110 review · 2026-12-18 KST

M ran for 93 minutes on a T4 plus about four minutes for export. After an initial out-of-memory
error at chunk 0, the run used chunk 32. At epochs 2, 4, 6 and 8, validation Recall@10 before
inverted softmax measured 0.5485, 0.5860, 0.5975 and 0.5985. E20 trained on all labels.
The 18k M/E/F mixture at 0.3/0.4/0.3 reached 0.7255 with IS. Substituting E20 removes that
held-out interpretation. The M/E pair at 0.3/0.7 reached 0.7290.

Files 95, 97 and 99 fix weights and a mean of 3.20. Their scores are 0.85899, 0.86312 and 0.86393.
Files 98 and 101 isolate the 2.80 offset at γ = 1.0, a gain of 0.01571. Files 101 and 110 shift
0.20 weight from F to E20, a gain of 0.00111. The difference of 0.01380 between 90 and 110
reflects multiple changes. Repeated tuning on public scores may bias the reported result.

E+F on the 2,000 validation queries achieved 0.7080 with IS and no memory. TR00577, TR03207,
TR04729, TR11302 and TR00413 ranked 1, 1, 10, 7 and 373. These ranks exclude E20.
The earlier proxy, date and Sinkhorn analyses involving B or D are historical only.

The manifests for [94–114](full20/submissions_94_114.json) and [115–150](full20/submissions_115_150.json) record filenames, weights, realised counts, public scores and SHA-256 values.

The earlier training and submission records below are retained for disclosure.
Any earlier best, final or reproduction instruction refers to its dated experiment.
Use the root README for the current procedure.

## Historical records through file 89 †

## Historical handoff †

Report material (method history, reasons, failures, tables) is in
`REPORT_NOTES.md` -- keep appending to it as experiments finish.

**Assignment** (`~/Downloads/final_project.pdf`, DATA304 2026 Fall):
- Due **2026-12-19 23:59 KST** (Kaggle + LMS). Grading: 50% Kaggle private
  leaderboard (Recall@10), 50% report; +2% for >=10 GitHub commits.
- Kaggle **team name must be `korea-dt-08`** (User ID from `User_IDs.xlsx`);
  submission filename `2022130213_final.csv` (student ID). Unlimited submissions.
- GitHub repo `20262R0136DATA30400`, private until after the deadline;
  commits after the deadline don't count. Code must run without
  modification: README with reproduction steps, a `.sh` that runs the whole
  pipeline, large models hosted externally (e.g. Google Drive) with links.
- Report: English, <=8 pages, course template. Must include a framework
  figure, how the 5 reviews are used + losses/strategies, a results table
  with **Kaggle** Recall@10 including BM25, dense retrieval and LTR, one
  success + one failure case study, and 1-2 sentences on how the tropical
  floral shower-curtain design (PDF Figure 1) creates a relaxing bathroom.
- LLM: only GPT-4o mini, <=1,000 calls, never send review text (or
  summaries), log every prompt/output. Not used so far.
- Honor code: no external data; pretrained models must not be fine-tuned on
  Amazon data (checked, see "Model provenance"). Test reviews may be used
  for training. Seeds fixed via `config.set_seed()`.

**Working conventions**: commits have **no** `Co-Authored-By` line (user's
request, school assignment). Explain before changing code. Local CPU is slow
(~5 items/s at 384 tokens); GPU work goes to the course SageMaker notebook
(1x L4 24 GB) via JupyterLab upload; folder `3차 업데이트` there already
holds `data/` plus `checkpoints/biencoder_ft` and `checkpoints/ce_v2`.
Run Python with `.venv/Scripts/python`.

**Current best on Kaggle: 0.80179** (`27_ensBDE_w20_40_40_tau48.csv`, 2026-11-15; = `submissions/2022130213_final.csv`):
B 0.2 + D 0.4 + E 0.4 (E = `all-roberta-large-v1`), inverted softmax + train-review memory (lam 0.5, tau 0.48);
val R@10 without memory 0.752. Leaderboard top is reported about 0.002 higher (2026-11-15).
Previous best 0.78688 (`25_ensBD_w40_tau48.csv`, 2026-11-12):
arm B (weight 0.4) + arm D (0.6), each with inverted softmax and train-review memory (lam 0.5, tau 0.48),
`analysis/make_sub_ens.py`; val R@10 without memory 0.732. `26_ensBCD_tau48.csv` (B 0.3 + C 0.2 + D 0.5,
val 0.7285) scored 0.78678: adding C to B+D does not help (D is a continuation of C).
Arm E (v10, `sagemaker/run_v10_bg.ipynb`: `all-roberta-large-v1`, arm D recipe, 4 epochs, batch 64, chunk 12,
170 min on the L4; embeddings `checkpoints/emb10_E`): val R@10 by epoch 0.6615 / 0.668 / 0.6915 / 0.707
(still rising), 0.709 with inverted softmax (D: 0.715). val ensemble grid (IS scores, no memory):
B 0.2 + D 0.4 + E 0.4 -> 0.752 (R@1 0.415, R@100 0.963; both val halves 0.750 / 0.754);
D 0.5 + E 0.5 -> 0.749; B 0.4 + D 0.6 (current best) -> 0.732.
`27_ensBDE_w20_40_40_tau48.csv` (tau 0.48, lam 0.5) -> Kaggle 0.80179 (+1.49pp over B+D).
Memory variants of the same ensemble: `28_ensBDE_tau48_lam70.csv` -> 0.80118, `29_ensBDE_tau52_lam50.csv` -> 0.79534;
tau 0.48 / lam 0.5 stays (weaker memory costs 0.65pp, stronger is flat).
Next: `sagemaker/run_v11_bg.ipynb` continues arm E for 4 more epochs (arm F).
Previous best 0.77127 (`22_ensBC_w40_tau48.csv`):
score-level ensemble of arm B (weight 0.4) and arm C (0.6), each with inverted softmax and train-review
memory (lam 0.5, tau 0.48), `analysis/make_sub_ens.py`. val R@10 without memory: 0.7145 (C alone 0.6905,
B alone 0.647; 0.5/0.5 gives 0.7155), i.e. +2.4pp on val and +2.6pp on Kaggle over C alone.
`23_ensBC_w50_tau48.csv` (0.5/0.5) is written but not submitted.
Arm D (v9: arm C continued for 6 epochs with gradient cache, batch 64, review loss; `checkpoints/bi9_D`,
embeddings `checkpoints/emb9_D`): val R@10 0.712 raw (epoch 4: 0.709), 0.715 with inverted softmax.
Test files written with `make_sub_ens.py` (tau 0.48, lam 0.5); 25 -> 0.78688, 26 -> 0.78678, 24 not submitted:
`24_v9D_is_mem_tau48.csv` (D alone, val 0.715), `25_ensBD_w40_tau48.csv` (B 0.4 + D 0.6, val 0.732),
`26_ensBCD_tau48.csv` (B 0.3 + C 0.2 + D 0.5, val 0.7285). val numbers are without memory.
Before that: 0.74509 (`20_v7C_dense_is_mem_tau48_lam50.csv`, arm C alone, tau 0.48).
Previous: 0.73844 (`19_v7C_dense_is_mem_share61.csv`, 2026-11-12: v7 arm C
all-mpnet-base-v2 *epoch-2 checkpoint* (val R@10 0.685; training crashed with OOM at batch 16)
+ inverted softmax + train-review memory lam 0.5 / tau 0.52, no reranker).

| Kaggle, dense only | no memory | tau 0.60 | tau 0.56 | tau 0.52 | tau 0.48 |
|---|---|---|---|---|---|
| arm B MiniLM (val 0.6275, +IS 0.647) | 0.66905 | 0.68234 | 0.69795 | 0.71014 | 0.71396 |
| arm C mpnet epoch 2 (val 0.685, +IS 0.6905) | 0.71135 | | | 0.73844 | 0.74509 |

Memory is worth +4.5pp (B) / +2.7pp at tau 0.52 (C); the B curve flattens near tau 0.48.
Arm C at tau 0.44 (`21_v7C_dense_is_mem_tau44_lam50.csv`): 0.74519, i.e. flat vs. tau 0.48 (0.74509):
the plateau is tau 0.44-0.48. tau 0.48 is kept (the less aggressive of two equal settings).
Model size is the main lever: C beats B by 4.2pp without memory after only 2 epochs.
Leaderboard top is reported at about 0.78 (2026-11-12).

**v4 result (done, run on SageMaker L4)**: fine-tuned dense top-100 (no
exclusion) + train-review memory top-20, all scored once by the v2 reranker,
then rank-fused. Weights tuned on the proxy split chose `dense=1.0,
mem_bm25=0, mem_dense=0`, i.e. the memory channels were switched off, so
`v4_memory_tuned.csv` == `v4_no_memory.csv` (byte-identical). Val 0.6355 ->
Kaggle 0.65132. Memory alone is weak on the proxy (mem_dense 0.217,
mem_bm25 0.0865 vs. dense 0.4625), so it never earned a non-zero weight.
v5 (retrained listwise reranker on FT-dense negatives, all 18k train_split,
2 epochs): val 0.6265 < 0.6355, reranker alone 0.5780 vs 0.5765 -> not
submitted. Remaining ideas: reranker retrained on fine-tuned-dense negatives,
`all-mpnet-base-v2` bi-encoder, retraining on all 20k `train_gold`, a better
memory channel (the proxy only gives memory 2 reviews per product, which may
understate the real test setting).

Source of truth for what has actually finished (background jobs on this
machine have died across session restarts; terminal scrollback is not
reliable). Val = `data/val_split.json`, 2,000 instances held out of
`train_gold.json` (products in val never appear in `train_split`).

## Kaggle leaderboard (public) vs. local val, Recall@10

| # | Method | val | Kaggle | File (`submissions/kaggle/`) |
|---|---|---|---|---|
| 1 | BM25 (`bm25s`, 5 reviews concatenated) | 0.1825 | 0.1981 | `1_bm25.csv` |
| 2 † | Dense retrieval (`all-MiniLM-L6-v2`, off the shelf) | 0.3440 | 0.3569 | `2_dense.csv` |
| 3 | BM25 top-50 + LTR cross-encoder (pointwise BCE) | 0.2895 | 0.3229 | `3_bm25_ltr.csv` |
| 4 † | Dense top-30 + LTR cross-encoder (pointwise BCE) | 0.3770 | 0.3951 | `4_dense_ltr.csv` |
| 5 † | v2 reranker only (**with train-product exclusion**) | 0.6895 | 0.3388 | `5_v2_reranker_only.csv` |
| 6 † | v2 reranker + rank fusion (**with exclusion**) | 0.7215 | 0.3539 | `6_v2_fused.csv` |
| 7 † | Fine-tuned bi-encoder, no exclusion | 0.5730 | 0.5776 | `7_ft_dense_no_excl.csv` = `submissions/2022130213_final.csv` |
| 8 † | Fine-tuned bi-encoder, with exclusion | 0.6545 | 0.3184 | `8_ft_dense_excl.csv` |
| 9 † | FT dense top-100 + v2 reranker, rank fusion, no exclusion (v4) | 0.6355 | 0.65132 | `9_v4_dense_rerank_fused.csv` |
| 10 † | v7 arm B bi-encoder + inverted softmax (dense only) | 0.647 | 0.66905 | `10_v7B_dense_is.csv` |
| 11 † | **v7 arm B + inverted softmax + train-review memory (dense only)** | n/a (memory not measurable on val) | **0.68234** | `11_v7B_dense_is_mem.csv` = `submissions/2022130213_final.csv` |

Without the exclusion, val tracks Kaggle closely (Kaggle is 0.005-0.03
higher for every method), so val is a trustworthy proxy -- except for
assumptions about how test products relate to train products, which val
cannot test by construction.

### Lesson: the train-product exclusion was wrong

Every train product is unique and no val product is in `train_split`, so
dropping train-labelled products from candidates looked like a free +8pp on
val. But that disjointness is guaranteed by how val was carved out of train,
not evidence about test. Rows 7 vs 8 isolate it: same model, exclusion only,
0.5776 to 0.3184 on the public leaderboard. The relative drop was 44.9%. Filtering
changes the top ten, so this drop supports overlap but cannot identify its prevalence.
A nearest-train-query similarity test (`analysis/overlap.py`) did *not*
detect this overlap (test and val distributions are identical), so
review-quintuple similarity is not sensitive to "same product, different
reviews".

The experiment motivated using the five labelled reviews in `train_gold.json` as a retrieval
memory. The share of test queries for which these reviews are available is unknown.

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
| 30 † | 0.5730 | 0.6070 | 0.6240 | 212/327 (65%) | 144/1146 (13%) |
| 50 † | 0.5730 | 0.6045 | 0.6275 | 242/472 (51%) | 179/1146 (16%) |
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
`-L-12-v2` (MS MARCO only). See the checkpoint-specific assessment above.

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

## v7 audit and CPU experiments (2026-11-11, existing fine-tuned MiniLM bi-encoder, val 2,000, no exclusion)

- Failure mode: R@1 0.268 / R@10 0.573 / R@100 0.8955 / R@500 0.982. The catalog
  is 500 fine categories x ~100 products; misses are same-category products, not
  near-duplicates (top-1 vs gold title Jaccard median 0.09, same store 3.7%).
  Long item text is harder: gold title >= 25 words R@10 0.494 vs < 8 words 0.712.
- Test top-1 is a train product for 40% of queries = base rate 20k/50k, i.e. test
  products look uniformly drawn from the catalog. Review timestamps are only a
  weak same-product signal (range overlap 69% vs 43% for random pairs).
- E1 hubness / one-to-one prior (`analysis/qbnorm.py`, inverted softmax over the
  val+test query bank, beta 20, alpha 0.5): R@10 0.573 -> 0.5995, R@100 0.8955 ->
  0.9085. (CSLS k=1 w=1 numbers in the log are a tie artifact; ignore.)
- E2 review memory, zero-shot (`analysis/review_memory.py`, 3-vs-2 review proxy,
  score fusion tuned on half of val): seen 0.490 / unseen 0.462 / 40:60 mix 0.473
  vs 0.471 metadata only. Memory alone R@10 0.43 of 18,001. No gain without a
  model trained for review-to-review matching -> tested by arm B of v7.
- GPU next: `sagemaker/improve_v7.ipynb` (`src/biencoder_v7.py`: augmentation,
  same-category batches, re-mined hard negatives, optional review loss; arms
  MiniLM A/B and all-mpnet-base-v2 C; exports embeddings for offline fusion).
  Not run yet.

## v7 bi-encoder (2026-11-12, SageMaker L4, `src/biencoder_v7.py`, val 2,000, no exclusion)

| Arm | Model / recipe | R@1 | R@10 | R@100 | rev 3v2 R@10 (of 2,000) |
|---|---|---|---|---|---|
| old | MiniLM-L6, 3 static epochs | 0.268 | 0.5730 | 0.8955 | - |
| A | MiniLM-L6, v7 recipe, 8 epochs (21 min) | 0.305 | 0.6280 | 0.9165 | 0.744 |
| B | A + review<->review loss (26 min) | 0.306 | 0.6275 | 0.9185 | 0.785 |
| C | all-mpnet-base-v2, v7 recipe, batch 16 | running (batch 32/24 OOM on the L4) | | | |

Offline fusion on arm B embeddings (`analysis/fusion_v7.py`, log in `checkpoints/emb7_B/fusion_v7.log`):
- Inverted softmax over the val+test bank (beta 20, alpha 0.5): R@10 0.6275 -> 0.647.
- Review memory, 3-vs-2 proxy, (lam 0.5, tau 0.5) tuned on half of val, held-out half:
  metadata only 0.497 -> seen 0.557 / unseen 0.497 (mix 0.521); on top of the IS scores
  0.517 -> seen 0.573 / unseen 0.518 (mix 0.540). Unlike the zero-shot test (E2), the
  review loss makes memory help seen products without hurting unseen ones.
- Test files (`analysis/make_sub_v7.py`, dense only, no reranker), NOT yet scored on Kaggle:
  `submissions/kaggle/10_v7B_dense_is.csv` and `11_v7B_dense_is_mem.csv` (Kaggle 0.68234). For the real
  5-vs-5 setting tau was calibrated without labels to 0.60 so that ~40% of top-1
  predictions are train products (tau 0.52 gave 61%, an over-boost).

## Sparse Sinkhorn over the B+D+E ensemble (2026-12-02, CPU) -- rejected

`analysis/sinkhorn_cands.py` keeps the top-400 ensemble candidates per val/test query (gold among
them for 0.993 of val), `analysis/sinkhorn_sub.py` alternates column / row log-sum-exp
normalisation over these sparse candidates (inverted softmax iterated). Val R@10 rose from 0.752
to 0.82-0.83 over a broad plateau (beta 2-5, alpha 0.15-0.3, both val halves agree), but Kaggle fell:

| File | beta / alpha / iters | val | Kaggle |
|---|---|---|---|
| `31_sink_b5_a0.3_i1.csv` | 5 / 0.3 / 1 | 0.8225 | 0.79x |
| `32_sink_b4_a0.2_i2.csv` | 4 / 0.2 / 2 | 0.8235 | 0.76x |
| `33_sink_b3_a0.15_i2.csv` | 3 / 0.15 / 2 | 0.8240 | 0.76x |
| `34_sinkmeta_b5_a0.3_i1.csv` | 5 / 0.3 / 1, normalise meta scores, add memory after | 0.8165 | 0.796 |

All validation targets are unseen in the training split. The public results suggest some test targets
have labelled reviews. Assignment-style post-processing tuned on validation did not transfer.
The best at this stage was file 27 (0.80179).

## BM25 fused into the file-27 ensemble (2026-12-02, CPU) -- no gain

`analysis/bm25_fuse.py`: BM25 (catalog text vs. the five reviews) on the top-400 candidates,
fused as  ens + w * z(bm25). val R@10: w 0 -> 0.752 (halves 0.746 / 0.758), 0.005 -> 0.750,
0.015 -> 0.752, 0.03 -> 0.741, 0.05 -> 0.7265. BM25 alone on the candidates 0.3215. Not submitted.
Adding C (file 26) also did not help, so no other existing model adds to B+D+E.

## Arm F and the B+D+E+F ensemble (2026-12-03) -- new best 0.80471

Arm F (v11, `sagemaker/run_v11_bg.ipynb`): arm E continued for 4 epochs, 172 min on the L4; val R@10 by
epoch 0.6965 / 0.696 / 0.6935 / 0.7035 (E: 0.707), 0.7065 with inverted softmax; embeddings `checkpoints/emb11_F`.
val ensemble grid (`analysis/ens_grid.py`, IS scores, no memory): B 0.3 / D 0.3 / E 0.1 / F 0.3 -> 0.754,
B 0.3 / D 0.3 / E 0.2 / F 0.2 -> 0.7535, file 27 weights -> 0.752.
`35_ensBDEF_w30_30_20_20.csv` (make_sub_ens.py, lam 0.5, tau 0.48; top-1 is a train product for 0.623)
-> **Kaggle 0.80471** (+0.29pp over file 27) = `submissions/2022130213_final.csv`.

## v13 category multi-task, v12/v14 reranker (2026-12-10) -- no gain

- v13 (`src/biencoder_v7.py --cat-weight`, `sagemaker/run_v13_mt.ipynb`): cosine classifier heads for the
  13/38/136/500-class taxonomy on query and product embeddings, arm-B recipe. val R@10: B 0.6275,
  B_mt1 (0.1, L1-4) 0.6275, B_mt2 (0.1, L1-3) 0.629. The heads learn (query category acc L1 0.93, L2 0.81,
  L3 0.80, L4 0.73) but retrieval does not move: 68% of the misses' top-10 are already in the gold's leaf
  category (`analysis/category_prior.py`; a post-hoc category prior gives +0.6pp on val).
- v12 reranker failure was the gate, not a crash: electra-base CE alone val 0.6665, fused 0.756 vs ensemble
  0.752 (+0.4pp < +0.5pp). v14 (same model, B+D+E+F candidates, top-50 recall 0.9295) stopped by hand.

## Where the points are lost: Kaggle decomposition (2026-12-13)

| File | What | Kaggle |
|---|---|---|
| 38_gate_d50_half | memory at half strength for the less memory-like half of the queries | 0.805 |
| 39_probe_no_train_products | final scoring with every train/val product removed | 0.40658 |
| 43..46_split_k3..k6 | k slots best train products + 10-k best non-train products | 0.79192 / 0.80068 / 0.80219 / 0.79987 |

**Interpretation of the historical estimates.** Validation Recall@10 was 0.8235 after excluding
the 18k training products. Assuming identical recall on unseen test products would give
`1 - 0.40658 / 0.8235`, or about 0.51, for the share of seen products. This assumption is unverified.
The same analysis gave approximate recalls of 0.72 and 0.88 for the unseen and seen groups, and
estimated top-k coverage of 0.80, 0.84, 0.86 and 0.89 for k from 3 to 6 among seen queries.
These are conditional estimates derived from aggregate public scores. The true group proportions
and group-level recalls remain unknown. Each split submission applied one k to every query.

Test-like proxy (`analysis/proxy_cands.py`): val queries with 3 reviews, half of them "seen" with the
other 2 reviews in the memory, every memory entry 2 reviews, real test queries as the bank.
- Sinkhorn on top of the memory: at most +0.9pp (the +7pp on all-unseen val does not transfer).
- Gating the memory per query: features separate seen/unseen poorly (AUC 0.55-0.58), no gain;
  oracle gating would give 0.6995 vs 0.6525.
- Memory with inverted softmax over the bank: 0.6525 -> 0.6525.
- Per-review MaxSim and rating for memory matching (`analysis/mem_signals.py`): worse than pooled.
- Global 1:1 matching + retrieval among non-train products (`analysis/proxy_match.py`): 0.57, the
  matching is not sharp enough (34% of seen queries matched correctly).
- In `analysis/time_structure.py`, the 500 predicted matches with the largest margins showed 96%
  date overlap and a median closest gap of 12 days. For 2,000 random pairs the figures were
  40% and 250 days. This describes predicted pairs and does not establish the true split mechanism.

## Timestamp proximity in the review memory (2026-12-13) -- new best 0.83744

score = meta_IS + [train product] * (lam * (memsim - tau) + wt * near),
near = -log1p(min over review pairs |t_query - t_memory| in days) (`analysis/make_sub_time.py`).
Proxy: 0.6525 -> 0.6965 (unseen 0.590 -> 0.622-0.648, seen top-1 memory 0.42 -> 0.52).

| File | wt / tau | top-1 is a train product | Kaggle |
|---|---|---|---|
| 50_time_w025_t28 | 0.025 / 0.28 | 0.677 | **0.83744** |
| 51_time_w025_t34 | 0.025 / 0.34 | 0.573 | 0.83100 |
| 52_time_w025_t40 | 0.025 / 0.40 | 0.456 | 0.81448 |

| 56_time_w025_t22 | 0.025 / 0.22 | 0.762 | 0.83452 |
| 57_time_w025_t16 | 0.025 / 0.16 | 0.826 | 0.82213 |
| **58_time_w040_t22** | 0.040 / 0.22 | 0.650 | **0.83794** (new best) |
| 59_time_w040_t28 | 0.040 / 0.28 | 0.549 | 0.82888 |

The optimum is a ridge (wt 0.025 / tau 0.28 ~ wt 0.04 / tau 0.22): about 0.838.

Catalog prior (`analysis/make_sub_prior.py`): train_gold products vs the rest are separable from the
catalog embeddings (out-of-fold AUC 0.658), but adding it to the non-train products hurts:
53/54/55 (w 0.01/0.02/0.04) -> 0.80269 / 0.79897 / 0.78154 vs 0.80471. Dropped.

## Range overlap and train-product capacity penalty (2026-12-13) -- new best 0.84520

On top of 58 (wt 0.04, tau 0.22, Kaggle 0.83794):
- range overlap of the review dates, `wo * clip(|[min_q,max_q] & [min_m,max_m]| / min span, -1, 1)`
  (`analysis/make_sub_time.py`; proxy +1.1pp): 60 (wo 0.02) 0.84348, **61 (wo 0.05) 0.84520**.
- capacity penalty on train products over the real test queries (`analysis/make_sub_claim.py`,
  one sparse inverted-softmax step on the top-50 train products per query): 62 (beta 10, alpha 0.25)
  0.84157, 63 (10, 0.5) 0.83935, 64 (20, 0.5) 0.84318. No gain on the 3-vs-2 proxy, a clear gain on the
  real 5-vs-5 test where the matches are sharper.
Next: overlap 0.10 and overlap + capacity penalty (files 65-71).

| File | overlap wo | capacity (beta / alpha) | top-1 train | Kaggle |
|---|---|---|---|---|
| 65_ov10 | 0.10 | - | 0.818 | 0.83593 |
| 66_ov10_claim_b20_a50 | 0.10 | 20 / 0.5 | 0.807 | 0.83784 |
| 67_ov10_claim_b20_a100 | 0.10 | 20 / 1.0 | 0.821 | 0.81448 |
| 68_ov10_claim_b40_a50 | 0.10 | 40 / 0.5 | 0.811 | 0.83291 |
| **69_ov05_claim_b20_a50** | 0.05 | 20 / 0.5 | 0.719 | **0.84640** (new best) |
| 70_ov05_claim_b20_a100 | 0.05 | 20 / 1.0 | 0.711 | 0.82717 |
| 71_ov05_claim_b40_a50 | 0.05 | 40 / 0.5 | 0.725 | 0.84379 |

Hand-tuned weights saturate near 0.846 (0.805 -> 0.846 today). Next lever: a review-set <-> review-set
encoder fine-tuned on confident 5-vs-5 test/train pairs (self-training, test reviews are allowed).

## v15 review-set encoder by self-training (2026-12-14) -- no gain

`src/review_match.py`, `sagemaker/run_v15_rm.ipynb`: arm D fine-tuned on review-set pairs only, 6,000
confident test <-> train pairs (`analysis/make_pseudo_pairs.py`: mutual best, largest margins) plus 3-vs-2
splits of the train products, CachedMultipleNegativesRankingLoss, 2 epochs (59 min on the L4).
3-vs-2 val proxy among 20k memories: R@1 0.2305 -> 0.247, R@10 0.5395 -> 0.5695. Mixed into the memory
similarity of file 69 (`RMIX`, `analysis/make_sub_claim.py`): 73 (50%, tau 0.34) 0.84560, 72 (50%, 0.28)
0.83986, 75 (100%, 0.38) 0.83533, 74 (100%, 0.30) 0.81387 -- below 0.84640. Not used.

## Historical submission † (2026-12-14)

File 69 = `submissions/2022130213_final.csv`, **Kaggle public 0.84640**, md5
`aaff267970347952591f42833d5e1fd7`. Reproduced byte for byte by `./run_pipeline.sh` from a fresh clone with
the course data and `release_embeddings.zip` (the four models' exported embeddings).

## Full-data retraining (v16, 2026-12-17) -- new best 0.86514

B and D retrained on all 20,000 train products (train + val merged, no held-out set), 8 epochs each on the
SageMaker L4 (B20 MiniLM: loss 3.147 -> 2.280; D20 MPNet: 2.652 -> 1.582). Ranked with old E and F embeddings
(family weights MiniLM 0.3 / MPNet 0.3 / RoBERTa 0.4). Details in `FULL20_LOG.md`; see [full20/README.md](full20/README.md) for training and scoring.

| File | Recipe | Kaggle public |
|---|---|---:|
| `76_full20_B20D20.csv` (md5 c8aae499) | file 69 post-processing on B20+D20+E+F | 0.84590 |
| **`77_full20_B20D20_votes50.csv`** (md5 49fd481d) | same, plus 50% date/helpful-vote classifier bonus | **0.86514** (new best) |

File 76 scored 0.050 percentage points below file 69. With the same encoders, the 50% date/vote blend improved Recall@10 by 1.924 percentage points over file 76 and 1.874 points over file 69. File 77 is now
`submissions/2022130213_final.csv`. `run_pipeline.sh` reproduces file 69. Use `full20/make_full20_submission.py --with-votes` for files 76 and 77.

Vote-bonus weight sweep on the same full20 candidates (`analysis/full20_vote_sweep.py`; it reuses the
scorer in the Codex work folder, and the 50% output matches file 77 byte for byte):

| File | Date/vote bonus weight | Kaggle public |
|---|---:|---:|
| 77 † | 0.50 | 0.86514 |
| **78_full20_votes75** (md5 710c34ad) | **0.75** | **0.86554** (new best, = `submissions/2022130213_final.csv`) |
| 79_full20_votes100 (md5 d5abf87b) | 1.00 | 0.86383 |

The weight is flat between 0.5 and 0.75 and drops at 1.0.

### E20 comparison with file 78 (2026-12-17, 22:37 KST)

The E20 refit replaced only E in file 78. The 75% date/vote blend and weights (B20 0.3, D20 0.3, E20 0.2, original F 0.2) stayed fixed. The verified CSV in `preview_B20_D20_E20_legacyF_votes75` contains 19,858 queries with ten distinct catalogue items each. Its SHA-256 is `8d1f5b33b6c51dbd228e2af6382c95f0b7326016413544e29aec025a7551756e`. Public Recall@10 was pending at this check. File 78 remains the reference at 0.86554.

### E20 refit (file 81) -- new best 0.86735

| File | Models (weights) | Date/vote blend | SHA-256 | Submitted (KST) | Kaggle public |
|---|---|---:|---|---|---:|
| 78_full20_votes75 | B20 0.3, D20 0.3, E 0.2, F 0.2 | 0.75 | `d5e5c229...` (md5 710c34ad) | 12-17 21:3x | 0.86554 |
| **81_full20_B20D20E20F_votes75** | B20 0.3, D20 0.3, **E20** 0.2, F 0.2 | 0.75 | `8d1f5b33b6c51dbd228e2af6382c95f0b7326016413544e29aec025a7551756e` | 12-17 23:19 | **0.86735** |

Only E changed (RoBERTa-large refit on all 20,000 products, 4 epochs, E20 ZIP SHA-256 `f51446a7...`):
+0.181pp over file 78. File 81 is now `submissions/2022130213_final.csv`. F20 (E20 continued) is training.

### Three-model local candidates (2026-12-18, 04:54 KST)

The notebook was stopped and AWS denied startup for export recovery. F20 finished training, but its export has not been verified. With only B20, D20 and E20 available, `--final --with-votes --votes75` produced three validated candidates with weights 0.3, 0.3 and 0.4. The baseline, 50% and 75% variants have no recorded public scores. FULL20_LOG.md section 11 lists the CSV hashes. File 81 (0.86735) remains the selected submission.

### Query-specific allocation without F20 (2026-12-18, local only)

Using the original 18k models on the 2,000 split-review queries, a conditional logit calibrated the relative scores of products with and without training reviews. Five-fold out-of-fold Recall@10 was 0.7340 for the 75% vote reference, 0.7425 for a half blend, 0.7450 for full calibration and 0.7390 at a fixed average number of memory items. These are exploratory. The new test CSVs use the file 81 encoders and retain its 75% vote correction. File 81 reproduced byte for byte and remains selected (public 0.86735). See FULL20_LOG.md section 12 for hashes.

Run from the repository root with the v1.0 split-review embeddings, B20/D20/E20 exports and original F. Generate checkpoints/proxy_cands.npz with analysis/proxy_cands.py if needed. Use a fresh cache path.

```bash
python full20/competition81.py . full20/competition81.json
python full20/cache81.py . full20/cache81.npz
python full20/build_gap81.py . full20/cache81.npz full20/submissions full20/competition81.json full20/gap81_summary.json
```

### E20 without F (files 82, 83) -- below file 81

F20 could not be recovered (SageMaker StartNotebookInstance denied by an explicit IAM deny on 12-18).
Codex built candidates that move F's 0.2 onto E20 (B20 0.3, D20 0.3, E20 0.4, no F):

| File | Date/vote blend | SHA-256 | Submitted (KST) | Kaggle public |
|---|---:|---|---|---:|
| 82_full20_B20D20E20x4_votes75 | 0.75 | `f835e6550f4a1f9423215631c78a579b1a6ffe9d5c15f1cdb81f0a29c37006c5` | 12-18 08:3x | 0.86332 |
| 83_full20_B20D20E20x4_votes50 | 0.50 | `d602951d50d69dfc8e5d5d748c7584c83e20ec8499d8063657c8e3bfa650b966` | 12-18 08:3x | 0.86252 |

Dropping the original F costs 0.40pp (81 vs 82): the 18k-trained F still adds diversity. File 81 (0.86735) stays final.
The base variant (`final_B20_D20_E20`, no date/vote blend) was not submitted.

### Query-specific top-10 allocation on file 81 (files 84-86) -- new best 0.87108

Codex's `full20/competition81.py` fits a small listwise linear re-scorer (softmax over each query's 110 candidates, including 50 with training reviews and 60 without,
L2 1.5) on the 3/2 proxy with the 18k encoders. Its features are within-query contrasts only: the file-81 score, a
train-product indicator and their product, and the spreads of the top memory and catalog scores (1st vs 5th and 10th,
10th memory vs 10th catalog). It decides per query how many of the 10 slots go to training (memory) products;
the order inside each group is unchanged. `full20/build_gap81.py` writes the variants from file 81's cached scores.

| File | Variant | SHA-256 | Submitted (KST) | Kaggle public |
|---|---|---|---|---:|
| 84_full20_81_gap50 | half file-81 scores, half re-scored | `edc734fac4b7543cebbb23341925dee1def045ce26cc9e1a789adbecde54142a` | 12-18 08:4x | 0.86514 |
| **85_full20_81_gap_fixed** | re-scored, memory share fixed to file 81's (3.98 of 10 slots on average) | `81065921a5017ce27d808ee8686e42496faf5d6faaee4e14b1f6a103334a40c2` | 12-18 08:4x | **0.87108** |
| 86_full20_81_gap100 | re-scored, free share | `13c86e5b23481a64aab8254461c69dcbf86627fa0a4913ebd830ecbb957da269` | 12-18 08:4x | 0.86061 |

Moving slots between queries while keeping the overall memory share gains +0.37pp; letting the proxy-fitted model
also change the overall share loses 0.67pp (the 3-vs-2 proxy has a different seen/unseen balance than the test).
File 85 is now `submissions/2022130213_final.csv`.

### Fewer memory slots on file 85 (files 87, 88) -- new best 0.87742

Same models, date/vote blend and per-query allocation as file 85; only the average number of training (memory)
products in the top 10 is lowered from 3.98. Candidates built by Codex (`preview_85_slots*`).

| File | Memory slots (mean of 10) | SHA-256 | Submitted (KST) | Kaggle public |
|---|---:|---|---|---:|
| 85_full20_81_gap_fixed | 3.98 | `81065921a5017ce27d808ee8686e42496faf5d6faaee4e14b1f6a103334a40c2` | 12-18 08:42 | 0.87108 |
| 87_full20_85_slots350 | 3.50 | `1d17d10621b58319e4e990383486283e4de2632ffea9346c6ee3b852498f8574` | 12-18 09:03 | 0.87571 |
| **88_full20_85_slots320** | **3.20** | `48de4a36fa00c315147982f9e0f11c57977792ddb57e91b549305385983c77af` | 12-18 09:04 | **0.87742** |

3.98 -> 3.50 gives +0.46pp, 3.50 -> 3.20 another +0.17pp. `preview_85_slots380` (3.80) was not submitted
because 3.50 already beat file 85. File 88 is now the local `submissions/2022130213_final.csv`; the report text and PDF
are not updated yet.

| File | Memory slots (mean of 10) | SHA-256 | Submitted (KST) | Kaggle public |
|---|---:|---|---|---:|
| 89_full20_85_slots260 | 2.60 | `4929d54b014129bb65e036660bf4522d513000d05c429cd5540eead638f4734a` | 12-18 09:05 | 0.87712 |

2.60 slots is 0.03pp below 3.20 (file 88): the curve has flattened between 2.6 and 3.2. File 88 (0.87742) stays the
local final file.

### Superseded submission † (2026-12-18)

- File 88 (SHA-256 `48de4a36fa00c315147982f9e0f11c57977792ddb57e91b549305385983c77af`) was resubmitted under the
  required name `2022130213_final.csv` (12-18 09:2x KST): public 0.87742. Kaggle team name `korea-dt-08` checked.
- `run_pipeline.sh` stage 9 rebuilds it. Verified from a fresh clone with the course data, the v1.0 embeddings and the
  v1.1 ZIPs (stages 1-7 skipped, CPU only): the script printed "SHA-256 ... matches file 88"; stage 8 wrote
  `reference_file69.csv` with md5 `aaff267970347952591f42833d5e1fd7` (file 69).


### File 88 report checks (2026-12-18)

The calibration design had 2,000 queries, 110 candidates and eight features. Recomputing the final
coefficients on the 1,876 eligible queries reproduced the stored values exactly. The five held-out
folds at 3.20 slots gave 304, 287, 301, 295 and 299 hits, summing to 1,486/2,000. Queries missing
the correct candidate stayed in the denominator. The case-study counts and ranks are in REPORT_NOTES.md.
