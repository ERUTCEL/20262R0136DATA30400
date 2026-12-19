# DATA304 | 전체 데이터 재학습 실험 기록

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

2026년 12월 17일 시작 · 시각은 한국시간 · 평가 지표는 Recall@10

**목표는 공개 점수 0.88이다.** 12월 14일 기록된 기준 제출본은 0.84640이다. 12월 17일 23시 34분 기준 파일 81은 **0.86735**로, 목표까지 1.265%p 남았다. 공개 평가 집합의 크기는 확인하지 않았다. 전체 테스트 행 수로 공개 점수의 정답 수를 역산하지 않는다.

## 1. 평가 기록

| 구분 | 모델과 후처리 | 측정 조건 | Recall@10 |
|---|---|---|---:|
| 파일 58 | B+D+E+F, 리뷰 날짜 근접도 | Kaggle 공개, 기존 RESULTS.md | 0.83794 |
| 파일 61 | 파일 58 + 날짜 구간 겹침 | Kaggle 공개 | 0.84520 |
| 파일 69 | 파일 61 + 같은 상품에 몰리는 점수 보정 | Kaggle 공개 | **0.84640** |
| 파일 73 | 별도 리뷰 인코더 50% 혼합, τ=0.34 | Kaggle 공개 | 0.84560 |
| 파일 76 | B20 30%, D20 30%, 기존 E 20%, 기존 F 20%, 파일 69 방식 | Kaggle 공개 | 0.84590 |
| 파일 77 · votes50 | 같은 네 모델, 고정된 후보에 날짜·투표 보정 50% 혼합 | Kaggle 공개 | 0.86514 |
| 파일 78 | 동일 후보, 날짜·투표 보정 75% | Kaggle 공개 | 0.86554 |
| 파일 79 | 동일 후보, 날짜·투표 보정 100% | Kaggle 공개 | 0.86383 |
| 파일 81 | 78번에서 E만 E20으로 교체, 기존 F와 75% 보정 유지 | Kaggle 공개 | **0.86735** |

12월 14일 기준본은 `submissions/kaggle/69_ov05_claim_b20_a50.csv`이며 MD5는 `aaff267970347952591f42833d5e1fd7`이다. 새 파일은 별도 디렉터리에 둔다. 공개 점수는 제출 시각과 CSV 이름, 해시 또는 모델 조합이 연결된 기록에서 확인한다. Kaggle 제출과 점수 조회는 Claude가 담당한다.

## 2. 학습 데이터와 방법

각 질의는 동일 상품 리뷰 5개로 구성한다. 50,000개 상품 중 정답이 상위 10개에 있으면 성공이다. 기존 실험은 서로 다른 18,000개 상품으로 학습하고 2,000개 상품을 검증에 사용했다. 이번에는 두 분할을 합쳐 500개 범주, 20,000개 상품, 리뷰 100,000개로 재학습한다. 테스트 질의는 19,858개다.

기본 실행은 리뷰당 최대 50단어, 최대 길이 384토큰, 배치 64, 에포크당 313배치다. 같은 세부 범주 상품을 8개씩 묶고 정답과 유사한 오답 상품을 추가한다. 질의와 상품을 연결하는 양방향 InfoNCE에 리뷰 5개를 3개와 2개로 나눈 두 묶음 사이의 InfoNCE를 가중치 1로 더한다. AdamW, 초기 학습률 0.00002, 유사도 배율 20, 혼합 정밀도, 시드 42를 사용했다.

전체 학습에서는 별도의 검증 집합이 없다. 내보낸 val 배열에는 학습에 사용한 2,000개 상품의 질의가 들어 있다. 이 배열로 일반화 성능을 측정하지 않는다. 학습 손실은 수렴 상태를 보여 주며, 모델 선택은 별도 실험과 제출 결과로 판단한다.

### 학습 기록

| 모델 | 시작 | 임베딩 ZIP 준비 | 완료 에포크 | 첫 손실 → 마지막 손실 | 임베딩 차원 |
|---|---|---|---:|---|---:|
| B20 · MiniLM-L6 | 12/17 15:09:04 | 15:39:44 | 8/8 | 3.1468 → 2.2801 | 384 |
| D20 · MPNet-base | 12/17 15:39:45 | 19:04:59 | 8/8 | 2.6519 → 1.5818 | 768 |

| 모델 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B20 | 3.1468 | 2.6836 | 2.4987 | 2.4660 | 2.4057 | 2.3185 | 2.3191 | 2.2801 |
| D20 | 2.6519 | 2.1592 | 1.9925 | 1.8524 | 1.7645 | 1.6754 | 1.6201 | 1.5818 |

실행 장비는 SageMaker NVIDIA L4다. 서버 환경은 PyTorch 2.10.0+cu128, Sentence Transformers 6.3.0, Transformers 5.20.2, NumPy 2.2.6이다. ZIP 준비 시각은 학습과 임베딩 추출을 모두 포함한다. 배정 GPU 시간의 잔량이나 실제 과금 시간은 확인하지 않았다.

후속 계획은 E20, F20, Dlong, Elong, Bhard, Dhard, Ehard 순이다. E20은 RoBERTa-large, F20은 E20의 추가 학습이다. long은 입력 길이를 480토큰까지 늘리고 hard는 어려운 오답을 두 개씩 사용한다. 완료 여부는 READY 기록과 ZIP 검증 결과로 구분한다.

## 3. 후보 순위 산출

각 모델의 코사인 유사도에서 여러 질의에 두루 높은 점수를 받는 상품의 영향을 줄인다. MiniLM, MPNet, RoBERTa 계열에 각각 0.3, 0.3, 0.4를 배정하고 계열 내 확보된 새 모델에 균등 분배한다. 새 모델이 없는 계열에는 기존 모델을 쓴다. 이 가중치는 기존 제출 구성에서 가져왔다.

학습 상품에는 리뷰 유사도와 작성 시기 정보를 추가한다. 리뷰 유사도를 m, 두 리뷰 집합 사이의 최소 날짜 차이를 d일, 두 기간의 겹침을 짧은 쪽 기간으로 나누고 −1에서 1 사이로 제한한 값을 o라고 하면 가산점은 다음과 같다.

`0.5 × (m − 0.22) − 0.04 × log(1+d) + 0.05 × o`

질의별로 학습 상품 상위 50개와 나머지 상품 상위 10개를 남긴다. 학습 상품마다 질의 간 점수의 log-sum-exp를 구해 중앙값보다 높으면 감점한다. 배율은 20, 보정 강도는 0.5다. 합친 후보 중 점수가 높은 10개를 출력한다.

## 4. 로컬 비교 실험

### 리뷰 날짜와 ‘도움이 됨’ 투표 수

기존 인코더를 사용했다. 학습 상품 18,000개에서 리뷰 3개와 2개를 연결한 정답 쌍 18,000개, 같은 세부 범주에서 다른 상품과 연결한 오답 쌍 72,000개로 히스토그램 기반 그래디언트 부스팅 분류기를 훈련했다. 날짜 분포와 log(1+투표 수)의 차이를 입력했다. 반복 110회, 최대 잎 15개, 잎당 최소 100개, 학습률 0.075다.

검증 상품 2,000개에서 리뷰 3개를 질의로 사용했고 그중 1,000개에만 나머지 리뷰 2개를 비교용으로 제공했다. 첫 실험에서 상품 설명 상위 300개와 리뷰 상위 100개를 합쳐 5개 폴드로 보정값을 선택했다. 날짜 공식은 0.7020, 날짜·투표 모델은 0.7370이었다. 99건을 새로 맞히고 29건을 놓쳤다. 근거는 `diagnostic.json`이다.

두 번째 실험에서는 같은 데이터에서 기존 고정 날짜 공식으로 비교 리뷰가 있는 후보 50개와 그 외 10개를 선택했다. 1,660개 질의의 정답이 후보에 남았다. 후보 밖 340건도 오답에 포함했다. 새 보정값은 분류기 결정값에 log(4)를 더하고 −7에서 7로 제한한 뒤 0.05를 곱하고 0.225를 뺀 값이다. 리뷰 유사도 항 0.5m은 유지했다. 각 방식에 동일하게 상품별 점수 집중 보정을 적용했다.

| 날짜·투표 보정 비중 | 정답 수 / 2,000 | 전체 | 비교 리뷰 있음 | 비교 리뷰 없음 | 새로 맞힘 / 놓침 |
|---|---:|---:|---:|---:|---:|
| 0% | 1,320 | 0.6600 | 0.639 | 0.681 | 기준 |
| 50% | 1,439 | 0.7195 | 0.763 | 0.676 | 130 / 11 |
| 100% | 1,481 | 0.7405 | 0.841 | 0.640 | 208 / 47 |

100% 방식은 전체 적중률이 가장 높지만 비교 리뷰가 없는 집단에서 4.1%p 하락했다. 50% 방식의 해당 하락폭은 0.5%p여서 실전 비교용으로 선택했다. 검증 자료를 반복 사용했고 실전은 리뷰 5개 대 5개이며 점수 집중 보정의 질의 수도 다르다. 이 차이를 공개 점수에 더해 예측할 수 없다. 근거는 `vote_check.py`와 `vote_check.json`이다.

### 긴 리뷰의 추가 정보

기존 검증 상품 2,000개의 리뷰 5개를 사용하고 비교 리뷰를 제공하지 않았다. 기존 상위 50개 안에서 앞 50단어와 그 이후의 상품명·설명 일치 정보를 나누어 5개 폴드로 재정렬했다. 0.7535에서 0.7660으로 변했고 68건을 새로 맞히고 43건을 잃었다. 이 실험은 긴 입력을 시험한 동기다. 실제 long 모델의 성능은 별도 평가해야 한다. 근거는 `boundary.json`이다.

## 5. 재현과 산출물

실험 작업 폴더는 `Documents/ChatGPT/New project/DATA304_research`다. 세부 학습 설정은 `queue20.py`, 전체 학습 노트북은 `DATA304_full20_v16.ipynb`이다. 백업 폴더 `backup_20261217_1952`에는 run.log, B20·D20 ZIP 및 SHA256SUMS.txt가 있다. 추가 ZIP은 verified_exports에서 관리한다.

ZIP의 CRC, 전체 입력 해시, 모델별 에포크 수와 유한한 손실, 각 배열의 행 수·ID 순서·벡터 크기를 검사했다. 모델별 ZIP은 임베딩, 메타데이터, 코드, 학습 기록을 담는다. 학습된 가중치는 SageMaker 모델 폴더에 있다.

제출 후보는 `make_full20_submission.py`로 생성한다. `--with-votes`는 50% 보정 후보를 별도 폴더에 추가하며 `--final`은 학습 종료 후 사용한다. 각 디렉터리의 `submisson.csv`와 `2022130213_final.csv`는 내용이 같다. build.json에 모델 가중치, 입력 해시와 CSV SHA-256을 저장한다.

## 6. 시간순 점검 기록

| 일시 KST | 확인한 사실 | 근거 및 조치 |
|---|---|---|
| 12/17 15:08 | 전체 데이터 학습 시작 | 인스턴스 ku-bda-08, 실행 상한 24시간 |
| 12/17 19:54 | B20·D20 완료, E20 300/1,252 스텝 관측 | 두 ZIP 검증 및 백업. 저장된 로그는 250스텝, 300스텝은 노트북에서 확인 |
| 12/17 20:28 | 중간본 생성 | submissions/preview_B20_D20, 19,858개 질의마다 서로 다른 유효한 상품 10개. 기준 제출 대비 순서 포함 19,418행 변경. 정확도 변화는 미확인 |
| 12/17 20:32 | 후보 50+10개에서 날짜·투표 보정 비교 | 실전 비교용으로 50% 혼합을 선택 |
| 12/17 20:36 | 보고서 기준본 점검 | main.pdf 7쪽, 초록 0.84640과 표 1의 0.8464 일치. Git에서 aeb6ab0의 PDF 추가와 현재 추적 파일 확인 |
| 12/17 20:38 | submissions/preview_B20_D20_votes50 검증 | 19,858행 모두 통과. 기존 중간본과 비교해 14,314행에서 상위 10개 상품 구성이 달라졌다. 이 차이만으로 성능 방향을 알 수 없다. |

### 중간본 CSV 식별자

| 작업 폴더 기준 경로 | 두 CSV에 공통인 SHA-256 |
|---|---|
| submissions/preview_B20_D20 | `fefbc8766810559f5506110ac009f24c6d5b42775c7f2cf71dd20e1614a960f7` |
| submissions/preview_B20_D20_votes50 | `efd866976a980994d5369cc5c272f16bc9f7b48504229e30e97462c1d6d30bfb` |

### 이후 점검 기록

12/17 21:28 KST · E20 RoBERTa-large의 에포크 1~3 평균 학습 손실은 2.5340 → 1.9924 → 1.7731로 약 30.0% 감소했다. JupyterLab 출력에서 4번째 에포크 950/1,252 스텝 확인. 배치 손실 1.2200은 에포크 평균과 구분했다. 독립 검증 점수는 없다.

## 7. Kaggle 공개 점수 (12/17 21:30, Claude 제출)

| 파일 | 내용 | Kaggle 공개 |
|---|---|---:|
| 76_full20_B20D20.csv (md5 c8aae499) | 전체 학습 중간본, 파일 69 방식 | 0.84590 |
| **77_full20_B20D20_votes50.csv** (md5 49fd481d) | 중간본 + 날짜·투표 보정 50% | **0.86514** (새 최고) |

파일 69 → 76은 −0.050%p, 동일 인코더에서 보정만 바꾼 76 → 77은 +1.924%p다. 기존 최고점 69 → 77의 순증은 +1.874%p다. 77을 `submissions/2022130213_final.csv`로 교체했다.

12/17 21:32 KST · RESULTS.md와 제출 파일 76·77을 대조했다. 두 파일이 각각 로컬 중간본과 SHA-256까지 일치한다. 현재 학번 CSV의 해시는 파일 77과 같다. B20과 D20만 2만 상품으로 재학습했으며 E와 F는 기존 모델이다. 0.86514는 공개 점수다. 보고서 본문 및 PDF는 최종 일괄 편집까지 보류한다.

12/17 21:35 KST · E20 4번째 에포크 1,000/1,252스텝(79.9%). 최근 배치 손실 1.6431, 직전 완료 에포크 평균 1.7731. 노트북 출력 및 run.log 수정 시각(21:28) 확인. B20·D20 외에 새 READY ZIP이나 종료 오류가 없다. 파일 77의 공개 점수 0.86514 유지.

### 75% 및 100% 보정 비교

| 파일 | 내용 | Kaggle 공개 |
|---|---|---:|
| 78_full20_votes75.csv | 보정 75% | **0.86554** (새 최고, 최종 파일로 교체) |
| 79_full20_votes100.csv | 보정 100% | 0.86383 |

12/17 21:50 KST · 78번은 76번 대비 +1.964%p, 77번 대비 +0.040%p, 69번 대비 +1.914%p이다. 기존 E와 F를 유지했다. E20 비교에서는 기존 E만 바꾸고 75% 보정과 나머지 가중치를 유지한다. 마지막으로 확인한 E20은 4에포크 1,150/1,252스텝이며 결과는 아직 미확인이다.

## 8. E20 단독 교체 비교 (2026-12-17 22:17 KST)

- 21:58:19에 E20 학습을 마치고 임베딩 내보내기를 시작했다. 22:08:51에 `full20_E20.zip`이 준비됐다. 2만 상품을 모두 학습에 사용했고 4개 에포크의 평균 학습 손실은 2.5340 → 1.9924 → 1.7731 → 1.6251이었다. 별도 검증 점수는 없다.
- 78번에서 기존 E만 E20으로 바꿨다. B20 0.3, D20 0.3, E20 0.2, 기존 emb11_F 0.2와 날짜·투표 보정 75%를 적용했다. 공개 Recall@10 비교 기준은 78번 0.86554다. 보고서 초록은 이 값을 그대로, 표는 0.8655로 반올림해 표시한다.
- 22:17:33에 비교용 CSV 생성 완료. 19,858개 질의의 ID와 순서, 질의당 서로 다른 카탈로그 상품 10개, ZIP 3개의 SHA-256 및 두 CSV의 동일성을 검증했다. 78번과 상위 10개 상품 집합이 달라진 질의는 9,120개다. 이 수치만으로 성능의 방향은 판단할 수 없다.
- 제출 준비 완료. 22:17 기준 E20 공개 점수는 대기 중이다. 78번 원본과 기존 최종 CSV를 보존했다.
- 로컬 폴더 `~/Documents/ChatGPT/New project/DATA304_research/submissions/preview_B20_D20_E20_legacyF_votes75/` 안에 `2022130213_final.csv`, `submisson.csv`, `build.json`을 저장했다.
- 두 CSV의 SHA-256은 `8d1f5b33b6c51dbd228e2af6382c95f0b7326016413544e29aec025a7551756e`이다.
- E20 ZIP의 SHA-256은 `f51446a79f58d815ea2af8ed3f378d5a27425977f4a4b2799509f24e9837e3b3`이다.

12/17 22:37 KST · F20은 22:08:52에 E20 가중치에서 학습률 0.00001로 시작했다. run.log(22:35 갱신)와 노트북에서 1/4에포크, 전체 150/1,252스텝을 확인했다. 최근 배치 손실은 1.7458이며 첫 에포크 평균은 아직 없다. B20·D20·E20 외 새 READY나 오류는 없다. E20 비교본 두 CSV의 SHA-256이 build.json과 일치한다. 공개 점수는 아직 기록되지 않아 78번 0.86554가 기준이다.

## 9. E20 공개 점수 (2026-12-17 23:19 KST 제출, Claude)

| 파일 | 모델 조합 | 보정 | SHA-256 | Kaggle 공개 |
|---|---|---:|---|---:|
| **81_full20_B20D20E20F_votes75.csv** | B20 0.3, D20 0.3, E20 0.2, 기존 F 0.2 | 75% | `8d1f5b33b6c51dbd228e2af6382c95f0b7326016413544e29aec025a7551756e` | **0.86735** (새 최고) |

78번(0.86554) 대비 +0.181%p, 69번 대비 +2.095%p. E만 E20으로 바꾼 통제 비교다. 81을 `submissions/2022130213_final.csv`로 교체했다(같은 내용의 `submisson.csv`는 제출하지 않음).

12/17 23:34 KST · Claude의 23:19 제출 기록과 RESULTS.md를 대조했다. 81번 보관본과 현재 최종 CSV는 8절의 검증본 두 파일과 SHA-256이 모두 같다. 78번 원본도 보존됐다. 81번에는 기존 F가 들어갔다.

F20은 4개 에포크 중 2개를 마쳤다. run.log(23:32 갱신)와 노트북 출력에서 평균 학습 손실 1.4150 → 1.2875, 두 번째 체크포인트 저장을 확인했다. 에포크당 313스텝으로 626/1,252스텝을 완료했다. 마지막으로 출력된 600스텝의 배치 손실은 1.6079다. 새 READY ZIP이나 오류는 없다.

## 10. F20 학습 및 연결 확인 (2026-12-18 KST)

- 00:36 점검분 복구 · 기존 JupyterLab 화면에서 확인한 마지막 출력은 3번째 에포크 900/1,252스텝(배치 손실 1.0951)이었다. 파일 목록의 run.log 갱신 시각은 00:26이었다. 커널 연결이 끊겼지만 SageMaker 인스턴스는 InService 상태였다.
- 00:55 재접속 · 같은 인스턴스의 새 JupyterLab 세션에서 run.log를 직접 읽었다. 3번째 에포크의 평균 학습 손실은 1.2713으로, 1·2번째의 1.4150과 1.2875에 이어 감소했다. 체크포인트 저장 후 4번째 에포크 1,200/1,252스텝(95.8%, 배치 손실 1.1578)까지 진행했다. 학습 셀을 다시 실행하지 않았다.
- 00:57 재확인 · 서버 로그에 F20의 4번째 에포크 완료(총 1,252스텝, 누적 167.8분)와 model_F20 저장이 기록됐다. 00:56:49에 emb_F20 내보내기가 시작됐다. 커널 상태 표시는 재연결 후 Unknown이어서 서버 로그와 파일 목록으로 확인했다. 이 시점에는 아직 full20_F20.zip의 READY 기록이 없다.

| F20 에포크 | 평균 학습 손실 | 누적 시간(분) |
|---|---:|---:|
| 1 | 1.4150 | 45.9 |
| 2 † | 1.2875 | 83.8 |
| 3 | 1.2713 | 129.6 |
| 4 † | 1.3140 | 167.8 |

마지막 평균 손실은 3번째보다 0.0427 올랐다. 2만 상품을 모두 학습에 썼으므로 독립 검증 점수는 없다. F20의 공개 점수는 아직 없으며 비교 기준은 81번(0.86735, 기존 F)이다.

## 11. 인스턴스 정지 확인 및 로컬 제출 후보 검증 (2026-12-18 KST)

- 04:38~04:44 · 수업용 SageMaker 인스턴스가 Stopped로 표시됐다. 결과 회수를 위해 시작을 요청했으나 AWS가 계정 정책상 StartNotebookInstance를 명시적으로 거부했다. 정지 시각과 사유, GPU 잔여량은 확인하지 못했다. 학습은 재실행하지 않았다.
- F20은 4에포크를 마쳤고 마지막 평균 손실은 1.3140이다. 00:56:49 내보내기 시작 이후의 run.log와 F20 ZIP은 회수하지 못했다. Dlong, Elong, Bhard, Dhard, Ehard의 진행 여부도 확인되지 않았다. 로컬 백업의 이전 로그를 종료 로그로 간주하지 않았다.
- 04:54 · B20 0.3, D20 0.3, E20 0.4로 기준 방식 및 날짜·투표 보정 두 가지를 생성했다. 세 ZIP은 81번 생성 때 사용한 파일과 해시가 일치한다. 각 후보의 질의 ID와 순서, 19,858행, 행마다 중복 없는 카탈로그 상품 10개, build.json의 모델·가중치와 해시를 검증했다.
- 아래 폴더는 작업 폴더 내 `DATA304_research/submissions/` 기준이다. 각 폴더의 `2022130213_final.csv`와 `submisson.csv`는 동일하다. 변경 질의 수는 81번과 비교해 상위 10개 상품 집합이 달라진 질의 수다.

| 후보 폴더 | SHA-256 | 변경 질의 수 | 공개 점수 |
|---|---|---:|---|
| `final_B20_D20_E20` | `a5aaa5746c4cdd381c9a9ce6218e5615b095c1ebb9765e1ca000b0ad8a086c35` | 17,784 | 미제출 |
| `final_B20_D20_E20_votes50` | `d602951d50d69dfc8e5d5d748c7584c83e20ec8499d8063657c8e3bfa650b966` | 13,863 | 0.86252 (83번) |
| `final_B20_D20_E20_votes75` | `f835e6550f4a1f9423215631c78a579b1a6ffe9d5c15f1cdb81f0a29c37006c5` | 11,201 | 0.86332 (82번) |

보정 75% 후보는 81번의 기존 F 비중 0.2를 E20으로 옮긴 비교다. F20은 포함되지 않았다. 위 수치로 성능 변화를 판단할 수 없다. 현재 최종 CSV는 공개 Recall@10 0.86735인 81번과 동일한 해시를 유지한다. 목표 0.88까지 1.265%p 남았다.

- 04:57 KST · 백업·다운로드 폴더와 실험 기록을 재확인했다. F20 ZIP과 종료 로그, 새 공개 점수는 추가되지 않았다. 최종 CSV의 SHA-256은 81번과 일치한다. 직전 AWS 권한 거부 이후 인스턴스 시작 요청이나 후보 생성을 반복하지 않았다.
- 05:37 KST · 로컬 후보 3종의 CSV 6개를 다시 대조했다. 각 파일의 SHA-256은 위 표와 일치하고 최종본은 81번(0.86735) 그대로다. 새 ZIP·종료 로그·공개 점수 기록은 없다. AWS 시작 권한 거부로 F20 내보내기 완료 여부는 여전히 확인할 수 없다.
- 07:19 KST · B20·D20·E20의 백업본과 다운로드본 모두 81번 build.json에 기록한 SHA-256과 일치했다. 최종 CSV도 81번과 동일하다. 추가 ZIP이나 종료 로그, 새 점수 기록이 없어 F20은 내보내기 시작까지만 확인된 상태로 유지했다.
- 07:32 KST · 후보 3종의 build.json을 대조했다. 모두 81번과 입력 데이터 4종 및 B20·D20·E20 ZIP 해시가 일치한다. 세 후보끼리는 모델 가중치가 같고 순위 산정 방식만 다르다(base, votes50, votes75). 새 F20 ZIP·종료 로그·점수 기록은 없다.

## 12. F20 없이 질의별 추천 비중 조정 (12/18 08:25 KST)

81번의 B20·D20·E20·기존 F(0.3/0.3/0.2/0.2)와 날짜·투표 보정 75%를 유지했다. 학습 리뷰가 있는 상품과 없는 상품의 상위 점수 차이로 두 그룹의 상대 점수를 조정했다. 각 그룹 내부 순서는 고정했다. 81번의 SHA-256을 재현한 뒤 후보 세 가지를 생성했고, 각 폴더의 두 CSV가 동일하며 각 19,858행, 행마다 서로 다른 카탈로그 상품 10개임을 확인했다.

로컬 검증에서는 기존 18,000개 학습 모델과 검증 2,000개를 사용했다. 리뷰를 3개와 2개로 나누고 절반만 비교 리뷰를 제공했다. 5개 분할에서 순위 보정 모델을 교차 검증했다. 기준은 1,468건(0.7340)이고 다른 질의와의 경쟁만 반영하면 1,467건이었다. 전체 보정은 분할별 +2/+6/+8/+2/+4건이지만, 학습 리뷰가 없는 그룹에서는 24건 감소했다. 아래 수치는 5개 대 5개의 실제 평가 결과와 구분한다.

| 작업 폴더 DATA304_research/submissions 하위 폴더 | 로컬 Recall@10 | 회복 / 손실 | 81번 대비 변경 질의 | SHA-256 | 공개 점수 |
|---|---:|---:|---:|---|---|
| preview_81_gap50 | 0.7425 | 31 / 14 | 8,570 | edc734fac4b7543cebbb23341925dee1def045ce26cc9e1a789adbecde54142a | 0.86514 (84번) |
| preview_81_gap100 | 0.7450 | 47 / 25 | 13,724 | 13c86e5b23481a64aab8254461c69dcbf86627fa0a4913ebd830ecbb957da269 | 0.86061 (86번) |
| preview_81_gap_fixed | 0.7390 | 27 / 17 | 10,155 | 81065921a5017ce27d808ee8686e42496faf5d6faaee4e14b1f6a103334a40c2 | 0.87108 (85번) |

gap50은 기존 점수와 새 점수를 절반씩 섞고, gap100은 새 점수를 전부 적용한다. gap_fixed는 학습 리뷰가 있는 상품의 전체 평균 추천 수를 81번과 같은 3.980개로 맞춘다. 보정값을 바꾼 9개 조건에서 gap50과 gap_fixed는 모두 기준을 넘었고 gap100은 8개에서 넘었다. 같은 표본을 다시 사용한 민감도 분석이다. 공개 최고점은 81번 0.86735로 유지했다. F20 ZIP과 종료 로그 회수는 별도 과제다.

- 08:32 KST · 81번과 후보 CSV를 직접 대조했다. 19,858개 질의의 순서가 같고 추천 상품 교체 수는 gap50 10,290개, gap100 22,068개, gap_fixed 14,226개로 집계 파일과 일치했다. 교체 수는 정답 수와 별개다. 이 시점에 gap 후보의 공개 점수와 F20 ZIP·종료 로그는 확인되지 않았다.

## 13. F 제외 E20 0.4 후보 (2026-12-18 08:3x KST 제출, Claude)

| 파일 | 모델 조합 | 보정 | SHA-256 | Kaggle 공개 |
|---|---|---:|---|---:|
| 82_full20_B20D20E20x4_votes75.csv | B20 0.3, D20 0.3, E20 0.4 | 75% | `f835e6550f4a…` | 0.86332 |
| 83_full20_B20D20E20x4_votes50.csv | B20 0.3, D20 0.3, E20 0.4 | 50% | `d602951d50d6…` | 0.86252 |

기존 F를 빼면 81번 대비 −0.40%p. 기존 F가 여전히 다양성을 더한다. 81번(0.86735)을 최종으로 유지한다. base 후보는 보정이 없어 제출하지 않았다. AWS 권한 거부로 F20 내보내기는 회수하지 못했다.

- 08:34 KST · Claude가 남긴 82·83번의 전체 SHA-256을 로컬 후보와 대조해 11절 표를 갱신했다. 보정 75%를 유지한 81→82는 −0.403%p, F가 없는 상태에서 보정 비중만 바꾼 82→83은 −0.080%p다. 두 파일 모두 12절의 gap 후보와 구별한다.

## 14. 질의별 상위 10개 배분 gap 후보 (2026-12-18 08:4x KST 제출, Claude)

| 파일 | 내용 | SHA-256 | Kaggle 공개 |
|---|---|---|---:|
| 84_full20_81_gap50.csv | 81번 점수와 재채점 점수 절반씩 | `edc734fac4b7…` | 0.86514 |
| **85_full20_81_gap_fixed.csv** | 재채점, 학습 상품 평균 추천 수를 81번과 같은 3.98개로 고정 | `81065921a501…` | **0.87108** (새 최고) |
| 86_full20_81_gap100.csv | 재채점 점수 전부 적용 | `13c86e5b2348…` | 0.86061 |

81번 대비 gap_fixed +0.373%p, gap50 −0.221%p, gap100 −0.674%p. 전체 비중을 81번에 고정하고 질의 간 배분만 바꾼 것이 효과가 있었다. 85를 `submissions/2022130213_final.csv`로 교체했다. 목표 0.88까지 0.892%p.

- 08:50 KST · Claude의 결과 기록과 84~86번 제출 보관본, 로컬 생성본의 SHA-256을 대조했다. 세 파일 모두 19,858행이며 81번과 질의 순서가 같고 행마다 상품 10개가 서로 다르다. 현재 최종 CSV는 85번과 바이트 단위로 동일하다. 85번은 81번과 전체 추천 비중을 맞추면서 10,155개 질의에서 추천 상품을 바꿨다.

## 15. 85번 추천 비중 조정 (2026-12-18 KST)

08:54부터 81·85·86번을 바이트 단위로 재현하고 85번의 학습 상품 평균 추천 수만 바꿨다. B20·D20·E20·기존 F와 날짜·투표 보정 75%, 두 그룹 내부 순위는 유지했다. 학습 상품을 질의마다 같은 개수로 고정하지 않고 전체 19,858개 질의에서의 평균만 조정했다.

아래는 DATA304_research/submissions 하위 폴더다. 제출 파일명은 각 폴더의 submisson.csv이며 2022130213_final.csv와 해시가 일치한다. 변경 질의 수와 교체 상품 수는 85번 대비 수치다. 로컬은 이전 18,000개 학습 모델의 3 대 2 리뷰 분할에서 2,000개 질의를 5개 폴드로 나눈 결과다. 이번 표는 로컬과 실제 데이터 양쪽에 같은 목표 평균을 적용했다. 로컬 3.98개는 0.7430이고, 12절에서 로컬 자체 평균 3.1125개를 적용한 0.7390과 구별한다.

| 폴더 | 평균 목표 | 로컬 Recall@10 | 변경 질의 | 교체 상품 | SHA-256 | Kaggle 공개 |
|---|---:|---:|---:|---:|---|---|
| preview_85_slots380 | 3.80 | 0.7435 | 3,481 | 3,575 | 96d6175161b9f26cae4ff01bb00da5d091bb4556dbe8404b3f172342a49f564d | 미제출 |
| preview_85_slots350 | 3.50 | 0.7440 | 8,241 | 9,533 | 1d17d10621b58319e4e990383486283e4de2632ffea9346c6ee3b852498f8574 | 0.87571 (87번) |
| preview_85_slots320 | 3.20 | 0.7430 | 11,661 | 15,490 | 48de4a36fa00c315147982f9e0f11c57977792ddb57e91b549305385983c77af | **0.87742 (88번)** |
| preview_85_slots280 | 2.80 | 0.7375 | 14,470 | 23,433 | 06414c588ba6dc378d179f321a9ee2f0a01d42cc522a3944a6feb9c6044a4374 | 미제출 |
| preview_85_slots260 | 2.60 | 0.7355 | 15,449 | 27,405 | 4929d54b014129bb65e036660bf4522d513000d05c429cd5540eead638f4734a | 0.87712 (89번) |

09:07 · Claude가 기록한 87~89번 공개 점수와 제출 보관본을 로컬 파일의 SHA-256으로 대조했다. 88번은 85번보다 0.634%p, 89번보다 0.030%p 높다. 88번을 현재 최종본으로 유지했다. `submissions/2022130213_final.csv`는 88번 제출본과 바이트 단위로 일치하며, 질의 19,858개 각각에 중복 없는 상품 10개가 있다. 공개 목표 0.88까지 0.258%p 남았다.

### 2026-12-18 · 88번 최종 재현 점검 (KST)

- 09:26 격리한 작업 폴더에서 과제 데이터와 릴리스 v1.0의 기존 F, v1.1 B20·D20·E20으로 분할과 CPU 점수 캐시를 새로 생성했다. 저장된 `competition81.json` 계수와 `tune85.py --targets 3.20`을 사용했다. 09:33에는 이 캐시와 기존 69번을 사용해 `run_pipeline.sh`의 9단계도 통과했다. GPU 재학습은 하지 않았다.
- 15:29 최종 점검. `submissions/2022130213_final.csv`와 88번 보관본, 독립 재생성본이 모두 SHA-256 `48de4a36fa00c315147982f9e0f11c57977792ddb57e91b549305385983c77af`로 일치했다. 테스트 질의 19,858개의 ID와 순서가 일치하고, 모든 행에 카탈로그 내 서로 다른 상품이 10개씩 있다.
- B20/D20/E20/기존 F 가중치 0.30/0.30/0.20/0.20, 날짜·투표 보정 75%, 평균 3.20002개다. F20 내보내기 파일은 미확보 상태로 사용하지 않았다. F 제외 3개 비교 조합도 각 CSV 쌍의 행과 해시를 재검증했다. 새 학습이나 손실 기록은 없다.
- 로컬 분할 리뷰 검증은 1,486/2,000(0.7430)이다. Claude가 RESULTS.md에 기록한 지정 파일명 재제출 공개 점수는 0.87742다. 비공개 점수는 확인되지 않았다.
