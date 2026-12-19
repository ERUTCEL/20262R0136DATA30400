# File 131 · current result 0.87350

Use the [current README](README.md) for reproduction and checkpoint eligibility.
The material below is historical. B, C, D, B20, D20, their candidate lists and their
fitted proxy coefficients are excluded from file 131. Do not run the old commands for submission.

# 코드 정리 (기말고사 대비)

DATA304 기말 프로젝트: 리뷰 5개로 이루어진 쿼리마다, 카탈로그 상품 50,000개 중 정답일 가능성이 높은 10개를 고르는 문제. 평가 지표는 **Recall@10**(정답이 상위 10개 안에 있으면 1).

- 최종 점수: **Kaggle 0.80471** (`35_ensBDEF_w30_30_20_20.csv` = `submissions/2022130213_final.csv`)
- 데이터
  - `catalog.json`: 상품 50,000개(제목, 스토어, 특징, 설명)
  - `train_gold.json`: 정답이 붙은 쿼리 20,000개
  - `test_queries.json`: 정답 없는 쿼리 19,858개
  - `category_taxonomy.txt`: 카테고리 체계

---

## 1. 최종 파이프라인 한눈에 보기

```
[학습: GPU]
train_gold ──split.py──► train_split(18,000) / val_split(2,000)
train_split ──biencoder_v7.py──► 바이인코더 B, C→D, E→F
                                  (B: MiniLM, D: MPNet, E/F: RoBERTa-large)

[임베딩 추출: GPU]
각 모델 ──export_embeddings.py──► 상품·쿼리 임베딩(.npy)

[점수 계산 + 제출: CPU]
make_sub_ens.py, 모델 m마다:
  s_m = cos(q, 상품)                                  ← 상품 텍스트와의 유사도
      − (α/β)·logsumexp_{q'∈test} β·cos(q', 상품)     ← inverted softmax (허브 상품 벌점)
      + λ·(cos(q, 그 상품의 train 리뷰) − τ)          ← 리뷰 메모리 (train 상품만)
최종 점수 = 0.3·s_B + 0.3·s_D + 0.2·s_E + 0.2·s_F  → 상위 10개 → 제출 CSV
```

하이퍼파라미터: β=20, α=0.5, λ=0.5, τ=0.48, 시드 42.

---

## 2. 최종 파이프라인 파일 (`src/`, `analysis/`)

### `src/config.py`: 공통 설정
- 경로(`DATA_DIR`, `CKPT_DIR`, `SUB_DIR`)와 상수(`N_CATALOG=50000`, `N_TEST=19858`, `TOP_K=10`)를 모아 둠.
- **`set_seed()`**: Python `random`, NumPy, PyTorch(CUDA 포함)의 시드를 42로 고정. 과제 요구사항(재현성)이고, 모든 학습·추출 스크립트가 시작할 때 호출함.

### `src/data_utils.py`: 데이터 로딩
- `Product`, `ReviewInstance` 클래스로 상품과 쿼리를 표현.
- `load_catalog`, `load_train_gold`, `load_test_queries`, `load_taxonomy`.
- 필드 이름이 달라도 읽히도록 방어적으로 작성. 키가 없으면 실제로 있는 키 목록을 보여 주며 실패.
- `Product.to_text()`는 제목, 스토어, 특징, 설명을 이어 붙여 상품 텍스트를 만듦.

### `src/split.py`: 검증 세트 분리
- `train_gold` 20,000개를 시드 42로 섞어 **train_split 18,000 / val_split 2,000**으로 나눔.
- query_id 단위로 분리하고 카탈로그는 공유하므로 test 상황을 흉내 냄.
- Kaggle은 제출 횟수가 제한되므로 오프라인에서 빠르게 반복하려면 자체 검증 세트가 필요함.
- **주의할 점**: train_gold의 상품은 서로 모두 다르므로 val 상품은 train에 절대 나오지 않음. 그런데 test 상품은 절반 가까이가 train 상품임. 그래서 val로는 "학습 상품과의 관계"를 측정할 수 없음(→ 6절의 교훈).

### `src/biencoder_v7.py`: 핵심 학습 코드 (GPU)
쿼리(리뷰 5개)와 상품을 같은 벡터 공간에 넣는 **바이인코더**를 대조학습(contrastive learning)으로 파인튜닝함.

| 구성 요소 | 내용 | 이유 |
|---|---|---|
| 쿼리 텍스트 `fmt_reviews` | 리뷰마다 앞 50단어로 자르고 ` \| `로 연결 | 길이 제한(384토큰) |
| 데이터 증강 | 리뷰 순서를 섞고, 가끔 임의의 50단어 구간을 사용 | 여러 epoch 동안 같은 텍스트가 반복되지 않게 함 |
| **InfoNCE 손실** `info_nce` | `CE(scale·a·bᵀ, 대각선)`을 쿼리→상품, 상품→쿼리 양방향으로 계산(대칭). scale 20 | 배치 안의 다른 상품이 모두 음성 예제(in-batch negatives) |
| **같은 카테고리 배치** `make_batches` | 같은 세부 카테고리 쿼리 8개씩 묶어 한 배치에 넣음 | 비슷한 상품끼리 구분하는 법을 배움. Recall@10은 이런 혼동에서 갈림 |
| **하드 네거티브 재채굴** `mine_hard_negatives` | 지정 epoch(`--mine-at`) 전에 *현재* 모델로 상위 30개를 뽑고, 정답이 아닌 것 하나를 추가 음성 예제로 사용 | 모델이 실제로 헷갈리는 상품을 학습 |
| **리뷰↔리뷰 손실** `--review-weight` | 같은 상품의 리뷰를 3개와 2개로 나눠 서로 가깝게 만듦 | 리뷰 메모리(쿼리 리뷰 vs train 리뷰) 매칭 능력 향상 |
| **그래디언트 캐시** `--chunk` | ① 배치 전체를 그래디언트 없이 임베딩 → ② 임베딩에 대한 손실의 그래디언트 계산 → ③ chunk 단위로 다시 forward하고 그 그래디언트로 backward. 두 번의 forward는 같은 dropout 시드(`chunk_forward`)를 사용 | GPU 메모리가 배치가 아니라 chunk 크기에 비례 → 큰 모델도 batch 64 가능(in-batch 음성 예제가 많을수록 유리) |
| 혼합 정밀도(fp16), `--resume` | epoch마다 체크포인트를 저장하고 끊기면 이어서 학습 | SageMaker 인스턴스 중단 대비 |
| 평가 | epoch마다 val R@1/10/100 측정, 가장 좋은 모델 저장 | |

학습한 모델(arm):

| arm | 기반 모델 | 학습 | val R@10 (IS 적용) |
|---|---|---|---|
| B | `all-MiniLM-L6-v2` | 8 epoch, 리뷰 손실 | 0.647 |
| C | `all-mpnet-base-v2` | 2 epoch, batch 16 | 0.69 |
| D | C에서 이어서 | 6 epoch, batch 64, 그래디언트 캐시 | 0.715 |
| E | `all-roberta-large-v1` | 4 epoch, batch 64 | 0.709 |
| F | E에서 이어서 | 4 epoch | 0.7065 |

### `src/export_embeddings.py`: 임베딩 추출
- 학습된 모델로 카탈로그 50,000개, val, test, train 쿼리를 임베딩해 float16 `.npy`로 저장함.
- 이후 모든 점수 계산은 이 행렬로 **CPU에서** 함(GPU 시간 절약).

### `analysis/fusion_v7.py`: 공용 함수
- `load`: 임베딩 읽기. `rec`: Recall@K 계산.
- **`bank_lse`**: 상품마다 `logsumexp_q β·cos(q, 상품)`을 쿼리 묶음(bank) 전체에 대해 계산. inverted softmax의 핵심.

### `analysis/make_sub_ens.py`: **최종 제출 파일 생성**
모델마다 점수를 계산하고 가중합한 뒤 상위 10개를 CSV로 씀.
1. **코사인 유사도** `cos(q, 상품)`.
2. **inverted softmax** `− (α/β)·lse(상품)`
   - test 상품은 서로 다르다고 가정(정답이 겹치지 않음).
   - 많은 쿼리에 동시에 가까운 "허브" 상품은 실제로는 그중 하나의 정답일 뿐이므로 점수를 깎음(허브 문제 완화).
   - 라벨을 쓰지 않고 test 리뷰를 쿼리 묶음으로만 사용 → 과제에서 허용됨.
3. **리뷰 메모리** `+ λ·(cos(q, mem) − τ)`
   - train_gold 상품 20,000개에는 정답 리뷰 5개가 있음. 그 리뷰 임베딩과 쿼리가 비슷하면 가산점.
   - test 상품의 약 절반이 train 상품이라는 사실을 이용함. 가장 큰 단일 향상(+4~5pp).
4. 모델별 점수를 **가중합**(앙상블). 정규화 없이 코사인 스케일 그대로 더함.
5. 제출 전에 같은 조합의 val R@10(메모리 없음)을 출력하고, top-1이 train 상품인 비율도 출력함.

### `analysis/ens_grid.py`: 앙상블 가중치 탐색
- 모델별 val 점수(IS 적용)를 한 번 계산해 두고, 합이 1인 0.1 단위 가중치 조합을 모두 평가함.
- val을 홀수/짝수 절반으로 나눠 두 절반이 비슷한지도 확인(과적합 점검).

### `run_pipeline.sh`: 재현 스크립트
- 실행 순서: split → B → C → D → 임베딩 추출 → 제출.
- 단계마다 출력 파일이 이미 있으면 건너뜀. (아직 B+D 기준이라 E·F 반영 필요)

---

## 3. 초기 단계 / 베이스라인 파일 (보고서 비교용)

| 파일 | 역할 | 결과 (Kaggle) |
|---|---|---|
| `src/dummy_baseline.py` | 무작위 예측. 제출 형식 검증용 | – |
| `src/evaluate.py` | 로컬 Recall@10 계산(Kaggle과 같은 지표) | |
| `src/bm25_baseline.py` | **BM25** 어휘 검색. 상품 텍스트가 문서, 리뷰가 질의. `bm25s`는 희소행렬 기반이라 `rank_bm25`보다 훨씬 빠름 | 0.198 |
| `src/dense_retrieval.py` | 사전학습 MiniLM 그대로(제로샷) 코사인 검색. 카탈로그 임베딩 캐시 | 0.357 |
| `src/candidates.py` | 후보 생성 공용 모듈(BM25 / dense / RRF 하이브리드). `exclude` 옵션(train 상품 제외)은 **틀린 가정**이었음(아래 교훈) | |
| `src/candidate_recall.py` | 후보 생성기의 Recall@k = 재정렬로 도달할 수 있는 상한 | |
| `src/ltr_finetune.py` | **크로스 인코더 learning-to-rank** 학습. 쿼리와 상품을 한 입력으로 넣어 점수 1개 출력. pointwise(BCE) 방식과 listwise(정답 + 하드 네거티브에 softmax CE) 방식 | dense+LTR 0.395 |
| `src/predict.py` | 후보 생성 → 크로스 인코더 재정렬 → 상위 10개 → CSV | |
| `src/biencoder_finetune.py` | 첫 바이인코더 파인튜닝(MultipleNegativesRankingLoss, 고정 하드 네거티브 1개, 3 epoch). v7의 전신 | 0.578 |
| `src/rerank_fuse.py` + `src/fuse.py` | 재정렬 점수와 각 채널(dense, 메모리)의 순위를 **순위 융합** `1/(K0+rank)` 가중합으로 결합 | v4: 0.651 |
| `src/memory.py`, `src/make_proxy.py` | 리뷰 메모리 초기 버전과 그 검증용 대리(proxy) 세트(리뷰 3개 vs 2개) | |
| `src/rerank_ce.py` | (후반) B+D+E 상위 50개를 ELECTRA 크로스 인코더로 listwise 재정렬. epoch 1 뒤 val이 +0.005 미만이면 중단하는 **게이트** 포함 | 실행 실패, 미사용 |

크로스 인코더 vs 바이인코더:
- **바이인코더**: 쿼리와 상품을 따로 임베딩. 50,000개 전체 검색이 빠름.
- **크로스 인코더**: 둘을 함께 입력해 더 정밀하지만 느림. 그래서 후보 몇십 개 재정렬에만 쓸 수 있음.
- 이 프로젝트에서는 바이인코더를 잘 학습시키는 쪽이 훨씬 효과적이었음.

---

## 4. 분석 스크립트 (`analysis/`)

| 파일 | 역할 / 발견 |
|---|---|
| `encode_queries.py` | 분석용 쿼리 임베딩 캐시(학습 없음) |
| `cand_table.py` | 후보 생성기별 Recall 표, 상호보완성, 합집합 효과 |
| `rerank_depth.py` | 재정렬 후보 깊이(50/100/200)별 효과. 살려낸 비율과 밀어낸 비율 |
| `qbnorm.py` | 허브 문제 완화 실험. inverted softmax와 CSLS 비교 → **IS 채택** |
| `review_memory.py` | 리뷰↔리뷰 유사도가 train 상품 맞히기에 도움 되는지 대리 실험으로 확인 |
| `overlap.py` | test와 train 상품 겹침 추정. 임베딩 유사도로는 탐지 실패 → Kaggle 점수로 확인(약 45%) |
| `ensemble_v7.py`, `make_sub_v7.py` | 2모델 앙상블 검증, 단일 모델 제출 파일(IS, IS+메모리) |
| `make_sub_claim.py` | "점유" 후처리: top-1이 top-2보다 여유 있게 높은 쿼리가 그 상품을 차지하고, 다른 쿼리 목록에서 제거 |
| `make_rerank_cands.py` | `rerank_ce.py`용 후보 파일(train 하드 네거티브 30개, val/test 상위 50개) |
| `sinkhorn_cands.py`, `sinkhorn_eval.py`, `sinkhorn_sub.py` | inverted softmax를 행/열로 번갈아 반복(Sinkhorn). val 0.752 → 0.82인데 **Kaggle은 0.796으로 하락** |
| `bm25_fuse.py` | 최종 앙상블 + BM25 점수 융합. val 향상 없음 |

---

## 5. 점수 변화

| 단계 | val | Kaggle |
|---|---|---|
| BM25 | 0.183 | 0.198 |
| 제로샷 dense (MiniLM) | 0.344 | 0.357 |
| dense + 크로스 인코더 LTR | 0.377 | 0.395 |
| 파인튜닝 바이인코더 | 0.573 | 0.578 |
| 바이인코더 + 크로스 인코더, 순위 융합 | 0.636 | 0.651 |
| B + inverted softmax | 0.647 | 0.669 |
| B + IS + 리뷰 메모리 | – | 0.714 |
| B+C 앙상블 | 0.715 | 0.771 |
| B+D 앙상블 | 0.732 | 0.787 |
| B+D+E 앙상블 | 0.752 | 0.802 |
| **B+D+E+F 앙상블 (최종)** | 0.7535 | **0.8047** |

(val은 메모리 없이 측정. val 상품에는 train 리뷰가 없기 때문.)

---

## 6. 시험에 나올 만한 개념과 교훈

1. **Recall@10**: 정답이 상위 10개 안에 있는 쿼리의 비율.
2. **in-batch negatives / InfoNCE**: 배치의 다른 정답을 음성 예제로 쓰므로 배치가 클수록 좋음 → 그래디언트 캐시로 큰 배치 확보.
3. **하드 네거티브**: 모델이 헷갈리는 상품을 음성 예제로 써야 상위 순위 구분력이 오름. 모델이 바뀌므로 재채굴함.
4. **허브 문제와 inverted softmax**: 고차원 임베딩에서는 특정 상품이 여러 쿼리의 최근접이 되기 쉬움. 쿼리 묶음 전체에 대한 logsumexp로 정규화해서 완화.
5. **리뷰 메모리**: 같은 상품의 다른 리뷰는 상품 설명보다 쿼리와 문체가 비슷함. 그래서 그 리뷰와의 유사도가 강력한 신호가 됨.
6. **앙상블**: 서로 다른 모델(MiniLM, MPNet, RoBERTa)일수록 효과가 큼. 이어서 학습한 모델(C→D, E→F)끼리는 정보가 겹쳐 효과가 작음.
7. **검증 세트의 한계 (가장 중요)**
   - val은 train과 상품이 겹치지 않게 만들어졌지만 test는 절반이 train 상품임.
   - 그래서 ① train 상품 제외는 val +8pp였는데 Kaggle은 0.578에서 0.318로 폭락했고, ② Sinkhorn은 val +7pp였는데 Kaggle은 하락했음.
   - 반대로 모델 자체를 개선하는 것(학습, 앙상블)은 val과 Kaggle이 함께 움직였음.
8. **아너 코드**
   - 외부 데이터 사용 안 함.
   - 사전학습 모델은 Amazon 데이터로 학습되지 않은 것만 사용(모델 카드로 확인).
   - LLM 미사용.
   - test 리뷰는 라벨 없는 쿼리 묶음으로만 사용(허용됨).
   - 시드 42 고정.
