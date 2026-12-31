# 한국어 RAG 리더보드 순위 안정성

[![CI](https://github.com/parksungyun0411/rag-eval-harness/actions/workflows/ci.yml/badge.svg)](https://github.com/parksungyun0411/rag-eval-harness/actions/workflows/ci.yml) ![Python](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white) [![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

골든셋 질문이 몇 개면 한국어 RAG 리더보드의 순위를 믿을 수 있는지 측정한 저장소입니다. 공개 데이터셋 [allganize/RAG-Evaluation-Dataset-KO](https://huggingface.co/datasets/allganize/RAG-Evaluation-Dataset-KO)에 담긴 RAG 시스템 23개의 질문 300개별 정답 여부를 그대로 쓰고, 질문 집합을 부트스트랩해 질문 수에 따라 순위가 얼마나 흔들리는지 계산했습니다. 결과는 리더보드·안정성 곡선·순위 역전 확률 계산기를 보여 주는 웹 화면(로컬 실행)으로도 확인할 수 있습니다.

같은 크기(300문항)의 질문 집합을 다시 뽑으면 1위가 그대로인 비율은 0.744, 23개 시스템의 순위 전체가 그대로인 비율은 0.0001이었습니다. 1위와 2위의 차이는 300문항 중 3문항이고, 이 차이가 참값이라고 가정해도 둘을 양측 95%로 가르려면 2,000문항이 필요합니다(정확해, 검정력 약 50% 기준).

리더보드 표의 숫자 차이만으로는 그 차이가 질문을 다시 뽑아도 유지될지 알 수 없습니다. 같은 질문으로 두 시스템을 채점하면 한쪽만 맞힌 질문이 몇 개인지(불일치율)가 순위의 흔들림을 결정하는데, 리더보드에는 이 값이 보이지 않습니다. 이 저장소는 그 값을 계산해 "이 두 시스템을 가르려면 질문이 몇 개 필요한가"에 답합니다.

질문 수와 순위 안정성의 관계를 부트스트랩으로 재는 방법은 정보검색 분야의 topic set size 연구에서 쓰이는 표준적인 방법입니다.

저장소 이름(`rag-eval-harness`)은 평가 하네스(랭킹 지표·통계·검색 구성 요소)를 함께 담고 있어서 붙인 이름입니다. 대표 실험은 그중 통계 모듈의 Wilson 구간만 씁니다. 검색 구성 요소 `retrieval/`은 대표 실험에 쓰지 않습니다. [assembly-rag-ci](https://github.com/parksungyun0411/assembly-rag-ci)가 골든셋 후보를 모을 때 `lexical.py`(Kiwi+BM25)를 불러 씁니다. 나머지는 이 저장소의 테스트와 [OpenSearch 백엔드 확인](#opensearch-어휘-백엔드-확인)에서만 돌렸습니다. minwon-rag는 `dense.py`·`fusion.py`·`lexical.py`와 같은 코드를 자기 저장소에 따로 둡니다.

## 구현 범위

- 데이터 로더: Hugging Face 데이터셋을 고정 리비전에서 받아 SHA-256을 확인하고, 시스템 × 질문 정답 행렬과 도메인 라벨로 변환(O/X가 아닌 값이 있으면 오류)
- 순위 안정성 분석: 질문 수 n별 부트스트랩으로 전체 순위와의 Kendall tau, 1위 유지 확률, top-3·top-5 집합 유지 확률, 순위 전체 유지 확률과 구간
- 인접 순위 쌍 분석: 관측된 차이가 참값이라고 가정했을 때 바로 이웃한 두 시스템을 양측 95%로 가르는 질문 수(검정력 약 50% 기준: 시뮬레이션·정확해·정규 근사, 검정력 80% 기준: 정규 근사)와 300문항에서의 McNemar 정확 검정 p
- 해석적 교차 검증: 쌍별 차이의 정확한 분포(삼항 분포의 합)와 McNemar식 정규 근사를 시뮬레이션과 비교
- 도메인별 분석: 도메인(각 60문항) 1위와 1위가 될 확률, 도메인 순위와 전체 순위의 상관
- 순위 역전 확률 계산기: n, 정확도 차이, 불일치율(선택)로 역전 확률과 필요한 질문 수를 계산하는 Python 함수, FastAPI 엔드포인트, 같은 식의 JavaScript 구현
- 데모 화면: 리더보드, 안정성 곡선, 계산기를 보여 주는 정적 단일 페이지(`web/`). 서버 없이 정적 호스팅으로도 동작
- 평가 하네스: 랭킹 지표(hit@k·recall@k·MRR·nDCG·mAP), Wilson 구간·McNemar 검정, 실험 매트릭스 실행기, 교체 가능한 검색 구성 요소(Kiwi+BM25, dense, RRF, 리랭커), 실제 질의 대 합성 질의 골든셋 비교와 답변 LLM 판정(보조 실험)

## 아키텍처

<img src="docs/diagrams/architecture.png" alt="아키텍처: 공개 데이터, 순위 안정성 분석, 산출물, 재사용 구성 요소" width="900">

분석은 정답 행렬 하나에서 출발합니다. 부트스트랩 결과와 정확해·정규 근사는 같은 행렬에서 따로 계산하고 서로 비교합니다. `make eval` 한 번이 보고서(`reports/REPORT.md`), 표의 원자료 CSV, 그림, 웹 화면용 `web/data/results.json`을 함께 만듭니다. 다이어그램 원본은 [docs/diagrams/architecture.html](docs/diagrams/architecture.html)입니다.

## 기술 스택

| 영역 | 기술 |
|---|---|
| 언어 | ![Python](https://img.shields.io/badge/Python_3.12-3776AB?logo=python&logoColor=white) ![uv](https://img.shields.io/badge/uv-DE5FE9) ![JavaScript](https://img.shields.io/badge/JavaScript-F7DF1E?logo=javascript&logoColor=black) |
| 계산·통계 | ![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white) ![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?logo=scipy&logoColor=white) |
| 시각화 | ![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C) ![SVG](https://img.shields.io/badge/SVG-FFB13B?logo=svg&logoColor=black) |
| 데모 | ![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white) |
| 검색(하네스 구성 요소, 대표 실험에는 미사용) | ![Kiwi](https://img.shields.io/badge/Kiwi-5B6770) ![BM25](https://img.shields.io/badge/BM25-scipy.sparse-5B6770) ![sentence-transformers](https://img.shields.io/badge/sentence--transformers-5B6770) |
| 코드 품질 | ![pytest](https://img.shields.io/badge/pytest-0A9EDC?logo=pytest&logoColor=white) ![Ruff](https://img.shields.io/badge/Ruff-D7FF64?logo=ruff&logoColor=black) ![GitHub Actions](https://img.shields.io/badge/GitHub_Actions-2088FF?logo=githubactions&logoColor=white) |

## 실행 방법

필요한 도구는 Python 3.12와 uv입니다. 대표 실험은 API 키 없이 실행됩니다.

```bash
uv sync --extra kiwi --extra demo
make test
make lint

make collect    # 고정 리비전 CSV 다운로드 + SHA-256 확인 → data/raw/ (커밋하지 않음)
make index      # 시스템 × 질문 정답 행렬 → reports/rank_stability/correctness_matrix.csv
make eval       # 부트스트랩 10,000회(seed 0) → reports/REPORT.md, reports/rank_stability/, web/data/results.json
make serve      # http://localhost:8000 (데모 화면과 API)
```

`web/`은 `data/results.json`만 읽는 정적 페이지라서 서버 없이 정적 호스팅(GitHub Pages 등)에 그대로 올릴 수 있습니다. FastAPI 서버로 띄우면 계산기 옆에 서버 정확해(`/api/flip`)도 함께 표시합니다.

| 엔드포인트 | 내용 |
|---|---|
| `GET /api/leaderboard` | 정확도, Wilson 95% 구간, 도메인별 정확도 |
| `GET /api/stability` | 전체·도메인별 안정성 곡선, 인접 쌍 분석 |
| `GET /api/flip?n=&gap=&discordance=&accuracy=` | 역전 확률(정확해·정규 근사), gap이 참값이라고 가정했을 때 95%로 가르는 n(검정력 약 50%·80%) |

계산기는 라이브러리로도 씁니다.

```python
from rag_eval.rankstab import flip_probability

flip_probability(n=300, gap=0.01, discordance=0.05)
# p_flip, p_reverse, p_tie, p_flip_normal,
# n_95_exact, n_95_normal (gap이 참값이라고 가정한 양측 95% 분리, 검정력 약 50%),
# n_power80_normal (같은 가정, 검정력 80%)
```

<img src="docs/screenshots/demo.png" alt="데모 화면: 리더보드, 안정성 곡선, 순위 역전 확률 계산기" width="820">

## 평가

### 리더보드 순위 안정성 (측정 완료)

데이터는 `allganize/RAG-Evaluation-Dataset-KO` 리비전 `35db50ff`의 시스템 23개 × 질문 300개(금융·공공·의료·법률·커머스 각 60개)입니다. 질문 집합을 복원추출 10,000회(seed 0) 재추출했습니다. 재현 정보와 전체 표는 [reports/REPORT.md](reports/REPORT.md)에 있습니다.

질문 수에 따른 전체 순위 안정성 (`reports/rank_stability/curve_overall.csv`). tau 구간은 반복값의 2.5~97.5 백분위입니다. 1위 유지 확률 옆 구간은 10,000회 반복에서 오는 반복(몬테카를로) 오차의 Wilson 95% 구간일 뿐이며, 질문 표본 자체의 불확실성은 나타내지 않습니다. 유지는 엄격한 우위만 세며 동점은 유지로 보지 않습니다.

| 질문 수 n | Kendall tau-b [95%] | 1위 유지 확률 [반복 오차 95%] | top-3 집합 유지 | 순위 전체 유지 |
|---:|---|---|---:|---:|
| 30 | 0.791 [0.583, 0.899] | 0.240 [0.231, 0.248] | 0.072 | 0.0000 |
| 50 | 0.833 [0.674, 0.922] | 0.391 [0.382, 0.401] | 0.116 | 0.0000 |
| 100 | 0.879 [0.764, 0.946] | 0.562 [0.553, 0.572] | 0.204 | 0.0000 |
| 300 | 0.930 [0.863, 0.974] | 0.744 [0.736, 0.753] | 0.366 | 0.0001 |

- 전체 300문항 기준 1위(Alli claude3.5-sonnet, 254/300)와 2위(Alli claude3-opus, 251/300)의 차이는 3문항입니다. 같은 크기(300문항)의 평가셋을 다시 뽑으면 1위가 유지되는 비율은 0.744입니다 (`reports/rank_stability/curve_overall.csv`, n = 300). 이 값의 실제 불확실성은 위 반복 오차 구간보다 훨씬 큽니다. 0.744는 두 시스템 중 한쪽만 맞힌 15개 질문이 9 대 6으로 갈린 결과 하나에 기대고 있고, 이 9 대 6 자체가 McNemar 정확 검정으로 p = 0.6072여서 우연과 구별되지 않습니다 (`reports/rank_stability/adjacent_pairs.csv`, 1-2위 쌍 `mcnemar_p`).
- 관측된 차이(0.010)와 불일치율(0.050)이 참값이라고 가정하면, 1-2위를 양측 95%로 가르는 질문 수는 정확해 2,000문항(정규 근사 1,917문항)입니다. 이 기준은 δ√n/σ ≈ 1.96인 지점이라 검정력 약 50%에 해당하며, 같은 가정에서 검정력 80% 기준은 정규 근사로 3,917문항입니다. 모두 300을 넘는 외삽이고, 같은 가정으로 그만큼 뽑은 시뮬레이션 10,000회에서 위 시스템이 앞선 비율은 0.977, 검정력은 0.521과 0.801이었습니다. 이 검정력은 정확 검정이 아니라 정규 근사 McNemar 통계량이 1.96 이상인 비율입니다 (`reports/rank_stability/adjacent_pairs.csv`, 1-2위 쌍 `n_exact`·`n_normal`·`n_power80_normal`, `extrapolation_check.csv`).
- 바로 이웃한 순위 쌍 22개 중, 관측 차이가 참값이라고 가정한 검정력 약 50% 기준(정확해)으로 300문항 안에서 갈리는 쌍은 3개입니다(2-3위 143문항, 19-20위 117문항, 22-23위 44문항). 같은 가정에서 검정력 80% 기준(정규 근사)은 각각 269, 221, 81문항입니다. 나머지 19개 쌍은 검정력 50% 기준으로도 300문항으로 가를 수 없습니다 (`reports/rank_stability/adjacent_pairs.csv`).
- 23개 시스템의 순위 전체가 유지된 비율은 n = 300에서 0.0001(10,000회 중 1회)이었습니다 (`reports/rank_stability/curve_overall.csv`, `order_held`).

시뮬레이션과 해석해 비교 (`reports/rank_stability/approx_check.csv`, 인접 쌍 22개 × n 12개 = 264개 지점):

| 비교 | 최대 절대 차 | 평균 절대 차 | 차 > 0.05 지점 |
|---|---:|---:|---:|
| 시뮬레이션 − 정확해 | 0.016 | 0.003 | 0 |
| 정규 근사 − 정확해 | 0.062 | 0.002 | 1 |

정규 근사가 크게 어긋난 지점은 질문 수가 가장 작고(n = 10) 불일치율이 가장 낮은(0.050) 1-2위 쌍이었습니다(정확해 0.223, 정규 근사 0.286). 나머지 지점에서는 정규 근사도 정확해와 0.05 안에서 맞았습니다.

도메인별(각 60문항) 1위와 1위가 될 확률 (`reports/rank_stability/domain_rank_corr.csv`, `reports/rank_stability/domain_best_share.csv`, n = 60 복원추출):

| 도메인 | 도메인 1위 | 정확도 | 도메인 1위의 1위 확률 | 1위 확률 2번째 시스템 | 그 시스템의 1위 확률 | 전체 순위와 Kendall tau |
|---|---|---:|---:|---|---:|---:|
| finance | Alli (claude3.5-sonnet) | 0.850 | 0.68 | Alli (gpt-4) | 0.14 | 0.818 |
| public | Alli (claude3.5-sonnet) | 0.983 | 0.92 | Alli (claude3-opus) | 0.06 | 0.904 |
| medical | Alli (claude3-opus) | 0.900 | 0.78 | Alli (claude3.5-sonnet) | 0.10 | 0.674 |
| law | Alli (claude3.5-sonnet) | 0.767 | 0.39 | OpenAI Assistant (gpt-4-turbo) | 0.28 | 0.831 |
| commerce | Upstage (gpt-4-turbo) | 0.817 | 0.53 | Alli (claude3.5-sonnet) | 0.24 | 0.679 |

이 표의 1위 확률은 공동 1위를 나눠 센 값입니다(두 시스템이 공동 1위면 0.5씩). 60문항에서는 공동 1위가 자주 나와, 위 표들처럼 단독 1위만 유지로 세면 finance 0.48, public 0.85, medical 0.72, law 0.28, commerce 0.43으로 낮아집니다(`reports/rank_stability/curve_domain.csv`, n = 60의 `top1_held`).

전체 300문항에 그 도메인 60문항이 포함되어 있으므로, 표의 tau는 도메인을 뺀 나머지 순위와의 상관이 아니라 부분과 전체의 상관입니다.

도메인 1위는 다섯 도메인 중 세 곳(금융·공공·법률)에서 전체 1위와 같고, 의료와 커머스에서 다릅니다. 커머스 1위가 전체 1위와 다르다는 결과는 그 시스템의 1위 확률이 0.53이라 근거가 약하고, 법률은 1위 확률이 0.39라 도메인 1위 자체가 불안정합니다. 의료(0.78)는 상대적으로 안정적입니다.

### 실제 질의 대 합성 질의 골든셋 (보조 실험)

같은 검색 설정 7종을 실제 민원 질의 150건과 LLM 합성 질의로 각각 측정해 점수 차와 설정 순위의 상관을 계산했습니다. 데이터·색인·검색은 소비 프로젝트 [minwon-rag](https://github.com/parksungyun0411/minwon-rag)가 맡고, 2026-12-29에 Kaggle T4 두 장에서 실행했습니다(환경·절차는 [docs/kaggle_golden.md](docs/kaggle_golden.md)). 정답 라벨은 세 골든셋 모두 사람이 아니라 인용 법령 규칙으로 붙였습니다. 코퍼스 문서에서 만든 골든셋에는 질의를 만든 출처 문서도 정답(등급 2)으로 넣었습니다.

nDCG@10 결과입니다. 점수 차는 7종 평균의 합성 − 실제이고, 대괄호는 질의를 10,000회 복원추출한 95% 구간입니다(`results/golden*.json`).

| 합성 골든셋 | 질의 수 | 점수 차 | 실제 질의 순위와 Kendall tau |
|---|---:|---|---|
| 코퍼스 문서에서 생성 | 150 | +0.204 [0.140, 0.269] | 0.619 [0.143, 0.905] |
| 위와 같고, 출처 문서를 정답·순위에서 뺌(사후 분석) | 129 | -0.031 [-0.106, 0.045] | 0.714 [-0.048, 0.905] |
| 실제 질의에 달린 답변에서 생성, 라벨은 실제 질의와 같음 | 150 | -0.019 [-0.047, 0.008] | 0.810 [0.238, 1.000] |

- 코퍼스 문서에서 만든 합성 질의는 점수가 0.204 높았고, 질의를 만든 출처 문서를 정답과 순위에서 빼면 차이가 0과 구분되지 않았습니다. 이때 출처 문서만 정답이던 21건은 정답이 없어져 함께 빠집니다(150건 → 129건). 출처 문서를 둔 채 남은 129건만 보면 차이는 0.153이고, 출처 문서까지 빼면 -0.031입니다. 출처 문서를 둔 골든셋(150건)에서는 hit@10이 7종 모두 0.993 이상이라 설정을 가르지 못했고, 뺀 골든셋(129건)에서는 0.752~0.829였습니다(`results/golden_per_query.jsonl`).
- 설정 순위가 질의 출처 때문에 달라졌다는 근거는 없었습니다. 실제 질의끼리 150건씩 두 번 뽑아도 두 순위의 tau는 평균 0.64(95% 구간 0.24~1.00)였고, 관측한 tau 세 값은 모두 이 구간 안에 있습니다. 순위가 같다는 증거도 아닙니다. 150건으로는 구간이 넓어 작은 차이를 가려낼 수 없습니다.

답변 초안 50건(생성 A.X-4.0-Light, 검색 `hybrid-kure-rerank` 상위 5건)을 다른 계열의 모델 두 개로 채점한 통과율(5점 만점에 4점 이상)입니다(`reports/judge.md`).

| 항목 | kanana-1.5-8b (50건) | Qwen3-4B (49건) | 통과 여부 일치율 | Cohen's kappa |
|---|---|---|---:|---:|
| 근거 충실성 | 0.640 [0.501, 0.759] | 0.837 [0.710, 0.915] | 0.694 | 0.229 |
| 정확성 | 0.880 [0.762, 0.944] | 0.673 [0.534, 0.788] | 0.714 | 0.226 |
| 유용성 | 0.600 [0.462, 0.724] | 0.857 [0.733, 0.929] | 0.714 | 0.319 |

두 모델은 어느 항목이 가장 약한지부터 다르게 답했고 kappa도 0.32 이하입니다. 사람 판정과 대조하지 않았으므로 이 통과율을 답변 품질로 쓰지 않습니다.

#### 실제 질의에서 설정 순위의 안정성

실제 질의 150건을 복원추출 1,000회(seed 0) 재추출했을 때, nDCG@10으로 매긴 검색 설정 7종의 순위가 전체 150건의 순위와 같은 비율입니다 (`results/stability.json`). 1위 일치 옆 구간은 1,000회 반복에서 오는 오차의 Wilson 95% 구간입니다. 대표 실험과 달리 평균이 같으면 설정 이름순으로 순위를 가릅니다.

| 질의 수 n | 1위 일치 [반복 오차 95%] | 순위 전체 일치 | 설정 쌍 순서 일치(평균) |
|---:|---|---:|---:|
| 30 | 0.400 [0.370, 0.431] | 0.002 | 0.762 |
| 50 | 0.459 [0.428, 0.490] | 0.007 | 0.802 |
| 100 | 0.563 [0.532, 0.593] | 0.022 | 0.849 |
| 150 | 0.601 [0.570, 0.631] | 0.019 | 0.862 |

같은 크기(150건)의 질의를 다시 뽑아도 1위(`hybrid-kure`, nDCG@10 0.488)가 그대로인 비율은 0.601이고, 7종의 순위 전체가 같은 비율은 0.019입니다. 실제 질의 쪽 순위부터 이만큼 흔들리므로, 합성 질의와의 tau는 위처럼 실제 질의끼리 잰 tau와 견주어 읽어야 합니다.

`make golden-eval`은 소비 프로젝트의 평가와 답변 생성부터 다시 돌리므로 모델과 LLM 키(또는 OpenAI 호환 서버)가 있어야 합니다. 비교표와 순위 안정성 표는 커밋된 질의별 지표에서 모델과 키 없이 재현됩니다. 순위 안정성은 minwon-rag 커밋 `8e839f9`의 `results/per_query.jsonl`로 계산했습니다.

```bash
uv run rag-eval stability --per-query ../minwon-rag/results/per_query.jsonl --golden real --metric ndcg@10 \
  --out results/stability.json
make golden-compare   # results/golden_per_query.jsonl → 비교 3종(results/golden*.json)
make golden-report    # results/에 있는 원자료만 reports/ 보고서로 만듦
```

### OpenSearch 어휘 백엔드 확인

`lexical_backend: opensearch`를 OpenSearch 2.17.1 + analysis-nori에 실제로 붙여, 같은 코퍼스와 실제 질의 150건으로 기본 백엔드(Kiwi+BM25)와 비교했습니다(Kaggle CPU, `results/lexical_backend_per_query.jsonl`, [reports/lexical_backend/retrieval.md](reports/lexical_backend/retrieval.md)).

| 백엔드 | hit@10 | recall@10 | MRR | nDCG@10 | p95 지연(ms) |
|---|---:|---:|---:|---:|---:|
| `kiwi_bm25` | 0.827 | 0.294 | 0.629 | 0.452 | 3.8 |
| `opensearch` | 0.847 | 0.322 | 0.644 | 0.474 | 34.9 |

nDCG@10 차이는 +0.022이고 짝지은 부트스트랩(10,000회, seed 0) 95% 구간 [-0.003, 0.047]이 0을 포함합니다. recall@10 차이 +0.028의 구간은 [0.005, 0.056]으로 0보다 위이지만, 지표 세 개를 보면서 다중 비교를 보정하지 않았습니다. 지연에는 OpenSearch의 HTTP 왕복이 들어 있습니다.

## 프로젝트 구조

```text
rag-eval-harness/
├── src/rag_eval/
│   ├── rankstab.py               순위 안정성: 부트스트랩, 정확해, 정규 근사, 역전 확률 계산기
│   ├── leaderboard_experiment.py 대표 실험 실행·보고서·웹 데이터 생성
│   ├── datasets/allganize_ko.py  데이터셋 다운로드(고정 리비전·SHA-256)·정답 행렬
│   ├── demo/app.py               FastAPI 데모 서버
│   ├── metrics.py · stats.py     랭킹 지표, Wilson·McNemar·순위 상관
│   ├── matrix.py · stability.py  실험 매트릭스 실행기, 검색 설정 순위 안정성
│   ├── retrieval/                BM25·Kiwi, dense, RRF·리랭커, 설정 → 검색기
│   ├── golden.py · synth.py · judge.py · llm.py   골든셋 비교(보조 실험)
│   ├── report.py                 보조 실험 보고서
│   └── cli.py                    rag-eval 명령
├── web/                          정적 데모 화면(index.html, app.js, flip.js, data/results.json)
├── reports/                      REPORT.md, rank_stability/ CSV·그림, 보조 실험 보고서
├── results/                      보조 실험 원자료(질의별 지표, 비교 JSON, 판정 점수)
├── scripts/                      보조 실험 Kaggle 커널, 출처 문서 제외 재계산
├── configs/                      검색 설정 매트릭스 예시
├── docs/                         아키텍처 다이어그램(HTML 원본, PNG), 데모 스크린숏, 보조 실험 측정 기록
└── tests/                        해석해·손계산 테스트, 합성 픽스처, API·JS 일치 테스트
```

## 구현하면서 신경 쓴 점

- 데이터를 쓰기 전에 데이터셋 카드와 파일을 대조했습니다. 23개 `*_ox` 열의 도메인별 정답 수가 카드의 리더보드 표와 모두 일치했고, 결측값은 없었습니다. 카드와 이름이 다른 열이 하나(`alli_Llama-3-Ko-8B-Finance-Evol` ↔ 카드의 "Alli (Llama-3-Alpha-Ko-8B-Instruct-Pro)") 있어, 정답 수가 도메인별로 모두 같은 것을 확인하고 카드 표기로 맞췄습니다.
- 원본 CSV는 저장소에 넣지 않았습니다. MIT 라이선스라 넣을 수는 있지만 각 시스템의 답변 전문이 들어 있어 약 5.7MB이고, 분석에는 정답 여부만 필요합니다. 고정 리비전에서 받아 SHA-256을 확인하는 스크립트를 두고, 분석에 쓰는 0/1 행렬(파생 자료)만 `reports/`에 커밋했습니다.
- 부트스트랩 결과를 정확해로 검증했습니다. 복원추출에서 두 시스템 차이의 합은 질문별 차이(+1, 0, -1)의 경험 분포를 따르는 삼항 분포의 합이므로 정확히 계산할 수 있습니다. 시뮬레이션과 정확해의 차이는 몬테카를로 오차뿐이어야 하고, 실제로 264개 지점에서 최대 0.016이었습니다.
- "필요한 질문 수"는 관측된 차이와 불일치율을 참값으로 놓고 계산한 값입니다. P(우위) ≥ 0.975 기준은 δ√n/σ ≈ 1.96인 지점이라 검정력 약 50%에 해당하므로, 계획용으로는 검정력 80% 기준(약 두 배)을 함께 봐야 합니다. 그리고 "그 n부터 계속 기준을 넘는 최소 n"으로 정의했습니다. 짝수 n에서는 동점 확률 때문에 바로 앞 홀수 n보다 우위 확률이 낮아질 수 있어, 처음 기준을 넘는 n을 답으로 하면 그 다음 n에서 다시 기준 아래로 떨어지는 경우가 생깁니다. 홀수·짝수를 따로 탐색하고, 전수 탐색 결과와 같은지 테스트로 확인합니다.
- 동점은 유지로 세지 않았습니다. 정확도가 1문항 단위로 갈리는 데이터라 재추출에서 동점이 자주 나옵니다. 동점을 유지로 세면 안정성이 실제보다 좋아 보이므로 1위·top-k·순위 전체 유지는 모두 엄격한 우위만 셉니다. 계산기의 역전 확률은 동점을 반반으로 나눈 값과 엄격한 역전·동점 확률을 따로 보여 줍니다.
- 계산기는 불일치율을 입력으로 받습니다. 같은 질문으로 두 시스템을 채점하면 분산은 정확도가 아니라 한쪽만 맞힌 질문의 비율에 달려 있습니다. 이 데이터의 인접 순위 쌍에서도 같은 플랫폼끼리인 11쌍은 불일치율이 0.050~0.200(중앙값 0.147), 다른 플랫폼끼리인 11쌍은 0.160~0.443(중앙값 0.297)이었습니다(`reports/rank_stability/adjacent_pairs.csv`, 플랫폼은 시스템 이름의 괄호 앞부분으로 구분). 불일치율을 모를 때만 두 시스템이 독립이라고 가정합니다.
- 웹 화면의 계산은 Python과 같은 식을 JavaScript로 옮겼고, Node가 있는 환경에서는 테스트가 두 구현의 결과를 비교합니다. 화면은 `results.json`만 읽어 정적 배포가 가능하고, 서버가 있으면 서버 결과를 함께 표시합니다.

## 한계

- 정답 여부(O/X)는 데이터셋 작성자의 판정입니다. 작성자는 LLM 평가기 4종의 투표로 정했고 금융 도메인에서 사람 평가와 약 8% 어긋났다고 밝혔습니다. 이 분석은 라벨 오류로 생기는 불확실성을 반영하지 않습니다.
- 시스템 23개는 한 회사(Allganize)가 만든 벤치마크에서 나왔고, 그중 10개는 같은 회사 플랫폼(Alli)의 생성 모델만 바꾼 변형입니다. 서로 비슷한 시스템이 많아 인접 쌍의 차이가 작게 나온 면이 있습니다. 다른 리더보드에 그대로 일반화할 수 없습니다.
- 질문이 300개뿐입니다. 300보다 큰 n에서 필요한 질문 수(예: 1-2위 쌍 2,000문항)는 지금의 질문 분포가 그대로 유지된다고 가정한 외삽입니다. 그 가정 아래에서 필요한 질문 수만큼 뽑는 시뮬레이션은 계산과 맞았지만(`reports/REPORT.md` 4절), 가정 자체는 새 질문으로 확인하지 않았습니다. 도메인별 분석은 60문항이라 더 불확실합니다.
- 부트스트랩은 질문이 같은 모집단에서 독립적으로 뽑혔다고 가정합니다. 질문은 도메인별 문서에서 작성자가 만든 것이라 이 가정이 정확히 맞지 않습니다.
- 방법과 결론 모두 새롭지 않습니다. 평가 주제 수와 순위 안정성의 관계는 정보검색의 topic set size 연구에서 오래 다뤄진 주제이고, 차이가 몇 문항인 시스템을 300문항으로 가를 수 없다는 것도 표본 크기로 짐작할 수 있는 결론입니다.
- 보조 실험은 민원 데이터 하나, 질의 생성 모델 하나, 프롬프트 하나로 잰 결과라 다른 데이터의 합성 질의에 일반화할 수 없습니다. 정답 라벨은 인용 법령 규칙이고, 답변 LLM 판정은 사람 판정과 대조하지 않았습니다. 합성 질의는 실제 질의보다 길고(글자 수 중앙값 159자·160자 대 64자) 150건 중 69건과 59건이 "안녕"으로 시작하는데, 이런 문체 차이가 점수 차에 준 영향은 따로 재지 않았습니다. 합성 질의와 답변의 원문은 민원 본문에서 나온 것이라 커밋하지 않아, 저장소만으로는 질의별 지표부터 재현됩니다.
- 데모 화면은 로컬에서만 확인했고 배포하지 않았습니다.

## AI 도구 사용

이 저장소의 코드와 문서를 작성하고 고치는 데 AI 코딩 도구(Claude Code)를 썼습니다. 순위 안정성 수치는 `reports/rank_stability/`의 CSV에서 다시 확인할 수 있습니다.

## 라이선스

코드는 [MIT](LICENSE) 라이선스를 따릅니다. `reports/rank_stability/correctness_matrix.csv`와 `web/data/results.json`의 정답 여부는 [allganize/RAG-Evaluation-Dataset-KO](https://huggingface.co/datasets/allganize/RAG-Evaluation-Dataset-KO)(MIT)에서 파생한 자료입니다.
