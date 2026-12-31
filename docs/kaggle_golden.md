# 보조 실험 측정 기록 (Kaggle)

실제 질의 대 합성 질의 골든셋 비교, 답변 LLM 판정, OpenSearch 어휘 백엔드 확인을 2026-12-29에 Kaggle에서 돌린 기록입니다. 결과 해석은 [README의 평가 절](../README.md#평가)에, 표는 [reports/](../reports/README.md)에 있습니다.

## 환경

| 항목 | 골든셋 비교·판정 (`scripts/kaggle_golden.py`) | OpenSearch 확인 (`scripts/kaggle_opensearch.py`) |
|---|---|---|
| 하드웨어 | T4 두 장 | CPU |
| 코드 | minwon-rag `b2d8a23`(uv.lock 고정, 그 안의 rag-eval-harness는 `9407555`) | rag-eval-harness `fbd08dc` |
| 주요 버전 | torch 2.14.1, sentence-transformers 6.1.0, kiwipiepy 0.24.0, vLLM 0.30.0 | OpenSearch 2.17.1(min 배포판) + analysis-nori |
| 입력 | 코퍼스와 실제 질의 골든셋(minwon-rag `make split` 결과)을 담은 비공개 데이터셋 | 같음 |
| 걸린 시간 | 2시간 14분 | 4분 |

| 역할 | 모델 | 리비전 |
|---|---|---|
| 질의·답변 생성 | skt/A.X-4.0-Light | `ba21c20` |
| 판정 1 | kakaocorp/kanana-1.5-8b-instruct-2505 | `c963a5f` |
| 판정 2 | Qwen/Qwen3-4B(사고 끔) | `1cfa9a7` |
| 임베딩 | nlpai-lab/KURE-v1, BAAI/bge-m3 | `713cb98`, `5617a9f` |
| 리랭커 | BAAI/bge-reranker-v2-m3 | `953dc6f` |

LLM은 모두 fp16, temperature 0, seed 42로 실행했습니다.

## 골든셋 네 가지

| 이름 | 질의 | 정답 라벨 | 질의 수 |
|---|---|---|---:|
| `real` | 시민이 올린 민원 | 인용 법령 규칙 라벨 | 150 |
| `synthetic` | 코퍼스 문서 150건의 기관 답변에서 LLM이 생성(minwon-rag `make synth`) | 같은 규칙 + 출처 문서(등급 2) | 150 |
| `synthetic-no-source` | `synthetic`과 같음 | `synthetic`에서 출처 문서를 정답과 순위 양쪽에서 뺌 | 129 |
| `synthetic-paired` | `real`의 질의 150건에 달린 기관 답변에서 LLM이 생성 | `real`의 라벨 그대로 | 150 |

`synthetic`에는 질의를 만든 문서가 코퍼스와 정답에 들어 있지만, `real`의 답변 문서는 코퍼스에 없습니다. 이 차이를 가르려고 뒤의 두 골든셋을 더했습니다. `synthetic-no-source`는 결과를 본 뒤에 더한 사후 분석이고, 출처 문서만 정답이던 21건이 빠집니다(`scripts/golden_without_source.py`, 검색은 다시 하지 않음). 빠진 21건은 7종 평균 nDCG@10이 0.985인 쉬운 질의입니다. 실제 질의와의 차이는 150건에서 0.204, 출처 문서를 둔 채 129건만 보면 0.153, 출처 문서까지 빼면 -0.031입니다(`results/golden_per_query.jsonl`에서 계산).

## 확인한 것

- 실제 질의 150건 × 설정 7종을 새로 만든 색인으로 다시 쟀고, 질의별 지표가 minwon-rag에 공개된 2026-10-27 값과 1,050행 모두 같았습니다(지연 제외).
- 커널이 남긴 순위와 라벨로 지표를 이 저장소의 현재 코드로 다시 계산해 3,150행 모두 같은 값을 얻었습니다.
- 합성 질의 두 묶음(각 150건)에 중복과 한자·가나·키릴 문자는 없었습니다. "제N조"를 그대로 쓴 질의가 2건씩, 낫표(「」)가 든 질의가 1건과 5건 있었습니다. 글자 수 중앙값은 159자와 160자로 실제 질의(64자)보다 길고, "안녕하세요"처럼 "안녕"으로 시작하는 질의가 69건과 59건입니다. 기관 답변에 나온 서류 이름을 질의에 나열한 예도 있었습니다. 전부를 사람이 읽고 거르지는 않았습니다.
- 판정에 넣은 근거 문맥은 답변마다 5건이고, 모두 잘림 한도(6,000자) 안이었습니다.
- Qwen3-4B의 판정 1건은 JSON으로 파싱되지 않아 집계에서 뺐습니다.

## 저장소에 넣지 않은 것

합성 질의·답변 초안·근거 문맥의 원문은 수집한 민원 본문에서 나온 것이라 minwon-rag의 비공개 원칙에 따라 커밋하지 않았습니다. 판정 이유(`rationale`)도 답변을 인용하므로 점수만 `results/judgments.jsonl`에 남겼습니다. 원문의 SHA-256은 아래와 같습니다.

| 파일 | SHA-256 |
|---|---|
| 합성 질의(`synthetic`) | `c7db25f846b56ab52acb905d3dc25215e2f26bcc38d9dcd9437efb990cede021` |
| 합성 질의(`synthetic-paired`) | `c9ab97fc35ba566ddf0ec55a519bbb4205e316c36d4dfb1bdd4a954a8cb549ef` |
| 답변 초안 50건 | `fe1b8d7dde096a1ce39f8bc781daf97e1b1920c6a97620847babdf280d4c4470` |

## OpenSearch 확인

rag-eval-harness의 `build_indexes` → `RetrievalStack` → `run_matrix` 경로를 `lexical_backend`만 바꿔 두 번 실행했습니다. 두 백엔드 모두 14,858건을 색인하고 같은 실제 질의 150건을 검색했습니다. 지표는 `reports/lexical_backend/retrieval.md`에 있고, README에 적은 차이의 구간은 아래 코드로 계산했습니다.

`kiwi_bm25`의 지표는 `results/golden_per_query.jsonl`의 `bm25`와 질의 두 건에서 다릅니다. 6916151은 nDCG@10이 0.8630 대 0.8604이고, 6916824는 nDCG@20과 mAP만 다릅니다. 두 실행의 순위를 비교하면 자리별 점수는 부동소수 오차(최대 1.5e-14) 안에서 같고, 점수가 같은 문서끼리 순서만 바뀌었습니다. 6916151에서는 제목·질의·답변이 똑같아 점수도 같은 민원 두 건(6903630, 6910783)이 9위와 10위에서 자리를 바꿨는데, 뒤의 것만 정답이라 값이 달라졌습니다. BM25 상위 k를 고르는 `np.argpartition`은 동점의 순서를 정해 두지 않아 실행 환경에 따라 순서가 달라질 수 있습니다. 150건 평균 nDCG@10은 둘 다 0.452입니다.

```python
import numpy as np
from rag_eval.types import read_jsonl

rows = {(r["config"], r["qid"]): r for r in read_jsonl("results/lexical_backend_per_query.jsonl")}
qids = [q for c, q in rows if c == "kiwi_bm25"]
idx = np.random.default_rng(0).integers(0, len(qids), size=(10_000, len(qids)))
for m in ("ndcg@10", "mrr", "recall@10"):
    d = np.array([rows["opensearch", q][m] - rows["kiwi_bm25", q][m] for q in qids])
    print(m, d.mean(), np.percentile(d[idx].mean(axis=1), [2.5, 97.5]))
```

## 다시 돌리기

비교표와 `reports/`의 보조 실험 보고서는 커밋된 원자료에서 모델 없이 다시 만들 수 있습니다.

```bash
make golden-compare golden-report
```

측정부터 다시 하려면 minwon-rag에서 `make collect split`으로 만든 `corpus.jsonl`과 실제 질의 골든셋(`real_queries.jsonl`, `real_qrels.jsonl`)을 비공개 Kaggle 데이터셋으로 올리고 두 스크립트를 커널로 실행합니다. 커널 출력을 받은 뒤 질의별 지표(`eval_real`, `eval_synth`의 `per_query.jsonl`)를 `results/golden_per_query.jsonl`로 합치고 `scripts/golden_without_source.py`를 돌립니다. OpenSearch 커널의 `per_query.jsonl`은 `results/lexical_backend_per_query.jsonl`로 둡니다.
