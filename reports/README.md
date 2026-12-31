# reports/

## 대표 실험: 한국어 RAG 리더보드 순위 안정성 (측정 완료)

`make eval` (= `rag-eval rankstab --data data/raw/rag_evaluation_result.csv --n-boot 10000 --seed 0`) 이
아래 파일을 한 번에 생성합니다. 숫자를 손으로 적지 않습니다. 같은 seed로 다시 실행하면 CSV가 바이트 단위로 같습니다.

| 파일 | 내용 |
|---|---|
| `REPORT.md` | 재현 정보(데이터셋 리비전·SHA-256·seed·반복 수·명령)와 모든 표·그림 |
| `rank_stability/correctness_matrix.csv` | 시스템 23 × 질문 300 정답 행렬(1 = O). 원본 데이터셋(MIT)에서 파생 |
| `rank_stability/leaderboard.csv` | 정확도, Wilson 95% 구간, 도메인별 정확도 |
| `rank_stability/curve_overall.csv` | 질문 수 n별 Kendall tau, 1위·top-3·top-5·순위 전체 유지 확률 |
| `rank_stability/curve_domain.csv` | 도메인별 같은 곡선 (n ≤ 60) |
| `rank_stability/adjacent_pairs.csv` | 인접 순위 쌍별 정확도 차, 불일치율, 한쪽만 맞힌 질문 수, McNemar 정확 p, 관측 차이를 참값으로 가정한 95% 분리 n(검정력 약 50%: 격자·정확해·정규 근사, 검정력 80%: 정규 근사) |
| `rank_stability/approx_check.csv` | 쌍 × n 마다 시뮬레이션·정확해·정규 근사 |
| `rank_stability/extrapolation_check.csv` | 인접 쌍별로 필요한 질문 수(정확해, 검정력 80%)만큼 뽑은 시뮬레이션의 유지 비율과 검정력 |
| `rank_stability/domain_best_share.csv` | 도메인별 각 시스템의 1위 확률 (n = 60 복원추출) |
| `rank_stability/domain_rank_corr.csv` | 도메인 순위와 전체 순위의 Kendall tau, 도메인 1위 |
| `rank_stability/*.png` | 위 CSV로 그린 그림 |

### 데이터 출처와 라이선스

`correctness_matrix.csv` 는 [allganize/RAG-Evaluation-Dataset-KO](https://huggingface.co/datasets/allganize/RAG-Evaluation-Dataset-KO)
(리비전 `35db50ff8739d78b11ee68b6f4ef04a95862a504`, MIT 라이선스)의 `rag_evaluation_result.csv` 에서
`*_ox` 열만 0/1로 옮긴 파생 자료입니다. 질문·정답·각 시스템의 답변 전문이 든 원본 CSV(약 5.7MB)는
저장소에 넣지 않고 `make collect` 가 고정 리비전에서 받아 SHA-256을 확인합니다.

## 보조 실험: 실제 질의 대 합성 질의 골든셋, 답변 LLM 판정 (2026-12-29 측정)

`make golden-compare`가 커밋된 `results/golden_per_query.jsonl`에서 비교 JSON을 만들고, `make golden-report`가 `results/`의 원자료를 아래 파일로 만듭니다.
결과 해석은 [README의 평가 절](../README.md#평가)에, 측정 환경과 절차는 [docs/kaggle_golden.md](../docs/kaggle_golden.md)에 있습니다.

| 파일 | 내용 | 원자료 |
|---|---|---|
| `stability_real_ndcg_at_10.md`, `.png` | 실제 질의에서 검색 설정 순위의 질문 수별 일치율 | `results/stability.json` |
| `golden_compare_real_synthetic.md` | 실제 질의 대 코퍼스 문서에서 만든 합성 질의 | `results/golden.json` |
| `golden_compare_real_synthetic-no-source.md` | 위에서 출처 문서를 정답과 순위 양쪽에서 뺀 것 | `results/golden_no_source.json` |
| `golden_compare_real_synthetic-paired.md` | 실제 질의 대 같은 답변·같은 라벨의 합성 질의 | `results/golden_paired.json` |
| `golden_scatter_*_ndcg_at_10.png` | 위 세 비교의 설정별 nDCG@10 산점도 | 같음 |
| `judge.md` | 답변 50건의 판정 모델별 평균·통과율·Wilson 구간과 두 모델의 일치율 | `results/judgments.jsonl` |
| `lexical_backend/retrieval.md`, `lexical_backend/recall_at_k_real.png` | Kiwi+BM25 대 OpenSearch+nori | `results/lexical_backend_per_query.jsonl` |
