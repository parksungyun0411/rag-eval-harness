# 골든셋 비교: `real` 대 `synthetic-paired`

생성: 2026-12-30 09:22 · 설정 7개 · gap = `synthetic-paired` − `real` · 질의 복원추출 10000회 · seed 0

## 순위 상관

대괄호는 질의를 복원추출한 95% 백분위 구간. 같은 출처 tau = `real` 에서 질의를 두 번 따로 뽑아 잰 두 순위의 tau(평균), P(≤관측) = 그 tau 가 관측한 tau 이하인 비율

| 지표 | 평균 gap | Kendall tau-b | 같은 출처 tau | P(≤관측) | Spearman rho | 최고 설정(real) | 최고 설정(synthetic-paired) |
|---|---|---|---|---|---|---|---|
| hit@10 | -0.008 [-0.041, 0.024] | 0.111 [-0.530, 0.770] (p=0.746) | 0.168 [-0.616, 0.835] | 0.437 | 0.191 (p=0.682) | `dense-kure` | `hybrid-kure` |
| recall@10 | -0.006 [-0.027, 0.015] | 0.524 [-0.143, 0.810] (p=0.136) | 0.522 [-0.048, 0.905] | 0.518 | 0.679 (p=0.094) | `hybrid-kure-rerank` | `hybrid-bge-m3` |
| mrr | -0.018 [-0.057, 0.022] | 0.429 [-0.143, 0.905] (p=0.239) | 0.520 [-0.048, 0.905] | 0.403 | 0.536 (p=0.215) | `hybrid-kure` | `bm25` |
| ndcg@10 | -0.019 [-0.047, 0.008] | 0.810 [0.238, 1.000] (p=0.011) | 0.642 [0.238, 1.000] | 0.844 | 0.893 (p=0.007) | `hybrid-kure` | `hybrid-kure` |
| map | -0.018 [-0.041, 0.005] | 0.905 [0.429, 1.000] (p=0.003) | 0.716 [0.333, 1.000] | 0.906 | 0.964 (p=0.000) | `hybrid-kure` | `hybrid-kure` |

## hit@10

| 설정 | real | synthetic-paired | gap | 순위(real) | 순위(synthetic-paired) |
|---|---|---|---|---|---|
| `bm25` | 0.827 | 0.813 | -0.013 | 7 | 5.5 |
| `dense-bge-m3` | 0.833 | 0.800 | -0.033 | 5.5 | 7 |
| `dense-kure` | 0.847 | 0.813 | -0.033 | 2 | 5.5 |
| `hybrid-bge-m3` | 0.833 | 0.860 | 0.027 | 5.5 | 2 |
| `hybrid-bge-m3-rerank` | 0.847 | 0.833 | -0.013 | 2 | 3.5 |
| `hybrid-kure` | 0.840 | 0.867 | 0.027 | 4 | 1 |
| `hybrid-kure-rerank` | 0.847 | 0.833 | -0.013 | 2 | 3.5 |

## recall@10

| 설정 | real | synthetic-paired | gap | 순위(real) | 순위(synthetic-paired) |
|---|---|---|---|---|---|
| `bm25` | 0.294 | 0.290 | -0.004 | 6 | 6 |
| `dense-bge-m3` | 0.291 | 0.277 | -0.015 | 7 | 7 |
| `dense-kure` | 0.300 | 0.300 | 0.000 | 5 | 5 |
| `hybrid-bge-m3` | 0.313 | 0.322 | 0.009 | 4 | 1 |
| `hybrid-bge-m3-rerank` | 0.323 | 0.304 | -0.019 | 2 | 4 |
| `hybrid-kure` | 0.315 | 0.318 | 0.002 | 3 | 2 |
| `hybrid-kure-rerank` | 0.324 | 0.305 | -0.018 | 1 | 3 |

## mrr

| 설정 | real | synthetic-paired | gap | 순위(real) | 순위(synthetic-paired) |
|---|---|---|---|---|---|
| `bm25` | 0.629 | 0.634 | 0.005 | 5 | 1 |
| `dense-bge-m3` | 0.609 | 0.586 | -0.024 | 7 | 7 |
| `dense-kure` | 0.617 | 0.602 | -0.015 | 6 | 6 |
| `hybrid-bge-m3` | 0.653 | 0.625 | -0.028 | 2 | 5 |
| `hybrid-bge-m3-rerank` | 0.645 | 0.629 | -0.017 | 3 | 3 |
| `hybrid-kure` | 0.662 | 0.634 | -0.028 | 1 | 2 |
| `hybrid-kure-rerank` | 0.644 | 0.629 | -0.016 | 4 | 4 |

## ndcg@10

| 설정 | real | synthetic-paired | gap | 순위(real) | 순위(synthetic-paired) |
|---|---|---|---|---|---|
| `bm25` | 0.452 | 0.441 | -0.011 | 5 | 5 |
| `dense-bge-m3` | 0.439 | 0.408 | -0.031 | 7 | 7 |
| `dense-kure` | 0.448 | 0.432 | -0.017 | 6 | 6 |
| `hybrid-bge-m3` | 0.482 | 0.468 | -0.014 | 3 | 2 |
| `hybrid-bge-m3-rerank` | 0.483 | 0.459 | -0.024 | 2 | 4 |
| `hybrid-kure` | 0.488 | 0.470 | -0.018 | 1 | 1 |
| `hybrid-kure-rerank` | 0.481 | 0.460 | -0.022 | 4 | 3 |

## map

| 설정 | real | synthetic-paired | gap | 순위(real) | 순위(synthetic-paired) |
|---|---|---|---|---|---|
| `bm25` | 0.313 | 0.286 | -0.027 | 5 | 5 |
| `dense-bge-m3` | 0.282 | 0.266 | -0.016 | 7 | 7 |
| `dense-kure` | 0.291 | 0.286 | -0.005 | 6 | 6 |
| `hybrid-bge-m3` | 0.328 | 0.309 | -0.019 | 4 | 3 |
| `hybrid-bge-m3-rerank` | 0.330 | 0.308 | -0.022 | 3 | 4 |
| `hybrid-kure` | 0.336 | 0.317 | -0.019 | 1 | 1 |
| `hybrid-kure-rerank` | 0.332 | 0.314 | -0.018 | 2 | 2 |

![ndcg@10 산점도](golden_scatter_real_synthetic-paired_ndcg_at_10.png)
