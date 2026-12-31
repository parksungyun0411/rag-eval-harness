# 골든셋 비교: `real` 대 `synthetic-no-source`

생성: 2026-12-31 11:49 · 설정 7개 · gap = `synthetic-no-source` − `real` · 질의 복원추출 10000회 · seed 0

## 순위 상관

대괄호는 질의를 복원추출한 95% 백분위 구간. 같은 출처 tau = `real` 에서 질의를 두 번 따로 뽑아 잰 두 순위의 tau(평균), P(≤관측) = 그 tau 가 관측한 tau 이하인 비율

| 지표 | 평균 gap | Kendall tau-b | 같은 출처 tau | P(≤관측) | Spearman rho | 최고 설정(real) | 최고 설정(synthetic-no-source) |
|---|---|---|---|---|---|---|---|
| hit@10 | -0.037 [-0.119, 0.042] | 0.445 [-0.541, 0.743] (p=0.195) | 0.158 [-0.650, 0.835] | 0.733 | 0.476 (p=0.280) | `dense-kure` | `hybrid-bge-m3` |
| recall@10 | 0.021 [-0.055, 0.098] | 0.714 [-0.143, 0.905] (p=0.030) | 0.509 [-0.143, 0.905] | 0.815 | 0.893 (p=0.007) | `hybrid-kure-rerank` | `hybrid-bge-m3-rerank` |
| mrr | -0.040 [-0.128, 0.048] | 0.429 [-0.238, 0.810] (p=0.239) | 0.500 [-0.048, 0.905] | 0.434 | 0.643 (p=0.119) | `hybrid-kure` | `hybrid-bge-m3` |
| ndcg@10 | -0.031 [-0.106, 0.045] | 0.714 [-0.048, 0.905] (p=0.030) | 0.636 [0.238, 1.000] | 0.692 | 0.857 (p=0.014) | `hybrid-kure` | `hybrid-kure` |
| map | -0.008 [-0.074, 0.059] | 0.810 [0.143, 0.905] (p=0.011) | 0.707 [0.333, 1.000] | 0.767 | 0.929 (p=0.003) | `hybrid-kure` | `hybrid-kure` |

## hit@10

| 설정 | real | synthetic-no-source | gap | 순위(real) | 순위(synthetic-no-source) |
|---|---|---|---|---|---|
| `bm25` | 0.827 | 0.752 | -0.075 | 7 | 7 |
| `dense-bge-m3` | 0.833 | 0.791 | -0.043 | 5.5 | 6 |
| `dense-kure` | 0.847 | 0.798 | -0.048 | 2 | 4.5 |
| `hybrid-bge-m3` | 0.833 | 0.829 | -0.004 | 5.5 | 1 |
| `hybrid-bge-m3-rerank` | 0.847 | 0.822 | -0.025 | 2 | 2.5 |
| `hybrid-kure` | 0.840 | 0.798 | -0.042 | 4 | 4.5 |
| `hybrid-kure-rerank` | 0.847 | 0.822 | -0.025 | 2 | 2.5 |

## recall@10

| 설정 | real | synthetic-no-source | gap | 순위(real) | 순위(synthetic-no-source) |
|---|---|---|---|---|---|
| `bm25` | 0.294 | 0.301 | 0.007 | 6 | 7 |
| `dense-bge-m3` | 0.291 | 0.320 | 0.029 | 7 | 6 |
| `dense-kure` | 0.300 | 0.328 | 0.028 | 5 | 5 |
| `hybrid-bge-m3` | 0.313 | 0.338 | 0.025 | 4 | 3 |
| `hybrid-bge-m3-rerank` | 0.323 | 0.342 | 0.020 | 2 | 1 |
| `hybrid-kure` | 0.315 | 0.335 | 0.020 | 3 | 4 |
| `hybrid-kure-rerank` | 0.324 | 0.339 | 0.015 | 1 | 2 |

## mrr

| 설정 | real | synthetic-no-source | gap | 순위(real) | 순위(synthetic-no-source) |
|---|---|---|---|---|---|
| `bm25` | 0.629 | 0.597 | -0.032 | 5 | 3 |
| `dense-bge-m3` | 0.609 | 0.567 | -0.043 | 7 | 7 |
| `dense-kure` | 0.617 | 0.593 | -0.024 | 6 | 4 |
| `hybrid-bge-m3` | 0.653 | 0.625 | -0.029 | 2 | 1 |
| `hybrid-bge-m3-rerank` | 0.645 | 0.589 | -0.056 | 3 | 6 |
| `hybrid-kure` | 0.662 | 0.621 | -0.041 | 1 | 2 |
| `hybrid-kure-rerank` | 0.644 | 0.590 | -0.055 | 4 | 5 |

## ndcg@10

| 설정 | real | synthetic-no-source | gap | 순위(real) | 순위(synthetic-no-source) |
|---|---|---|---|---|---|
| `bm25` | 0.452 | 0.420 | -0.032 | 5 | 7 |
| `dense-bge-m3` | 0.439 | 0.421 | -0.018 | 7 | 6 |
| `dense-kure` | 0.448 | 0.437 | -0.011 | 6 | 5 |
| `hybrid-bge-m3` | 0.482 | 0.449 | -0.032 | 3 | 2 |
| `hybrid-bge-m3-rerank` | 0.483 | 0.438 | -0.044 | 2 | 3 |
| `hybrid-kure` | 0.488 | 0.454 | -0.035 | 1 | 1 |
| `hybrid-kure-rerank` | 0.481 | 0.437 | -0.044 | 4 | 4 |

## map

| 설정 | real | synthetic-no-source | gap | 순위(real) | 순위(synthetic-no-source) |
|---|---|---|---|---|---|
| `bm25` | 0.313 | 0.293 | -0.020 | 5 | 6 |
| `dense-bge-m3` | 0.282 | 0.288 | 0.006 | 7 | 7 |
| `dense-kure` | 0.291 | 0.305 | 0.014 | 6 | 5 |
| `hybrid-bge-m3` | 0.328 | 0.316 | -0.012 | 4 | 3 |
| `hybrid-bge-m3-rerank` | 0.330 | 0.313 | -0.017 | 3 | 4 |
| `hybrid-kure` | 0.336 | 0.326 | -0.010 | 1 | 1 |
| `hybrid-kure-rerank` | 0.332 | 0.316 | -0.016 | 2 | 2 |

![ndcg@10 산점도](golden_scatter_real_synthetic-no-source_ndcg_at_10.png)
