"""골든셋 2종 비교: 같은 검색 설정들을 두 골든셋(예: 실제 질의 대 LLM 합성 질의)으로 쟀을 때
(1) 설정별 점수가 얼마나 다른지(차이), (2) 설정 순위가 얼마나 유지되는지(순위 상관)를 계산한다.

합성 골든셋이 점수를 부풀리더라도 설정 순위가 같다면 "설정 선택"에는 쓸 수 있다는 뜻이고,
순위까지 바뀐다면 합성 골든셋으로 고른 설정이 실제 질의에서 최선이 아닐 수 있다는 뜻이다.
설정 수가 적으면 순위 상관이 가질 수 있는 값이 몇 개 안 되므로 p값과 설정 수를 같이 남긴다.

질의 표본에서 오는 흔들림은 질의를 복원추출해 잰다.
- ``mean_gap_ci``, ``kendall_tau_interval``: 두 골든셋의 질의를 다시 뽑았을 때의 95% 백분위 구간.
  두 골든셋의 qid 가 모두 같으면(같은 질의를 문구만 바꾼 경우) 같은 질의를 함께 뽑는다.
- ``same_source_tau``: 골든셋 ``a`` 에서 질의를 두 번 따로 뽑아 잰 두 순위의 tau. 질의 출처가 같아도
  표본만으로 순위가 이만큼 달라진다는 기준선이다. ``p_le_observed`` 는 이 tau 가 관측값 이하인 비율.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from rag_eval.matrix import summarize
from rag_eval.rankstab import kendall_tau_b
from rag_eval.stability import score_matrix
from rag_eval.stats import kendall_tau, spearman_rho

DEFAULT_METRICS = ("hit@10", "recall@10", "mrr", "ndcg@10", "map")


def _ranks(values: Sequence[float]) -> list[float]:
    """내림차순 순위(1이 최고). 동점은 평균 순위."""
    order = sorted(range(len(values)), key=lambda i: -values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for t in range(i, j + 1):
            ranks[order[t]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def compare_golden_sets(
    rows: Sequence[Mapping[str, Any]],
    a: str,
    b: str,
    metrics: Sequence[str] = DEFAULT_METRICS,
    n_boot: int = 10_000,
    seed: int = 0,
) -> dict[str, Any]:
    """질의별 행에서 골든셋 ``a`` 와 ``b`` 를 비교한다. 두 골든셋에 모두 있는 설정만 쓴다."""
    summary = {(s["golden"], s["config"]): s for s in summarize(rows)}
    configs = sorted({c for g, c in summary if g == a} & {c for g, c in summary if g == b})
    if len(configs) < 2:
        raise ValueError(f"두 골든셋에 공통 설정이 2개 이상 필요합니다: {configs}")
    result: dict[str, Any] = {
        "a": a,
        "b": b,
        "configs": configs,
        "n_boot": n_boot,
        "seed": seed,
        "metrics": {},
    }
    common = [r for r in rows if r["config"] in configs]
    for m in metrics:
        va = [float(summary[(a, c)][m]) for c in configs]
        vb = [float(summary[(b, c)][m]) for c in configs]
        tau, tau_p = kendall_tau(va, vb)
        rho, rho_p = spearman_rho(va, vb)
        ra, rb = _ranks(va), _ranks(vb)
        result["metrics"][m] = {
            "per_config": [
                {
                    "config": c,
                    a: va[i],
                    b: vb[i],
                    "gap": vb[i] - va[i],
                    f"rank_{a}": ra[i],
                    f"rank_{b}": rb[i],
                }
                for i, c in enumerate(configs)
            ],
            "mean_gap": sum(vb[i] - va[i] for i in range(len(configs))) / len(configs),
            "kendall_tau": tau,
            "kendall_p": tau_p,
            "spearman_rho": rho,
            "spearman_p": rho_p,
            "best_config": {a: configs[ra.index(min(ra))], b: configs[rb.index(min(rb))]},
            "n_configs": len(configs),
            **_bootstrap(common, a, b, m, tau, n_boot, seed),
        }
    return result


def _bootstrap(
    rows: Sequence[Mapping[str, Any]],
    a: str,
    b: str,
    metric: str,
    observed_tau: float,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    _, qa, ma = score_matrix(rows, a, metric)
    _, qb, mb = score_matrix(rows, b, metric)
    rng = np.random.default_rng(seed)

    def means(m: np.ndarray, idx: np.ndarray) -> np.ndarray:
        # 같은 점수가 다른 순서로 더해지면 끝자리가 달라져 동점이 갈린다
        return m[:, idx].mean(axis=2).round(12)

    def draw(m: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
        idx = rng.integers(0, m.shape[1], size=(n_boot, n))
        return idx, means(m, idx)

    paired = qa == qb
    idx, boot_a = draw(ma, len(qa))
    boot_b = means(mb, idx) if paired else draw(mb, len(qb))[1]
    same_source = kendall_tau_b(boot_a, draw(ma, len(qb))[1])

    def interval(x: np.ndarray) -> list[float]:
        return [float(v) for v in np.quantile(x, [0.025, 0.975])]

    return {
        "n_queries": {a: len(qa), b: len(qb)},
        "paired_queries": paired,
        "mean_gap_ci": interval((boot_b - boot_a).mean(axis=0)),
        "kendall_tau_interval": interval(kendall_tau_b(boot_a, boot_b)),
        "same_source_tau": {
            "mean": float(same_source.mean()),
            "interval": interval(same_source),
            # 반올림 오차로 같은 tau 가 갈리지 않게 작은 여유를 둔다
            "p_le_observed": float((same_source <= observed_tau + 1e-9).mean()),
        },
    }
