"""리더보드 순위 안정성: 해석적으로 답을 아는 경우로 검증한다."""

import math

import numpy as np
import pytest
from scipy import stats

from rag_eval.rankstab import (
    approximation_check,
    domain_winners,
    exact_n_required,
    extrapolation_check,
    flip_probability,
    kendall_tau_b,
    normal_hold_prob,
    normal_n_required,
    pair_analysis,
    paired_sum_probs,
    rank_stability,
)
from rag_eval.stats import wilson_interval

# 시스템 a가 질문 3건 중 2건에서 b를 이김: d = [+1, +1, -1]
TWO = np.array([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]])


def test_paired_sum_probs_known():
    # n=1: (p+, p0, p-)
    assert paired_sum_probs(1, 0.5, 0.2) == pytest.approx((0.5, 0.3, 0.2))
    # p+=2/3, p-=1/3, n=3: P(S>0)=20/27, P(S<0)=7/27
    hold, tie, rev = paired_sum_probs(3, 2 / 3, 1 / 3)
    assert hold == pytest.approx(20 / 27) and rev == pytest.approx(7 / 27) and tie == 0
    # n=2: 동점 = 2·(2/3)(1/3) = 4/9
    assert paired_sum_probs(2, 2 / 3, 1 / 3)[1] == pytest.approx(4 / 9)
    # 불일치가 없으면 항상 동점
    assert paired_sum_probs(10, 0, 0) == (0.0, 1.0, 0.0)
    assert paired_sum_probs(0, 0.5, 0.2) == (0.0, 1.0, 0.0)
    assert paired_sum_probs(4, 1.0, 0.0) == pytest.approx((1.0, 0.0, 0.0))
    assert paired_sum_probs(4, 0.0, 0.5) == pytest.approx((0.0, 0.5**4, 1 - 0.5**4))
    # 0.7 + 0.2 + 0.1 처럼 반올림으로 1을 조금 넘는 합은 받는다
    assert sum(paired_sum_probs(3, 0.7, 0.3 + 1e-13)) == pytest.approx(1.0)
    for n, p, q in ((-1, 0.5, 0.2), (3, -0.1, 0.2), (3, 0.2, -0.1), (3, 0.6, 0.41)):
        with pytest.raises(ValueError, match="유효하지 않습니다"):
            paired_sum_probs(n, p, q)


def test_paired_sum_probs_matches_brute_force():
    rng = np.random.default_rng(0)
    p_pos, p_neg, n = 0.12, 0.07, 9
    draws = rng.choice([1, -1, 0], p=[p_pos, p_neg, 1 - p_pos - p_neg], size=(200000, n)).sum(1)
    hold, tie, rev = paired_sum_probs(n, p_pos, p_neg)
    assert (draws > 0).mean() == pytest.approx(hold, abs=0.004)
    assert (draws == 0).mean() == pytest.approx(tie, abs=0.004)
    assert hold + tie + rev == pytest.approx(1.0)


def test_normal_approximations():
    # δ=0.1, 불일치 0.3 → σ²=0.29, n* = (1.96·√0.29 / 0.1)²
    assert normal_n_required(0.1, 0.3) == pytest.approx((1.959964 * math.sqrt(0.29) / 0.1) ** 2)
    assert normal_n_required(0.0, 0.3) == normal_n_required(-0.1, 0.3) == math.inf
    assert normal_n_required(1.0, 1.0) == 0.0  # 늘 한쪽만 맞히면 분산이 0
    for power in (0, 1):
        with pytest.raises(ValueError, match="power"):
            normal_n_required(0.1, 0.3, power=power)
    assert normal_hold_prob(5, 1.0, 1.0) == 1.0 and normal_hold_prob(5, 0.0, 0.0) == 0.0
    assert normal_hold_prob(5, -1.0, 1.0) == 0.0
    # n=100, δ=0.1, σ²=0.29: P(Z > (0.5 - 10) / √29)
    assert normal_hold_prob(100, 0.1, 0.3) == pytest.approx(stats.norm.sf(-9.5 / math.sqrt(29)))
    # 큰 n에서 정규 근사와 정확해가 가까워짐
    assert normal_hold_prob(2000, 0.02, 0.2) == pytest.approx(
        paired_sum_probs(2000, 0.11, 0.09)[0], abs=0.01
    )


def _brute_stays_from(p_pos, p_neg, target=0.975, horizon=600):
    ok = [paired_sum_probs(n, p_pos, p_neg)[0] >= target for n in range(1, horizon + 1)]
    last_fail = max((n for n, v in enumerate(ok, start=1) if not v), default=0)
    return last_fail + 1


@pytest.mark.parametrize("p_pos,p_neg", [(2 / 3, 1 / 3), (0.3, 0.1), (0.12, 0.05), (0.5, 0.0)])
def test_exact_n_required_matches_brute_force(p_pos, p_neg):
    # 짝수 n의 동점 때문에 P(S>0)가 단조가 아니므로 "이 n부터 계속 유지" 기준으로 비교
    assert exact_n_required(p_pos, p_neg) == _brute_stays_from(p_pos, p_neg)


def test_exact_n_required_none():
    assert exact_n_required(1.0, 0.0, target=1.0) == 1  # 기준과 같으면 넘은 것으로 센다
    # 홀수·짝수 가운데 하나라도 탐색 상한 안에서 기준을 못 넘으면 답이 없다
    for p_pos, p_neg in ((0.3, 0.1), (0.6, 0.2), (0.9, 0.05)):
        firsts = sorted(
            next(n for n in range(start, 400, 2) if paired_sum_probs(n, p_pos, p_neg)[0] >= 0.975)
            for start in (1, 2)
        )
        for n_max in range(firsts[0], firsts[1] + 4):
            limit = n_max // 2  # 홀수는 2*limit+1, 짝수는 2*limit 까지 본다
            reached = all(n <= 2 * limit + n % 2 for n in firsts)
            got = exact_n_required(p_pos, p_neg, n_max=n_max)
            assert got == (exact_n_required(p_pos, p_neg) if reached else None), n_max
    assert exact_n_required(0.1, 0.2) is None
    assert exact_n_required(0.1, 0.1) is None
    # 상한 안에 없으면 None. 상한과 같으면 찾는다
    need = exact_n_required(0.12, 0.05)
    assert exact_n_required(0.12, 0.05, n_max=need + 1) == need
    assert exact_n_required(0.12, 0.05, n_max=need - 10) is None


def test_exact_n_required_search_covers_small_answers():
    """한 번에 갈리는 경우부터 필요한 수가 커지는 경우까지, 하나씩 세어 본 값과 같다."""
    for p_pos, p_neg, target in (
        (1.0, 0.0, 0.975),
        (0.99, 0.0, 0.975),
        (0.9, 0.1, 0.5),
        (0.8, 0.1, 0.9),
        (0.6, 0.1, 0.975),
        (0.4, 0.05, 0.8),
        (0.2, 0.02, 0.99),
    ):
        want = _brute_stays_from(p_pos, p_neg, target)
        assert exact_n_required(p_pos, p_neg, target) == want, (p_pos, p_neg, target)


def test_flip_probability():
    r = flip_probability(3, gap=1 / 3, discordance=1.0)
    # p+=2/3, p-=1/3 → 역전 7/27, 동점 0
    assert r["p_reverse"] == pytest.approx(7 / 27) and r["p_flip"] == pytest.approx(7 / 27)
    assert r["discordance_assumed_independent"] is False
    r = flip_probability(2, gap=1 / 3, discordance=1.0)
    # 역전 (1/3)² = 1/9, 동점 4/9 → p_flip = 1/9 + 2/9
    assert r["p_flip"] == pytest.approx(1 / 9 + 2 / 9)
    # 독립 가정: pa=0.8, pb=0.6 → 불일치 = 0.8·0.4 + 0.6·0.2 = 0.44
    r = flip_probability(50, gap=0.2, accuracy=0.8)
    assert r["discordance"] == pytest.approx(0.44)
    assert r["discordance_assumed_independent"] is True
    # 같은 gap이라도 불일치율이 낮으면(짝지은 비교) 덜 뒤집힌다
    assert (
        flip_probability(50, 0.05, discordance=0.06)["p_flip"]
        < flip_probability(50, 0.05, discordance=0.5)["p_flip"]
    )
    with pytest.raises(ValueError):
        flip_probability(10, gap=0.3, discordance=0.2)
    for gap in (0.0, -0.1, 1.1):
        with pytest.raises(ValueError, match="gap은"):
            flip_probability(10, gap=gap)
    with pytest.raises(ValueError, match="n은 1"):
        flip_probability(0, gap=0.1)
    with pytest.raises(ValueError, match="이하"):
        flip_probability(10, gap=0.1, discordance=1.01)
    for accuracy in (0.05, 1.05):  # 뒤진 쪽이 0보다 작거나 앞선 쪽이 1보다 크다
        with pytest.raises(ValueError, match="조합"):
            flip_probability(10, gap=0.1, accuracy=accuracy)
    # 한 건, 차이 1이면 늘 앞선다
    r = flip_probability(1, gap=1.0)
    assert (r["p_flip"], r["p_flip_normal"], r["n_95_exact"]) == (0.0, 0.0, 1)
    assert flip_probability(10, gap=0.1, accuracy=0.1)["discordance"] == pytest.approx(0.1)


def test_flip_probability_fields():
    # 정확도를 주지 않으면 0.5를 사이에 둔 두 시스템: 0.6 대 0.4 → 불일치 0.6·0.6 + 0.4·0.4
    r = flip_probability(40, gap=0.2)
    assert r["discordance"] == pytest.approx(0.52)
    _, tie, rev = paired_sum_probs(40, 0.36, 0.16)
    assert (r["n"], r["gap"]) == (40, 0.2)
    assert (r["p_reverse"], r["p_tie"]) == pytest.approx((rev, tie))
    want = stats.norm.cdf(-0.2 * math.sqrt(40 / (0.52 - 0.04)))
    assert r["p_flip_normal"] == pytest.approx(want)
    assert r["n_95_exact"] == exact_n_required(0.36, 0.16)
    assert r["n_95_normal"] == pytest.approx(normal_n_required(0.2, 0.52))


def test_kendall_tau_b_matches_scipy():
    rng = np.random.default_rng(1)
    full = rng.random(7)
    boot = np.round(rng.random((7, 30)), 1)  # 동점 포함
    ours = kendall_tau_b(full, boot)
    ref = [stats.kendalltau(full, boot[:, b]).statistic for b in range(30)]
    assert np.allclose(ours, ref)
    both = kendall_tau_b(boot, boot[:, ::-1])  # 열마다 다른 순위끼리
    assert np.allclose(
        both, [stats.kendalltau(*p).statistic for p in zip(boot.T, boot.T[::-1], strict=True)]
    )
    assert kendall_tau_b(full, np.zeros((7, 2))).tolist() == [0.0, 0.0]  # 모두 동점


def _strictly_first(row, group):
    rest = [row[i] for i in range(len(row)) if i not in group]
    return min(row[i] for i in group) > max(rest)


@pytest.mark.parametrize("replace", [True, False])
def test_rank_stability_matches_direct_computation(replace):
    """난수 순서만 맞추고, 표본마다 순위를 파이썬으로 세어 모든 열과 비교한다."""
    X = np.random.default_rng(2).random((6, 30)) < np.array([[0.8, 0.5, 0.7, 0.5, 0.3, 0.6]]).T
    X = X.astype(float)
    names, ns, n_boot = list("abcdef"), [1, 12, 30], 300
    res = rank_stability(X, names, ns=ns, n_boot=n_boot, seed=6, replace=replace)
    full = X.mean(axis=1)
    order = sorted(range(6), key=lambda i: -full[i])
    assert res["pairs"] == [(names[i], names[j]) for i, j in zip(order, order[1:], strict=False)]
    assert (res["n_questions"], res["ns"], res["n_boot"], res["seed"]) == (30, ns, 300, 6)
    assert res["full_mean"] == pytest.approx(full.tolist()) and res["replace"] is replace
    rng = np.random.default_rng(6)
    for t, (n, row) in enumerate(zip(ns, res["curve"], strict=True)):
        samples = []
        for size in (250, 50):  # 한 번에 250회씩 뽑는다
            if replace:
                samples.extend(rng.integers(0, 30, size=(size, n)))
            else:
                samples.extend(np.argsort(rng.random((size, 30)), axis=1)[:, :n])
        boot = [X[:, idx].sum(axis=1) for idx in samples]
        taus = [stats.kendalltau(full, b).statistic if len(set(b)) > 1 else 0.0 for b in boot]
        assert row["n"] == n and row["tau_mean"] == pytest.approx(np.mean(taus))
        quantiles = list(np.quantile(taus, [0.025, 0.975]))
        assert [row["tau_lo"], row["tau_hi"]] == pytest.approx(quantiles)
        held = {
            "top1": sum(_strictly_first(b, order[:1]) for b in boot),
            "order": sum(
                all(b[i] > b[j] for i in range(6) for j in range(6) if full[i] > full[j])
                for b in boot
            ),
        }
        for k in (3, 5):
            if full[order[k - 1]] != full[order[k]]:
                held[f"top{k}"] = sum(_strictly_first(b, order[:k]) for b in boot)
        assert {k[:-5] for k in row if k.endswith("_held")} == set(held)
        for name, count in held.items():
            assert row[f"{name}_held"] == count / n_boot
            assert [row[f"{name}_lo"], row[f"{name}_hi"]] == list(wilson_interval(count, n_boot))
        share = np.mean([(b == b.max()) / (b == b.max()).sum() for b in boot], axis=0)
        assert row["best_share"] == pytest.approx(share.tolist())
        for p, (i, j) in enumerate(res["pair_index"]):
            assert res["pair_hold"][p][t] == np.mean([b[i] > b[j] for b in boot])


def test_topk_is_undefined_when_boundary_is_tied():
    X = np.array([[1.0, 1.0, 1.0], [1.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 0.0, 0.0]])
    row = rank_stability(X, list("abcd"), ns=[3], n_boot=20, topks=(1, 2, 3, 4))["curve"][0]
    # 2위와 3위가 같아 상위 2개는 정할 수 없고, 전체 4개는 늘 같으므로 뺀다
    assert [k for k in ("top2_held", "top4_held") if k in row] == [] and "top3_held" in row


def test_tau_interval_percentiles():
    """시스템이 많아 tau 값이 촘촘하면 2.5·97.5 백분위가 옆 백분위와 구별된다."""
    X = (np.random.default_rng(4).random((15, 40)) < np.linspace(0.3, 0.8, 15)[:, None]) * 1.0
    row = rank_stability(X, [str(i) for i in range(15)], ns=[40], n_boot=200, seed=1)["curve"][0]
    draws = np.random.default_rng(1).integers(0, 40, size=(200, 40))
    taus = [stats.kendalltau(X.sum(axis=1), X[:, d].sum(axis=1)).statistic for d in draws]
    lo, near_lo, near_hi, hi = np.quantile(taus, [0.025, 0.035, 0.965, 0.975])
    assert (row["tau_lo"], row["tau_hi"]) == pytest.approx((lo, hi))
    assert lo + 1e-4 < near_lo and near_hi < hi - 1e-4


def test_rank_stability_input_validation():
    for X, names in (
        (TWO[0], ["a", "b"]),
        (np.ones(2), ["a", "b"]),
        (TWO, ["a"]),
        (TWO[:1], ["a"]),
    ):
        with pytest.raises(ValueError, match="행렬이어야"):
            rank_stability(X, names, ns=[1], n_boot=5)
    for n, replace in ((0, True), (0, False), (4, False)):
        with pytest.raises(ValueError, match=f"n={n}"):
            rank_stability(TWO, ["a", "b"], ns=[n], n_boot=5, replace=replace)
    assert rank_stability(TWO, ["a", "b"], ns=[4], n_boot=5)["ns"] == [4]


def test_domain_winners():
    assert domain_winners(np.array([0.5, 0.9, 0.9]), ["a", "b", "c"]) == ["b", "c"]


def test_rank_stability_two_systems_known():
    res = rank_stability(TWO, ["a", "b"], ns=[1, 3], n_boot=20000, seed=3)
    by_n = {r["n"]: r for r in res["curve"]}
    assert by_n[1]["top1_held"] == pytest.approx(2 / 3, abs=0.015)
    assert by_n[3]["top1_held"] == pytest.approx(20 / 27, abs=0.015)
    assert by_n[3]["top1_lo"] <= 20 / 27 <= by_n[3]["top1_hi"]
    # 두 시스템이면 순위 전체 유지 = 1위 유지, tau 평균 = 2·P(유지) - 1 (n 홀수, 동점 없음)
    assert by_n[3]["order_held"] == by_n[3]["top1_held"]
    assert by_n[3]["tau_mean"] == pytest.approx(2 * by_n[3]["top1_held"] - 1)
    assert res["pair_hold"][0][1] == pytest.approx(20 / 27, abs=0.015)


def test_ties_are_not_held():
    # n=2에서 동점 확률 4/9 → 엄격 기준 유지 확률 = (2/3)² = 4/9
    res = rank_stability(TWO, ["a", "b"], ns=[2], n_boot=20000, seed=4)
    assert res["curve"][0]["top1_held"] == pytest.approx(4 / 9, abs=0.015)


def test_separated_systems_and_topk():
    X = np.vstack([np.ones(40), np.full(40, 0.5), np.zeros(40), np.full(40, 0.25)])
    res = rank_stability(X, ["a", "b", "c", "d"], ns=[5, 40], n_boot=200, topks=(2,))
    for r in res["curve"]:
        assert r["top1_held"] == r["order_held"] == r["top2_held"] == 1.0
        assert r["tau_mean"] == 1.0
    assert res["pairs"] == [("a", "b"), ("b", "d"), ("d", "c")]


def test_without_replacement_full_set():
    res = rank_stability(TWO, ["a", "b"], ns=[3], n_boot=50, replace=False)
    assert res["curve"][0]["order_held"] == 1.0


def test_best_share_splits_ties():
    X = np.array([[1.0, 0.0], [1.0, 0.0]])  # 항상 동점
    res = rank_stability(X, ["a", "b"], ns=[1], n_boot=100)
    assert res["curve"][0]["best_share"] == pytest.approx([0.5, 0.5])
    assert res["curve"][0]["top1_held"] == 0.0


def test_pair_analysis_and_approx_check():
    res = rank_stability(TWO, ["a", "b"], ns=[1, 3, 101], n_boot=4000, seed=5)
    pa = pair_analysis(TWO, ["a", "b"], res)[0]
    assert pa["gap"] == pytest.approx(1 / 3) and pa["discordance"] == pytest.approx(1.0)
    assert pa["n_exact"] == exact_n_required(2 / 3, 1 / 3)
    # 격자 101에서 이미 0.975를 넘음 → 시뮬레이션 최소 n은 격자값 101
    assert paired_sum_probs(101, 2 / 3, 1 / 3)[0] > 0.975 and pa["n_sim_grid"] == 101
    rows = approximation_check(TWO, res)
    assert [r["n"] for r in rows] == [1, 3, 101]
    assert {(r["pair"], r["upper"], r["lower"]) for r in rows} == {(0, "a", "b")}
    assert rows[1]["exact"] == pytest.approx(20 / 27)
    assert rows[1]["normal"] == pytest.approx(normal_hold_prob(3, 1 / 3, 1.0))
    for r in rows:
        assert r["sim"] == pytest.approx(r["exact"], abs=0.03)


def test_extrapolation_check_matches_required_n():
    # a만 맞힘 9문항, b만 맞힘 6문항, 나머지 85문항 → 필요한 n이 전체 질문 수 100보다 크다
    a = np.array([1.0] * 9 + [0.0] * 6 + [1.0] * 85)
    b = np.array([0.0] * 9 + [1.0] * 6 + [1.0] * 85)
    X = np.vstack([a, b, b])  # b 두 개는 동점이라 가를 수 없는 쌍이고 결과에서 빠진다
    names = ["a", "b1", "b2"]
    pairs = pair_analysis(X, names, rank_stability(X, names, ns=[100], n_boot=50))
    rows = extrapolation_check(pairs, n_boot=20_000, seed=0)
    assert [r["lower"] for r in rows] == ["b1"] and rows[0]["n_exact"] > 100
    expected = paired_sum_probs(rows[0]["n_exact"], 0.09, 0.06)[0]
    assert rows[0]["hold"] == pytest.approx(expected, abs=0.005)
    assert rows[0]["power_at_exact"] == pytest.approx(0.5, abs=0.03)
    assert rows[0]["power_at_power80"] == pytest.approx(0.8, abs=0.02)


def test_normal_n_required_power():
    # 검정력 50%는 z_power = 0 → 기존 (1.96·σ/δ)² 와 같음
    assert normal_n_required(0.1, 0.3, power=0.5) == pytest.approx(normal_n_required(0.1, 0.3))
    # 검정력 80%: δ=0.1, 불일치 0.3 → σ²=0.29, n = ((1.959964 + 0.841621)·√0.29 / 0.1)² ≈ 227.6
    want = ((1.959963984540054 + 0.8416212335729143) * math.sqrt(0.29) / 0.1) ** 2
    assert normal_n_required(0.1, 0.3, power=0.8) == pytest.approx(want)
    assert normal_n_required(0.1, 0.3, power=0.8) == pytest.approx(227.6175, abs=1e-3)
    with pytest.raises(ValueError):
        normal_n_required(0.1, 0.3, power=1.0)
    r = flip_probability(300, gap=0.01, discordance=0.05)
    assert r["n_power80_normal"] == pytest.approx(normal_n_required(0.01, 0.05, power=0.8))


def test_flip_probability_float_rounding_regression():
    # accuracy=1.0, gap=0.1 → 독립 가정 불일치율이 부동소수로 gap보다 아주 조금 작게 나올 수 있다
    r = flip_probability(10, 0.1, accuracy=1.0)
    assert r["discordance"] == pytest.approx(0.1)
    # 불일치 = gap 이면 아래 쪽만 맞힌 질문이 없다 → 역전 불가능, 동점은 불일치 질문이 0개일 때만
    assert r["p_reverse"] == 0.0
    assert r["p_tie"] == pytest.approx(0.9**10)
    flip_probability(10, 0.1, discordance=0.1 - 1e-15)  # 허용 오차 안
    with pytest.raises(ValueError):
        flip_probability(10, 0.1, discordance=0.1 - 1e-6)


def test_pair_analysis_grid_and_identical_pair():
    """격자에서 기준 밑으로 다시 내려가면 그 뒤부터 센다. 결과가 같은 쌍은 p = 1."""
    X = np.vstack([TWO, TWO[1:]])
    result = {"pair_index": [(0, 1), (1, 2)], "ns": [5, 10, 15, 20], "systems": list("abc")}
    result["pair_hold"] = [[0.99, 0.9, 0.975, 0.98], [0.0] * 4]
    first, same = pair_analysis(X, list("abc"), result)
    assert first["n_sim_grid"] == 15 and same["n_sim_grid"] is None
    assert (first["p_pos"], first["p_neg"]) == pytest.approx((2 / 3, 1 / 3))
    assert first["n_normal"] == pytest.approx(normal_n_required(1 / 3, 1.0))
    assert (same["discordance"], same["mcnemar_p"], same["n_exact"]) == (0.0, 1.0, None)
    loose = pair_analysis(X, list("abc"), result, target=0.9)[0]
    assert loose["n_sim_grid"] == 5 and loose["n_exact"] == exact_n_required(2 / 3, 1 / 3, 0.9)


def test_extrapolation_counts_only_strict_lead():
    # 두 문항에서 0.6²=0.36 만 엄격한 우위다. 하나씩 나눠 맞힌 0.48 은 동점이라 세지 않는다
    pair = {"upper": "a", "lower": "b", "gap": 0.2, "p_pos": 0.6, "p_neg": 0.4}
    row = extrapolation_check([{**pair, "n_exact": 2, "n_power80_normal": 1.2}], n_boot=20_000)[0]
    assert row["hold"] == pytest.approx(0.36, abs=0.02)
    assert row["power_at_exact"] == row["power_at_power80"] == 0.0 and row["n_power80"] == 2


def test_extrapolation_without_exact_n():
    pair = {"upper": "a", "lower": "b", "gap": 0.5, "p_pos": 0.5, "p_neg": 0.0}
    row = extrapolation_check([{**pair, "n_exact": None, "n_power80_normal": 9.2}], n_boot=4000)[0]
    assert row["hold"] is None and row["power_at_exact"] is None and row["n_power80"] == 10
    # 한쪽만 맞히므로 (n+) ≥ 1.96·√(n+), 곧 n+ ≥ 4 일 확률이다
    want = stats.binom.sf(3, 10, 0.5)
    assert row["power_at_power80"] == pytest.approx(want, abs=0.03)
    assert extrapolation_check([{**pair, "gap": 0.0}]) == []


def test_pair_analysis_mcnemar_known():
    # a만 맞힘 9문항, b만 맞힘 6문항, 둘 다 맞힘 5문항 → McNemar 정확 p = 2·Σ_{k≤6} C(15,k) / 2^15
    a = np.array([1.0] * 9 + [0.0] * 6 + [1.0] * 5)
    b = np.array([0.0] * 9 + [1.0] * 6 + [1.0] * 5)
    X = np.vstack([a, b])
    res = rank_stability(X, ["a", "b"], ns=[20], n_boot=50)
    pa = pair_analysis(X, ["a", "b"], res)[0]
    want = 2 * sum(math.comb(15, k) for k in range(7)) / 2**15
    assert (pa["n_pos"], pa["n_neg"]) == (9, 6)
    assert pa["mcnemar_p"] == pytest.approx(want)
    assert pa["mcnemar_p"] == pytest.approx(0.6072, abs=1e-4)
    assert pa["n_power80_normal"] == pytest.approx(normal_n_required(3 / 20, 15 / 20, power=0.8))
