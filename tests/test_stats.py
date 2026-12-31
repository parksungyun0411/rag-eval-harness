"""통계 손계산 검증."""

import pytest

from rag_eval.stats import kendall_tau, mcnemar_test, spearman_rho, wilson_interval


def test_wilson_8_of_10():
    # p=0.8, n=10, z=1.96: center = (0.8 + 0.19208)/1.38416, half = 1.96*sqrt(0.025604)/1.38416
    lo, hi = wilson_interval(8, 10)
    assert lo == pytest.approx(0.4902, abs=1e-4)
    assert hi == pytest.approx(0.9433, abs=1e-4)


def test_wilson_edges():
    lo, hi = wilson_interval(0, 20)
    assert lo == 0.0 and 0 < hi < 0.2
    lo, hi = wilson_interval(20, 20)
    assert hi == 1.0 and 0.8 < lo < 1.0
    assert wilson_interval(1, 1) == pytest.approx((0.20654, 1.0), abs=1e-5)
    for k, n in ((0, 0), (0, -1)):
        with pytest.raises(ValueError, match="n은 1 이상"):
            wilson_interval(k, n)
    for k in (-1, 21):
        with pytest.raises(ValueError, match="successes"):
            wilson_interval(k, 20)


def test_mcnemar_exact():
    # 불일치 b=10, c=2 → 정확 이항: p = 2 * (C(12,0)+C(12,1)+C(12,2)) / 2^12 = 158/4096
    a = [1] * 10 + [0] * 2 + [1] * 5 + [0] * 3
    b = [0] * 10 + [1] * 2 + [1] * 5 + [0] * 3
    res = mcnemar_test(a, b)
    assert (res.b, res.c, res.method) == (10, 2, "exact")
    assert res.p_value == pytest.approx(158 / 4096)


def test_mcnemar_chi2():
    # b=20, c=10 → (|20-10|-1)^2/30 = 2.7, df=1 → p ≈ 0.10035
    a = [1] * 20 + [0] * 10
    b = [0] * 20 + [1] * 10
    res = mcnemar_test(a, b)
    assert res.method == "chi2-cc"
    assert res.statistic == pytest.approx(2.7)
    assert res.p_value == pytest.approx(0.10035, abs=1e-4)


def test_mcnemar_no_discordance():
    res = mcnemar_test([1, 0, 1], [1, 0, 1])
    assert res.p_value == 1.0 and res.method == "none" and res.statistic == 0.0


def test_mcnemar_boundaries():
    # 불일치 24건까지 정확 이항, 25건부터 카이제곱. 0.5는 성공이다
    exact = mcnemar_test([0.5] * 14 + [0.4] * 10, [0.4] * 14 + [0.5] * 10)
    assert (exact.b, exact.c, exact.method, exact.statistic) == (14, 10, "exact", 10.0)
    chi2 = mcnemar_test([1] * 15 + [0] * 10, [0] * 15 + [1] * 10)
    assert chi2.method == "chi2-cc" and chi2.statistic == pytest.approx(16 / 25)
    assert mcnemar_test([1, 0], [0, 1]).p_value == 1.0  # 1 대 1
    both = mcnemar_test([1, 0.5, 0.5], [0.5, 1, 0.5])  # 둘 다 성공
    assert (both.b, both.c, both.method) == (0, 0, "none")
    with pytest.raises(ValueError, match="질의 수가 다릅니다"):
        mcnemar_test([1, 0], [1])


def test_rank_correlations():
    # 6쌍 중 (2,3) 한 쌍만 불일치 → tau = (5-1)/6
    tau, _ = kendall_tau([1, 2, 3, 4], [1, 3, 2, 4])
    assert tau == pytest.approx(4 / 6)
    # d = [0, 1, -1, 0], sum d^2 = 2 → rho = 1 - 6*2/(4*15) = 0.8
    rho, _ = spearman_rho([1, 2, 3, 4], [1, 3, 2, 4])
    assert rho == pytest.approx(0.8)
    tau, _ = kendall_tau([1, 2, 3], [3, 2, 1])
    assert tau == pytest.approx(-1.0)


@pytest.mark.parametrize("corr", [kendall_tau, spearman_rho])
def test_rank_correlation_input_validation(corr):
    assert corr([1, 2], [3, 5])[0] == pytest.approx(1.0)
    for x, y in (([1, 2, 3], [1, 2]), ([1], [1]), ([], [])):
        with pytest.raises(ValueError, match="길이가 같고"):
            corr(x, y)
