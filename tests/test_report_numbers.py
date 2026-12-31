"""리더보드 보고서·CSV·웹 데이터의 숫자가 정답 행렬에서 직접 계산한 값과 같은지 본다.

같은 검사를 합성 데이터로 새로 만든 결과와 저장소에 올려 둔 결과에 모두 돌린다.
원본 데이터는 필요 없다.
"""

import csv
import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy import stats as st

from rag_eval.datasets import allganize_ko
from rag_eval.datasets.allganize_ko import DOMAINS, CorrectnessMatrix
from rag_eval.leaderboard_experiment import CURVE_KEYS, DOMAIN_NS, OVERALL_NS, _f, run
from rag_eval.rankstab import (
    exact_n_required,
    extrapolation_check,
    pair_analysis,
    paired_sum_probs,
    rank_stability,
)
from rag_eval.stats import wilson_interval

ROOT = Path(__file__).parent.parent
Z = st.norm.ppf([0.975, 0.8])


def write_synthetic(path):
    """시스템 8개 × 질문 80건. 표의 갈래마다 해당하는 인접 쌍이 하나씩 있다."""
    order = np.random.default_rng(3).permutation(80)
    X = np.zeros((8, 80), dtype=int)
    X[:3, order[:70]] = 1  # sys0·sys1: 답이 모두 같음
    X[2, order[:9]] = 0  # sys1·sys2: 9 대 0 → McNemar p 0.0039
    X[3] = X[2]
    X[3, order[9:33]], X[3, order[:9]], X[3, order[70:73]] = 0, 1, 1  # 24 대 12 → 80문항에서 갈림
    X[4] = np.arange(80) % 2
    X[5] = 1 - X[4]
    X[5, 0] = 0  # sys4·sys5: 40 대 39 → 필요한 질문 수가 탐색 상한을 넘음
    X[6, order[:8]] = 1  # sys5·sys6: 뚜렷이 갈림
    X[7, order[:6]] = 1  # sys6·sys7: 2 대 0 → 정규 근사가 많이 어긋남
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["domain", *(f"sys{i}_ox" for i in range(8))])
        for q in range(80):
            w.writerow([DOMAINS[q % 5], *("XO"[v] for v in X[:, q])])
    return path


@pytest.fixture(scope="module")
def fixture_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("run")
    data, logged = write_synthetic(out / "data.csv"), []
    res = run(data, out / "reports", out / "web", n_boot=200, command="make x", log=logged.append)
    report = out / "reports" / "REPORT.md"
    assert logged == ["[rankstab] 시스템 8개 × 질문 80건", f"[rankstab] {report}"]
    return out / "reports", out / "web", res


@pytest.fixture(params=["fixture", "committed"])
def outputs(request):
    if request.param == "committed":
        return ROOT / "reports", ROOT / "web" / "data"
    return request.getfixturevalue("fixture_run")[:2]


def rows_of(out, name):
    with open(out / "rank_stability" / f"{name}.csv", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def close(row, **want):
    """CSV 는 소수 여섯 자리로 적는다."""
    for k, v in want.items():
        assert row[k] in ("nan", "inf") or len(row[k].partition(".")[2]) == 6, (k, row)
        assert float(row[k]) == pytest.approx(v, abs=5.1e-7, nan_ok=True), (k, row)


def report_tables(out):
    """REPORT.md 의 표를 {첫 머리글들: 본문 행} 으로 읽는다."""
    tables, block = {}, []
    for line in [*(out / "REPORT.md").read_text(encoding="utf-8").splitlines(), ""]:
        if line.startswith("|"):
            block.append([c.strip() for c in line.strip("|").split(" | ")])
        elif block:
            tables[tuple(block[0][:3])] = block[2:]
            block = []
    return tables


def pairs_of(cm):
    order = np.argsort(-cm.X.mean(axis=1), kind="stable")
    return [(int(a), int(b)) for a, b in zip(order[:-1], order[1:], strict=True)]


def test_leaderboard(outputs):
    out, web = outputs
    cm = CorrectnessMatrix.from_csv(out / "rank_stability" / "correctness_matrix.csv")
    q = cm.X.shape[1]
    order = np.argsort(-cm.X.sum(axis=1), kind="stable")
    rows, data = rows_of(out, "leaderboard"), json.loads((web / "results.json").read_text("utf-8"))
    table = report_tables(out)["순위", "시스템", "정답"]
    assert len(rows) == len(table) == len(data["leaderboard"]) == len(cm.systems)
    for rank, (i, r, t, w) in enumerate(zip(order, rows, table, data["leaderboard"], strict=True)):
        c = int(cm.X[i].sum())
        lo, hi = st.binomtest(c, q).proportion_ci(method="wilson")
        by_domain = {d: cm.X[i][np.array(cm.domains) == d].mean() for d in DOMAINS}
        assert (r["rank"], r["system"], r["correct"], r["n"]) == (
            str(rank + 1),
            cm.systems[i],
            str(c),
            str(q),
        )
        close(r, accuracy=c / q, wilson_lo=lo, wilson_hi=hi, **by_domain)
        assert t == [
            str(rank + 1),
            cm.systems[i],
            f"{c}/{q}",
            f"{c / q:.3f}",
            f"[{lo:.3f}, {hi:.3f}]",
            *(f"{v:.2f}" for v in by_domain.values()),
        ]
        assert [w[k] for k in ("rank", "system", "correct", "n")] == [rank + 1, cm.systems[i], c, q]
        assert [w["accuracy"], *w["ci"]] == pytest.approx([c / q, lo, hi])
        assert w["domains"] == pytest.approx(by_domain)
        assert data["correct_bits"][cm.systems[i]] == "".join(str(int(v)) for v in cm.X[i])
    assert data["question_domains"] == cm.domains and data["domains"] == list(DOMAINS)


def test_pairs(outputs):
    out, web = outputs
    cm = CorrectnessMatrix.from_csv(out / "rank_stability" / "correctness_matrix.csv")
    q, S = cm.X.shape[1], len(cm.systems)
    rows, approx = rows_of(out, "adjacent_pairs"), rows_of(out, "approx_check")
    extra = iter(rows_of(out, "extrapolation_check"))
    web_pairs = json.loads((web / "results.json").read_text("utf-8"))["pairs"]
    table = report_tables(out)["순위", "위", "아래"]
    grid = len(OVERALL_NS)
    assert len(rows) == len(table) == len(web_pairs) == S - 1
    assert len(approx) == (S - 1) * grid
    separated = 0
    for k, (i, j) in enumerate(pairs_of(cm)):
        up = int(((cm.X[i] == 1) & (cm.X[j] == 0)).sum())
        down = int(((cm.X[i] == 0) & (cm.X[j] == 1)).sum())
        gap, disc = up / q - down / q, up / q + down / q
        sd = math.sqrt(disc - gap**2)
        # 정확도가 같은 두 시스템은 질문을 아무리 늘려도 갈리지 않는다
        n50, n80 = ((z * sd / gap) ** 2 if gap else math.inf for z in (Z[0], Z.sum()))
        p = st.binomtest(up, up + down).pvalue if disc else 1.0
        n_exact = exact_n_required(up / q, down / q, 0.975)
        separated += n_exact is not None and n_exact <= q
        names = {"upper": cm.systems[i], "lower": cm.systems[j]}
        # 격자: 이 n 부터 끝까지 시뮬레이션이 0.975 이상
        sims = approx[k * grid : (k + 1) * grid]
        ok = [float(r["sim"]) >= 0.975 for r in sims]
        n_grid = next((n for t, n in enumerate(OVERALL_NS) if all(ok[t:])), None)
        for r, n in zip(sims, OVERALL_NS, strict=True):
            assert r["n"] == str(n) and names.items() <= r.items()
            close(
                r,
                exact=paired_sum_probs(n, up / q, down / q)[0],
                normal=st.norm.cdf((gap * n - 0.5) / (sd * math.sqrt(n))) if sd else 0.0,
            )
        blank = {"n_sim_grid": n_grid, "n_exact": n_exact}
        assert names.items() <= rows[k].items()
        assert {c: rows[k][c] for c in blank} == {
            c: "" if v is None else str(v) for c, v in blank.items()
        }
        assert (rows[k]["n_upper_only"], rows[k]["n_lower_only"]) == (str(up), str(down))
        close(rows[k], gap=gap, discordance=disc, p_pos=up / q, p_neg=down / q, mcnemar_p=p)
        close(rows[k], n_normal=n50, n_power80_normal=n80)
        if gap:  # 차이가 없는 쌍은 외삽 확인에서 빠진다
            e = next(extra)
            assert names.items() <= e.items() and e["n_exact"] == rows[k]["n_exact"]
            assert e["n_power80"] == str(math.ceil(n80))
            assert (e["hold"] == "") == (n_exact is None) == (e["power_at_exact"] == "")
        assert table[k] == [
            f"{k + 1}-{k + 2}",
            *names.values(),
            f"{gap:.3f}",
            f"{disc:.3f}",
            f"{up}/{down}",
            "<0.0001" if p < 1e-4 else f"{p:.4f}",
            f">{q}" if n_grid is None else str(n_grid),
            ">20000" if n_exact is None else str(n_exact),
            *(str(math.ceil(n)) if gap else "-" for n in (n50, n80)),
        ]
        w = web_pairs[k]
        assert names.items() <= w.items() and blank.items() <= w.items()
        assert (w["n_pos"], w["n_neg"]) == (up, down)
        assert [w["gap"], w["discordance"], w["mcnemar_p"]] == pytest.approx([gap, disc, p])
        assert [w["n_normal"], w["n_power80_normal"]] == (
            pytest.approx([n50, n80]) if gap else [None, None]
        )
    assert next(extra, None) is None
    report = (out / "REPORT.md").read_text(encoding="utf-8")
    assert f"갈리는 인접 쌍: {separated}/{S - 1}\n" in report


def test_simulation_sections(outputs):
    """전체·근사·외삽 표가 CSV 와 같다."""
    out, web = outputs
    tables, curve = report_tables(out), rows_of(out, "curve_overall")
    data = json.loads((web / "results.json").read_text("utf-8"))
    b, seed = data["meta"]["n_boot"], data["meta"]["seed"]
    assert [int(r["n"]) for r in curve] == list(OVERALL_NS) == data["meta"]["overall_ns"]
    f = {k: (lambda r, k=k: f"{float(r[k]):.3f}") for k in curve[0] if k != "n"}
    table = tables["n", "Kendall tau-b [95%]", "1위 유지 [반복 오차 95%]"]
    for r, t, w in zip(curve, table, data["overall_curve"], strict=True):
        tops = [f[f"top{k}_held"](r) if r[f"top{k}_held"] else "-" for k in (3, 5)]
        assert t == [
            r["n"],
            f"{f['tau_mean'](r)} [{f['tau_lo'](r)}, {f['tau_hi'](r)}]",
            f"{f['top1_held'](r)} [{f['top1_lo'](r)}, {f['top1_hi'](r)}]",
            f"{1 - float(r['top1_held']):.3f}",
            *tops,
            f"{float(r['order_held']):.4f}",
        ]
        assert "best_share" not in w
        close(r, **{k: v for k, v in w.items() if k != "n"})
        lo, hi = st.binomtest(round(float(r["top1_held"]) * b), b).proportion_ci(method="wilson")
        close(r, top1_lo=lo, top1_hi=hi)

    approx = [
        r | {c: float(r[c]) for c in ("sim", "exact", "normal")}
        for r in rows_of(out, "approx_check")
    ]
    summary = tables["비교", "최대 절대 차", "평균 절대 차"]
    for t, col in zip(summary, ("sim", "normal"), strict=True):
        d = [abs(r[col] - r["exact"]) for r in approx]
        assert t[1:] == [f"{max(d):.3f}", f"{sum(d) / len(d):.3f}", str(sum(v > 0.05 for v in d))]
    worst = tables["위", "아래", "n"]
    assert len(worst) == 8
    gaps = sorted((abs(r["normal"] - r["exact"]) for r in approx), reverse=True)[:8]
    by_key = {(r["upper"], r["lower"], r["n"]): r for r in approx}
    for t, gap in zip(worst, gaps, strict=True):
        r = by_key[tuple(t[:3])]
        assert abs(r["normal"] - r["exact"]) == pytest.approx(gap, abs=2e-6)
        assert t[3:] == [f"{r[c]:.3f}" for c in ("exact", "sim", "normal")]

    extra = rows_of(out, "extrapolation_check")
    want = []
    for key, n_key in (
        ("hold", "n_exact"),
        ("power_at_exact", "n_exact"),
        ("power_at_power80", "n_power80"),
    ):
        done = [(int(r[n_key]), float(r[key])) for r in extra if r[key]]
        ns, vals = zip(*done, strict=True)
        lo, hi = min(vals), max(vals)
        want.append([str(len(done)), f"{min(ns)}~{max(ns)}", f"{lo:.3f}", f"{hi:.3f}"])
    got = tables["확인한 값", "기대값", "쌍"]
    assert [t[2:] for t in got] == want
    assert [t[1] for t in got] == ["0.975 이상", "약 0.5", "약 0.8"]
    report = (out / "REPORT.md").read_text(encoding="utf-8")
    assert f"(쌍마다 {b}회, seed {seed + 6})" in report
    near_975, near_half = math.sqrt(0.975 * 0.025 / b), 0.5 / math.sqrt(b)
    assert f"0.975 근처에서 {near_975:.4f}, 0.5 근처에서 {near_half:.4f}" in report


def test_domains(outputs):
    out, web = outputs
    cm = CorrectnessMatrix.from_csv(out / "rank_stability" / "correctness_matrix.csv")
    curve, share = rows_of(out, "curve_domain"), rows_of(out, "domain_best_share")
    corr = rows_of(out, "domain_rank_corr")
    data = json.loads((web / "results.json").read_text("utf-8"))
    table = report_tables(out)["도메인", "1위(동률 포함)", "1위 정확도"]
    n = len(cm.systems)
    assert len(curve) == 5 * len(DOMAIN_NS) and len(share) == 5 * n
    assert [r["domain"] for r in corr] == list(DOMAINS) == [t[0] for t in table]
    for k, (d, c, t) in enumerate(zip(DOMAINS, corr, table, strict=True)):
        acc = cm.X[:, np.array(cm.domains) == d].mean(axis=1)
        winners = " / ".join(s for s, a in zip(cm.systems, acc, strict=True) if a == acc.max())
        tau, p = st.kendalltau(cm.X.mean(axis=1), acc)
        mine = share[k * n : (k + 1) * n]
        assert [(r["domain"], r["system"]) for r in mine] == [(d, s) for s in cm.systems]
        assert [float(r["accuracy"]) for r in mine] == pytest.approx(acc.tolist(), abs=5.1e-7)
        probs = [float(r["best_share_n60"]) for r in mine]
        assert sum(probs) == pytest.approx(1.0, abs=1e-4)
        assert c["winners"] == winners == data["domain_winners"][d]
        close(c, winner_accuracy=acc.max(), kendall_tau_vs_overall=tau, p_value=p)
        lines = curve[k * len(DOMAIN_NS) : (k + 1) * len(DOMAIN_NS)]
        assert [(r["domain"], int(r["n"])) for r in lines] == [(d, m) for m in DOMAIN_NS]
        for r, w in zip(lines, data["domain_curves"][d], strict=True):
            assert "best_share" not in w
            close(r, **{key: v for key, v in w.items() if key != "n"})
        # 나눠 센 1위 확률은 단독 1위 비율보다 작을 수 없다
        if " / " not in winners:
            assert probs[int(np.argmax(acc))] >= float(lines[-1]["top1_held"]) - 1e-6
        top = " · ".join(
            f"{cm.systems[i]} {probs[i]:.2f}" for i in sorted(range(n), key=lambda i: -probs[i])[:3]
        )
        tau_60 = float(lines[-1]["tau_mean"])
        assert t == [d, winners, f"{acc.max():.3f}", f"{tau:.3f}", top, f"{tau_60:.3f}"]


def test_report_header(outputs):
    out, web = outputs
    meta = json.loads((web / "results.json").read_text("utf-8"))["meta"]
    cm = CorrectnessMatrix.from_csv(out / "rank_stability" / "correctness_matrix.csv")
    info = dict(report_tables(out)["항목", "값"])
    assert (meta["dataset"], meta["revision"], meta["file"]) == (
        allganize_ko.REPO,
        allganize_ko.REVISION,
        allganize_ko.FILENAME,
    )
    assert info["리비전"] == f"`{meta['revision']}`" and meta["sha256"] in info["파일 · SHA-256"]
    assert info["규모"].startswith(f"시스템 {len(cm.systems)}개 × 질문 {len(cm.qids)}건")
    assert f"{meta['n_boot']}회, seed {meta['seed']} " in info["추출"]
    assert info["명령"] == f"`{meta['command']}`"
    assert meta["domain_ns"] == list(DOMAIN_NS)
    if out.parent == ROOT:
        assert meta["sha256"] == allganize_ko.SHA256
    else:
        assert meta["sha256"] == allganize_ko.sha256_of(out.parent / "data.csv")


def test_run_uses_distinct_seeds(fixture_run):
    """전체는 seed, 도메인은 seed+1~5, 외삽 확인은 seed+6 으로 뽑는다."""
    out, _, res = fixture_run
    cm = allganize_ko.load(out.parent / "data.csv")

    def check(rows, result):
        for r, c in zip(rows, result["curve"], strict=True):
            close(r, **{k: v for k, v in c.items() if k not in ("n", "best_share")})
            for k in CURVE_KEYS:  # 시스템이 셋뿐이라 상위 3·5 는 비어 있다
                assert bool(r[f"{k}_held"]) == (f"{k}_held" in c)

    overall = rank_stability(cm.X, cm.systems, OVERALL_NS, n_boot=200, seed=0)
    check(rows_of(out, "curve_overall"), overall)
    curves, share = rows_of(out, "curve_domain"), rows_of(out, "domain_best_share")
    for k, d in enumerate(DOMAINS):
        sub = cm.subset(d)
        one = rank_stability(sub.X, sub.systems, DOMAIN_NS, n_boot=200, seed=1 + k)
        check([r for r in curves if r["domain"] == d], one)
        got = [float(r["best_share_n60"]) for r in share if r["domain"] == d]
        assert got == pytest.approx(list(one["curve"][-1]["best_share"]), abs=5.1e-7)
    pairs = pair_analysis(cm.X, cm.systems, overall)
    for r, e in zip(
        rows_of(out, "extrapolation_check"), extrapolation_check(pairs, 200, seed=6), strict=True
    ):
        close(r, power_at_power80=e["power_at_power80"])
        for key in ("hold", "power_at_exact"):  # 필요한 질문 수가 상한을 넘은 쌍은 비워 둔다
            assert r[key] == ("" if e[key] is None else f"{e[key]:.6f}")
    assert res["pairs"] == pairs and res["meta"]["n_boot"] == 200
    # 웹 데이터 폴더를 주지 않으면 쓰지 않고, 명령을 주지 않으면 비워 둔다
    alone = out.parent / "alone"
    run(out.parent / "data.csv", alone, None, n_boot=5, log=lambda _: None)
    assert [p.name for p in alone.rglob("*.json")] == []
    assert "| 명령 | - |" in (alone / "REPORT.md").read_text(encoding="utf-8")


def test_wilson_and_format_helpers():
    assert _f(None) == _f(math.inf) == "-" and _f(0.12345, 4) == "0.1235"
    want = st.binomtest(9, 10).proportion_ci(method="wilson")
    assert wilson_interval(9, 10) == pytest.approx(tuple(want))
