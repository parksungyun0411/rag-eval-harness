"""매트릭스 실행 → 골든셋 비교 → 보고서 → 합성·판정까지, 가짜 검색기·가짜 LLM으로 연결 검증."""

import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import kendalltau

from rag_eval.cli import main as cli_main
from rag_eval.golden import _ranks, compare_golden_sets
from rag_eval.judge import (
    JUDGE_TEMPLATE,
    aggregate_judgments,
    judge_agreement,
    judge_answers,
    parse_judgment,
)
from rag_eval.matrix import run_matrix, summarize
from rag_eval.report import render_golden_report, render_judge_report, render_matrix_report
from rag_eval.stats import wilson_interval
from rag_eval.synth import _clean, generate_synthetic_golden
from rag_eval.types import GoldenSet, read_jsonl, write_jsonl

FIXTURES = Path(__file__).parent / "fixtures"


class FixedRetriever:
    """질의 문자열마다 정해진 순위를 돌려주는 가짜 검색기."""

    def __init__(self, table: dict[str, list[str]]):
        self.table = table

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        docs = self.table.get(query, [])[:k]
        return [(d, 1.0 / (i + 1)) for i, d in enumerate(docs)]


class FakeLLM:
    name = "fake"

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = 0

    def complete(self, system: str, prompt: str, max_tokens: int = 1024) -> str:
        self.calls += 1
        return self.outputs[(self.calls - 1) % len(self.outputs)]


class RecordingLLM(FakeLLM):
    """받은 프롬프트를 남긴다."""

    def complete(self, system: str, prompt: str, max_tokens: int = 1024) -> str:
        self.prompts = [*getattr(self, "prompts", []), prompt]
        return super().complete(system, prompt, max_tokens)


@pytest.fixture
def golden() -> GoldenSet:
    return GoldenSet.load(FIXTURES / "synthetic_golden", name="real")


def test_golden_load_and_judged(golden, tmp_path):
    assert golden.judged_qids() == ["q1", "q2", "q3"]
    golden.save(tmp_path / "g")
    again = GoldenSet.load(tmp_path / "g", name="real")
    assert again.qrels == golden.qrels and again.queries == golden.queries
    assert GoldenSet.load(tmp_path / "g").name == "g"  # 이름을 주지 않으면 폴더 이름


def test_golden_meta_and_blank_lines(tmp_path):
    gs = GoldenSet("n", {"q1": "질의"}, {"q1": {"d1": 2}}, {"q1": {"source_docid": "d1"}})
    gs.save(tmp_path)
    with open(tmp_path / "queries.jsonl", "a", encoding="utf-8") as f:
        f.write("\n  \n")
    assert GoldenSet.load(tmp_path, name="n") == gs
    assert write_jsonl(tmp_path / "x.jsonl", [{"a": 1}, {"a": 2}]) == 2


@pytest.mark.parametrize("bad", ["true", "1.9", '"2"'])
def test_golden_grade_must_be_integer(golden, tmp_path, bad):
    golden.save(tmp_path)
    with open(tmp_path / "qrels.jsonl", "a", encoding="utf-8") as f:
        f.write(f'{{"qid": "q1", "docid": "dx", "grade": {bad}}}\n')
    with pytest.raises(ValueError, match="grade"):
        GoldenSet.load(tmp_path)


def test_run_matrix_writes_rows(golden, tmp_path):
    good = FixedRetriever({"alpha beta": ["d1", "d2"], "gamma": ["d3"], "delta epsilon": ["d4"]})
    bad = FixedRetriever({"alpha beta": ["x", "d2"], "gamma": ["x"], "delta epsilon": ["x"]})
    built, logged = [], []

    def factory():
        built.append(1)
        return bad

    rows = run_matrix(
        {"good": good, "bad": factory},
        [golden],
        ks=(1, 2),
        depth=5,
        out_dir=tmp_path,
        log=logged.append,
    )
    assert len(rows) == 6 and built == [1]
    assert logged == ["[matrix] real × good: 3개 질의", "[matrix] real × bad: 3개 질의"]
    assert [(r["golden"], r["config"], r["qid"]) for r in rows[2:4]] == [
        ("real", "good", "q3"),
        ("real", "bad", "q1"),
    ]
    s = {x["config"]: x for x in summarize(rows)}
    assert s["good"]["hit@1"] == 1.0
    # bad: q1만 2위에서 d2(grade1) 적중 → hit@2 = 1/3, mrr = (1/2)/3
    assert s["bad"]["hit@2"] == pytest.approx(1 / 3)
    assert s["bad"]["mrr"] == pytest.approx(1 / 6)
    assert len(list(read_jsonl(tmp_path / "per_query.jsonl"))) == 6
    run = list(read_jsonl(tmp_path / "runs" / "real" / "good.jsonl"))
    assert run[0] == {"qid": "q1", "docids": ["d1", "d2"], "scores": [1.0, 0.5]}
    assert [r["qid"] for r in run] == ["q1", "q2", "q3"]
    with pytest.raises(ValueError, match="depth"):
        run_matrix({"good": good}, [golden], ks=(1, 10), depth=5)


def test_run_matrix_depth_latency_and_no_output(golden, tmp_path, monkeypatch, capsys):
    """기본값은 순위 100위까지. out_dir 을 주지 않으면 파일을 쓰지 않는다."""
    monkeypatch.chdir(tmp_path)
    clock = iter([10.0, 10.25] * 100)
    monkeypatch.setattr("rag_eval.matrix.time.perf_counter", lambda: next(clock))
    depths = []

    class Deep(FixedRetriever):
        def search(self, query, k):
            depths.append(k)
            return super().search(query, k)

    table = {golden.queries[q]: [f"d{i}" for i in range(50)] for q in golden.queries}
    rows = run_matrix({"deep": Deep(table)}, [golden])
    assert depths == [100] * 3 and [r["latency_ms"] for r in rows] == [250.0] * 3
    assert {k for k in rows[0] if k.startswith("hit")} == {"hit@1", "hit@5", "hit@10", "hit@20"}
    assert list(tmp_path.iterdir()) == []
    run_matrix({"deep": Deep(table)}, [golden], ks=(5,), depth=5)  # 가장 큰 k 와 같으면 된다


def test_summarize_groups_and_p95():
    rows = [
        {"golden": g, "config": c, "qid": f"q{i}", "latency_ms": float(i), "mrr": i / 100 + shift}
        for g, c, shift in (("real", "a", 0.0), ("real", "b", 0.5), ("synthetic", "a", 1.0))
        for i in range(100, -1, -1)
    ]
    out = summarize(rows)
    assert [(s["golden"], s["config"], s["n"]) for s in out] == [
        ("real", "a", 101),
        ("real", "b", 101),
        ("synthetic", "a", 101),
    ]
    assert [s["mrr"] for s in out] == pytest.approx([0.5, 1.0, 1.5])
    assert out[0]["latency_ms"] == 50.0 and out[0]["latency_p95_ms"] == 95.0
    assert summarize(rows[:1])[0]["latency_p95_ms"] == 100.0
    assert summarize(rows[:2])[0]["latency_p95_ms"] == 100.0


def _rows(golden_name, values):
    """설정별 hit@10 값을 질의 하나짜리 행으로 만든다."""
    return [
        {"golden": golden_name, "config": c, "qid": "q", "latency_ms": 1.0, "hit@10": v, "mrr": v}
        for c, v in values.items()
    ]


def test_synthetic_output_is_cleaned_and_pool_checked():
    for raw in (
        "등본 발급",
        " 질문: 등본 발급\n",
        '"등본 발급"',
        'Q: " 등본 발급 "',
        "질의:등본 발급",
    ):
        assert _clean(raw) == "등본 발급", raw
    with pytest.raises(ValueError, match="문서가 부족합니다: 1"):
        generate_synthetic_golden([{"docid": "c1", "text": "가"}], None, n=2)


def test_ranks_ties():
    assert _ranks([0.9, 0.5, 0.9, 0.1]) == [1.5, 3.0, 1.5, 4.0]
    assert _ranks([0.9, 0.5, 0.5]) == [1.0, 2.5, 2.5]


def test_compare_golden_sets():
    rows = _rows("real", {"a": 0.2, "b": 0.4, "c": 0.6}) + _rows(
        "synthetic", {"a": 0.5, "b": 0.9, "c": 0.7}
    )
    res = compare_golden_sets(rows, "real", "synthetic", metrics=("hit@10",))
    m = res["metrics"]["hit@10"]
    # 순위: real c>b>a, synthetic b>c>a → 3쌍 중 (b,c)만 불일치 → tau = 1/3
    assert m["kendall_tau"] == pytest.approx(1 / 3)
    # 순위 차 d = [0, 1, -1] → rho = 1 - 6*2/(3*8) = 0.5
    assert m["spearman_rho"] == pytest.approx(0.5)
    assert m["mean_gap"] == pytest.approx((0.3 + 0.5 + 0.1) / 3)
    assert m["best_config"] == {"real": "c", "synthetic": "b"}
    # 질의가 하나뿐이면 다시 뽑아도 같은 질의라 구간이 관측값과 같고, 같은 출처끼리의 tau 는 1이다
    assert m["paired_queries"]
    assert m["mean_gap_ci"] == pytest.approx([m["mean_gap"]] * 2)
    assert m["kendall_tau_interval"] == pytest.approx([1 / 3] * 2)
    assert m["same_source_tau"] == {"mean": 1.0, "interval": [1.0, 1.0], "p_le_observed": 0.0}
    assert [r["config"] for r in m["per_config"]] == ["a", "b", "c"]
    want = {"config": "b", "real": 0.4, "synthetic": 0.9, "gap": 0.5}
    assert m["per_config"][1] == {**want, "rank_real": 2.0, "rank_synthetic": 1.0}
    assert m["n_configs"] == 3 and res["configs"] == ["a", "b", "c"]
    # 한쪽에만 있는 설정은 빼고, 공통 설정이 2개면 비교한다
    two = _rows("real", {"a": 0.1, "b": 0.2, "x": 0.9}) + _rows(
        "synthetic", {"a": 0.3, "b": 0.1, "y": 0.9}
    )
    res = compare_golden_sets(two, "real", "synthetic", metrics=("mrr",), n_boot=5)
    assert res["configs"] == ["a", "b"] and res["metrics"]["mrr"]["kendall_tau"] == -1.0
    # 재추출도 공통 설정만 쓴다
    shared = [r for r in two if r["config"] in ("a", "b")]
    only = compare_golden_sets(shared, "real", "synthetic", metrics=("mrr",), n_boot=5)
    for key in ("mean_gap_ci", "kendall_tau_interval", "same_source_tau"):
        assert res["metrics"]["mrr"][key] == only["metrics"]["mrr"][key], key
    one = [r for r in two if r["config"] != "b"]
    with pytest.raises(ValueError, match="2개 이상"):
        compare_golden_sets(one, "real", "synthetic", metrics=("mrr",))


@pytest.mark.parametrize("paired", [False, True])
def test_compare_bootstrap_matches_direct_computation(paired):
    """난수 순서만 맞추고 표본 평균과 tau 를 한 번씩 직접 계산해 비교한다."""
    gen = np.random.default_rng(5)
    nb = 6 if paired else 9
    ma, mb = gen.random((4, 6)).round(2), gen.random((4, nb)).round(2)
    rows = [
        {"golden": g, "config": f"c{i}", "qid": f"q{j:02d}", "latency_ms": 1.0, "mrr": float(v)}
        for g, m in (("real", ma), ("synthetic", mb))
        for i, scores in enumerate(m)
        for j, v in enumerate(scores)
    ]
    m = compare_golden_sets(rows, "real", "synthetic", metrics=("mrr",), n_boot=300, seed=3)
    m = m["metrics"]["mrr"]
    rng = np.random.default_rng(3)
    ia = rng.integers(0, 6, size=(300, 6))
    ib = ia if paired else rng.integers(0, 9, size=(300, 9))
    ic = rng.integers(0, 6, size=(300, nb))  # 같은 출처: a 에서 b 의 질의 수만큼 다시 뽑는다
    gaps, taus, same = [], [], []
    for a, b, c in zip(ia, ib, ic, strict=True):
        x, y, z = ma[:, a].mean(axis=1), mb[:, b].mean(axis=1), ma[:, c].mean(axis=1)
        gaps.append((y - x).mean())
        taus.append(kendalltau(x.round(9), y.round(9)).statistic)
        same.append(kendalltau(x.round(9), z.round(9)).statistic)
    assert m["paired_queries"] is paired and m["n_queries"] == {"real": 6, "synthetic": nb}
    assert m["mean_gap_ci"] == pytest.approx(list(np.quantile(gaps, [0.025, 0.975])))
    assert m["kendall_tau_interval"] == pytest.approx(list(np.quantile(taus, [0.025, 0.975])))
    ref = m["same_source_tau"]
    assert ref["mean"] == pytest.approx(np.mean(same))
    assert ref["interval"] == pytest.approx(list(np.quantile(same, [0.025, 0.975])))
    observed = kendalltau(ma.mean(axis=1), mb.mean(axis=1)).statistic
    assert ref["p_le_observed"] == pytest.approx(np.mean(np.array(same) <= observed + 1e-6))


def test_compare_paired_queries_are_resampled_together():
    """같은 질의의 두 골든셋은 질의를 함께 뽑는다. 차이가 질의마다 같으면 다시 뽑아도 그대로다."""
    base = {"a": [0.013, 0.17, 0.71, 0.29, 0.41], "b": [0.53, 0.31, 0.11, 0.59, 0.23]}
    rows = [
        {"golden": g, "config": c, "qid": f"q{i}", "latency_ms": 1.0, "mrr": v + shift}
        for g, shift in (("real", 0.0), ("synthetic", 0.25))
        for c, vals in base.items()
        for i, v in enumerate(vals)
    ]
    m = compare_golden_sets(rows, "real", "synthetic", metrics=("mrr",), n_boot=200)
    m = m["metrics"]["mrr"]
    assert m["paired_queries"] and m["n_queries"] == {"real": 5, "synthetic": 5}
    assert m["mean_gap_ci"] == pytest.approx([0.25, 0.25])
    assert m["kendall_tau_interval"] == pytest.approx([1.0, 1.0])
    assert m["same_source_tau"]["interval"][0] < 1.0  # 따로 뽑으면 순위가 달라진다


def test_compare_same_source_tau_matches_closed_form():
    # real: 질의 3건 중 2건은 a, 1건은 b 가 이긴다. synthetic: 3건 모두 b 가 이긴다 → 관측 tau = -1
    def rows(golden_name, a_wins):
        return [
            {"golden": golden_name, "config": c, "qid": f"{golden_name}{i}", "latency_ms": 1.0}
            | {"mrr": float(win if c == "a" else not win)}
            for i, win in enumerate(a_wins)
            for c in "ab"
        ]

    data = rows("real", [True, True, False]) + rows("synthetic", [False] * 3)
    m = compare_golden_sets(data, "real", "synthetic", metrics=("mrr",))["metrics"]["mrr"]
    assert m["kendall_tau"] == pytest.approx(-1.0) and not m["paired_queries"]
    # 3건을 다시 뽑아 a 가 앞설 확률 p = (8 + 12) / 27. 두 표본의 순위가 엇갈릴 확률은 2p(1-p)
    p = 20 / 27
    assert m["same_source_tau"]["p_le_observed"] == pytest.approx(2 * p * (1 - p), abs=0.02)
    assert m["same_source_tau"]["mean"] == pytest.approx(1 - 4 * p * (1 - p), abs=0.04)


def test_reports(golden, tmp_path):
    good = FixedRetriever({"alpha beta": ["d1", "d2"], "gamma": ["d3"], "delta epsilon": ["d4"]})
    bad = FixedRetriever({})
    rows = run_matrix(
        {"good": good, "bad": bad}, [golden], ks=(1, 10), depth=10, log=lambda _: None
    )
    p = render_matrix_report(rows, tmp_path, baseline="bad")
    text = p.read_text(encoding="utf-8")
    assert "McNemar" in text and "`good`" in text
    assert (tmp_path / "recall_at_k_real.png").exists()

    rows2 = _rows("real", {"a": 0.2, "b": 0.4, "c": 0.6}) + _rows(
        "synthetic", {"a": 0.5, "b": 0.9, "c": 0.7}
    )
    comp = compare_golden_sets(rows2, "real", "synthetic", metrics=("hit@10",))
    g = render_golden_report(comp, tmp_path, plot_metric="hit@10")
    assert "Kendall" in g.read_text(encoding="utf-8")
    assert (tmp_path / "golden_scatter_real_synthetic_hit_at_10.png").exists()

    scores = {"groundedness": 5, "correctness": 3, "helpfulness": 4}
    judgments = [{"qid": "q", "judge": name, **scores} for name in ("j1", "j2")]
    j = render_judge_report(judgments, tmp_path).read_text(encoding="utf-8")
    assert "판정 모델 `j1`" in j and "일치: `j1` 대 `j2`" in j


def test_judge_agreement_known():
    def rows(scores):
        return [
            {"qid": f"q{i}", "groundedness": s, "correctness": 5, "helpfulness": 1}
            for i, s in enumerate(scores)
        ]

    broken = {"qid": "q9", "parse_error": "깨진 출력"}
    # 통과 여부 표: 둘 다 통과 2, a만 1, b만 0, 둘 다 탈락 1 → 일치 0.75, 우연 0.5, kappa 0.5
    res = judge_agreement(rows([5, 4, 4, 2]) + [broken], rows([4, 4, 3, 1]) + [broken])
    assert res["n"] == 4
    assert res["criteria"]["groundedness"]["agreement"] == pytest.approx(0.75)
    assert res["criteria"]["groundedness"]["kappa"] == pytest.approx(0.5)
    assert res["criteria"]["correctness"] == {"agreement": 1.0, "kappa": None}
    # 통과율이 서로 다른 표: 둘 다 통과 1, a만 2, 둘 다 탈락 1 → 일치 0.5, 우연 0.25*0.75+0.75*0.25
    # 한쪽에만 있는 q4 와 한쪽만 파싱에 실패한 q5 는 세지 않는다
    a = [*rows([5, 4, 4, 2, 5]), {**rows([4])[0], "qid": "q5"}]
    b = [*rows([4, 1, 3, 3]), {"qid": "q5", "parse_error": "x"}]
    res = judge_agreement(a, b)
    assert res["n"] == 4 and res["criteria"]["groundedness"] == pytest.approx(
        {"agreement": 0.5, "kappa": (0.5 - 0.375) / (1 - 0.375)}
    )
    assert judge_agreement([broken], [broken]) == {"n": 0, "criteria": {}}
    # 한쪽만 파싱에 실패한 답변도 뺀다
    fixed = {**rows([5])[0], "qid": broken["qid"]}
    assert judge_agreement([broken], [fixed]) == judge_agreement([fixed], [broken])
    assert judge_agreement([broken], [fixed])["n"] == 0


def test_synth():
    corpus = [{"docid": f"d{i}", "text": f"문서 {i}"} for i in range(5)]
    llm = FakeLLM(['질문: "주민등록 이전은 어떻게 하나요?"', ""])
    gs = generate_synthetic_golden(corpus, llm, n=4, seed=0, log=lambda _: None)
    # 빈 출력 2건은 건너뜀
    assert len(gs.queries) == 2
    qid = next(iter(gs.queries))
    assert gs.queries[qid] == "주민등록 이전은 어떻게 하나요?"
    assert gs.qrels[qid] == {gs.meta[qid]["source_docid"]: 2}
    with pytest.raises(ValueError):
        generate_synthetic_golden(corpus, llm, n=10)
    assert gs.meta[qid]["generator"] == "fake"


def test_synth_filters_and_cuts_docs():
    corpus = [{"docid": f"d{i}", "text": "가" * (2995 + i)} for i in range(12)]
    llm, logged = RecordingLLM(["Q: 질문"]), []
    gs = generate_synthetic_golden(
        corpus,
        llm,
        n=10,
        template="<{text}>",
        doc_filter=lambda d: d["docid"] not in ("d0", "d1"),
        log=logged.append,
    )
    want = random.Random(42).sample(corpus[2:], 10)  # 거른 뒤 남은 문서가 n건이면 그대로 쓴다
    assert list(gs.queries) == [f"syn-{d['docid']}" for d in want]
    assert set(gs.queries.values()) == {"질문"}
    assert llm.prompts == [f"<{d['text'][:3000]}>" for d in want]
    assert logged == ["[synth] 10/10"]


def test_parse_judgment():
    ok = parse_judgment(
        '설명 {"groundedness": 4, "correctness": 2, "helpfulness": 5, "rationale": "r"}'
    )
    assert ok == {"groundedness": 4, "correctness": 2, "helpfulness": 5, "rationale": "r"}
    assert parse_judgment('{"groundedness": 1, "correctness": 5, "helpfulness": 1}') == {
        "groundedness": 1,
        "correctness": 5,
        "helpfulness": 1,
        "rationale": "",
    }
    assert parse_judgment("no json") is None
    assert parse_judgment('{"groundedness": 4,}') is None
    assert parse_judgment('{"groundedness": 9, "correctness": 2, "helpfulness": 5}') is None


@pytest.mark.parametrize("bad", ["true", "4.9", "4.0", '"4"', "null", "0", "6"])
def test_judgment_scores_must_be_integers(bad):
    """1~5 정수가 아닌 점수는 내림하거나 바꿔 읽지 않고 채점 실패로 남긴다."""
    raw = f'{{"groundedness": 5, "correctness": {bad}, "helpfulness": 3}}'
    assert parse_judgment(raw) is None
    answer = {"qid": "q0", "question": "q", "answer": "a", "reference": "r", "contexts": ["c"]}
    rows = judge_answers([answer], FakeLLM([raw]), n=None, log=lambda _: None)
    assert rows[0]["parse_error"] == raw and "correctness" not in rows[0]


@pytest.mark.parametrize("extra", [{}, {"contexts": "문맥 하나"}])
def test_judge_rejects_answers_without_context_list(extra):
    """문맥이 빠지거나 문자열이면 근거 항목이 엉뚱하게 채점된다. 호출하기 전에 멈춘다."""
    llm = FakeLLM([])
    answer = {"qid": "q0", "question": "q", "answer": "a", "reference": "r", **extra}
    with pytest.raises(ValueError, match="contexts.*q0"):
        judge_answers([answer], llm, n=None, log=lambda _: None)


def test_judge_samples_and_builds_prompt():
    answers = [
        {
            "qid": f"q{i}",
            "question": f"질문{i}",
            "answer": f"답{i}",
            "reference": f"기준{i}",
            "contexts": ["가" * 4000, "나" * 4000],
        }
        for i in range(60)
    ]
    llm, logged = RecordingLLM(["x" * 600]), []
    rows = judge_answers(answers, llm, log=logged.append)
    picked = random.Random(42).sample(answers, 50)  # 기본값: 시드 42로 50건
    assert [r["qid"] for r in rows] == [a["qid"] for a in picked]
    assert rows[0] == {"qid": picked[0]["qid"], "judge": "fake", "parse_error": "x" * 500}
    assert logged == [f"[judge] {i}/50" for i in (10, 20, 30, 40, 50)]
    prompt, i = llm.prompts[0], picked[0]["qid"][1:]
    assert all(t in prompt for t in (f"질문{i}\n", f"기준{i}\n", f"답{i}\n"))
    # 문맥은 구분선(5자)까지 합쳐 6,000자에서 자른다
    assert (prompt.count("가" * 4000), prompt.count("나")) == (1, 1995 + JUDGE_TEMPLATE.count("나"))
    # 표본 수가 답변 수 이상이면 섞지 않고 모두 채점한다
    for n in (60, 61, None):
        rows = judge_answers(answers, llm, n=n, log=lambda _: None)
        assert [r["qid"] for r in rows] == [a["qid"] for a in answers]


def test_judge_and_aggregate():
    answers = [
        {"qid": f"q{i}", "question": "q", "answer": "a", "reference": "r", "contexts": ["c"]}
        for i in range(4)
    ]
    llm = FakeLLM(
        [
            '{"groundedness": 5, "correctness": 4, "helpfulness": 3}',
            '{"groundedness": 2, "correctness": 4, "helpfulness": 3}',
            "깨진 출력",
        ]
    )
    js = judge_answers(answers, llm, n=None, log=lambda _: None)
    assert len(js) == 4 and "parse_error" in js[2]
    agg = aggregate_judgments(js)
    assert agg["n"] == 4 and agg["n_valid"] == 3
    # groundedness: 5, 2, 5 → 평균 4, 통과 2/3
    assert agg["criteria"]["groundedness"]["mean"] == pytest.approx(4.0)
    assert agg["criteria"]["groundedness"]["pass_rate"] == pytest.approx(2 / 3)
    assert agg["criteria"]["groundedness"]["pass_ci"] == list(wilson_interval(2, 3))
    assert agg["criteria"]["correctness"]["pass_rate"] == 1.0  # 4점부터 통과
    assert aggregate_judgments(js[2:3]) == {"n": 1, "n_valid": 0, "criteria": {}}


def test_cli_compare_and_report(tmp_path):
    rows = _rows("real", {"a": 0.2, "b": 0.4, "c": 0.6}) + _rows(
        "synthetic", {"a": 0.5, "b": 0.9, "c": 0.7}
    )
    for r in rows:
        r.update({"recall@10": r["hit@10"], "ndcg@10": r["hit@10"], "map": r["hit@10"]})
    pq = tmp_path / "per_query.jsonl"
    pq.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    cli_main(["compare", "--per-query", str(pq), "--out", str(tmp_path / "golden.json")])
    comp = json.loads((tmp_path / "golden.json").read_text(encoding="utf-8"))
    assert comp["metrics"]["hit@10"]["n_configs"] == 3
    cli_main(["report", "--golden", str(tmp_path / "golden.json"), "--out", str(tmp_path / "rep")])
    assert (tmp_path / "rep" / "golden_compare_real_synthetic.md").exists()


# ---------------------------------------------------------------- scripts/golden_without_source.py


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


@pytest.fixture
def kernel_output(tmp_path):
    """질의 2건, 설정 2종. s1 은 출처 문서 d1 말고도 정답 d2 가 있고, s2 는 출처 문서뿐이다."""
    out = tmp_path / "out"
    _write(
        out / "golden/synthetic/queries.jsonl",
        [
            {"qid": "s1", "text": "질의 1", "source_docid": "d1"},
            {"qid": "s2", "text": "질의 2", "source_docid": "d3"},
        ],
    )
    _write(
        out / "golden/synthetic/qrels.jsonl",
        [
            {"qid": "s1", "docid": "d1", "grade": 2},
            {"qid": "s1", "docid": "d2", "grade": 1},
            {"qid": "s1", "docid": "d9", "grade": 0},
            {"qid": "s2", "docid": "d3", "grade": 2},
            {"qid": "s2", "docid": "d8", "grade": 0},
        ],
    )
    for config in ("a", "b"):
        _write(
            out / f"eval_synth/runs/synthetic/{config}.jsonl",
            [{"qid": "s1", "docids": ["d1", "d9", "d2"]}, {"qid": "s2", "docids": ["d3"]}],
        )
    per_query = tmp_path / "per_query.jsonl"
    rows = [
        {"golden": "synthetic", "config": c, "qid": q, "latency_ms": 1.0, "mrr": 1.0}
        for c in ("a", "b")
        for q in ("s1", "s2")
    ]
    old = {"golden": "synthetic-no-source", "config": "a", "qid": "s1", "latency_ms": 0.0}
    real = {"golden": "real", "config": "a", "qid": "q1", "latency_ms": 2.0, "mrr": 0.5}
    _write(per_query, [real, *rows, {**old, "mrr": 0.125}])
    return out, per_query


def _without_source(out, per_query):
    script = Path(__file__).parents[1] / "scripts" / "golden_without_source.py"
    return subprocess.run(
        [sys.executable, str(script), str(out), str(per_query)], capture_output=True, text=True
    )


def test_without_source_replaces_old_rows(kernel_output):
    out, per_query = kernel_output
    for _ in range(2):  # 다시 돌려도 같다
        assert _without_source(out, per_query).returncode == 0
        rows = list(read_jsonl(per_query))
        assert [r["golden"] for r in rows] == ["real"] + ["synthetic"] * 4 + [
            "synthetic-no-source"
        ] * 2
        new = [r for r in rows if r["golden"] == "synthetic-no-source"]
        # 출처 문서만 정답이던 s2 는 빠지고, s1 은 d1 을 뺀 순위 [d9, d2] 에서 d2 가 2위다
        assert [(r["config"], r["qid"], r["mrr"]) for r in new] == [
            ("a", "s1", 0.5),
            ("b", "s1", 0.5),
        ]
        assert {r["latency_ms"] for r in new} == {0.0} and {r["recall@10"] for r in new} == {1.0}


@pytest.mark.parametrize("broken", ["no_files", "one_config", "cut_file", "both_empty"])
def test_without_source_keeps_old_rows_when_runs_are_incomplete(kernel_output, broken):
    out, per_query = kernel_output
    runs = out / "eval_synth/runs/synthetic"
    if broken != "cut_file":
        (runs / "a.jsonl").unlink()
    if broken in ("no_files", "both_empty"):
        (runs / "b.jsonl").unlink()
    if broken == "both_empty":  # 순위도 synthetic 행도 없고 지난 결과만 남은 파일
        _write(per_query, [r for r in read_jsonl(per_query) if r["golden"] != "synthetic"])
    if broken == "cut_file":
        _write(runs / "a.jsonl", [{"qid": "s1", "docids": ["d1", "d2"]}])
    before = per_query.read_bytes()
    res = _without_source(out, per_query)
    assert res.returncode != 0 and "순위" in res.stderr
    assert per_query.read_bytes() == before
