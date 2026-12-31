"""데이터셋 로더 · 실험 실행 · 데모 API · JS 계산기 일치.

데이터는 합성 픽스처다. app.js 를 돌리는 시험만 커밋된 web/data/results.json 을 읽는다.
"""

import csv
import hashlib
import json
import math
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import norm

from rag_eval.datasets import allganize_ko
from rag_eval.datasets.allganize_ko import CorrectnessMatrix
from rag_eval.leaderboard_experiment import run
from rag_eval.rankstab import exact_n_required, flip_probability, paired_sum_probs

ROOT = Path(__file__).parent.parent
FIX = Path(__file__).parent / "fixtures" / "allganize_synthetic" / "rag_evaluation_result.csv"


def test_load_synthetic_fixture():
    cm = allganize_ko.load(FIX)
    assert cm.systems == ["Alli (claude3.5-sonnet)", "Alli (gpt-4o)", "Cohere (command-r)"]
    assert cm.X.shape == (3, 10)
    assert cm.accuracy().tolist() == [0.9, 0.7, 0.3]
    assert cm.qids[:3] == ["finance-001", "finance-002", "public-001"]
    law = cm.subset("law")
    assert law.X.tolist() == [[1, 1], [1, 0], [0, 0]]
    assert law.qids == ["law-001", "law-002"] and law.domains == ["law"] * 2


def test_load_rejects_missing_values(tmp_path):
    rows = list(csv.reader(open(FIX, encoding="utf-8")))
    rows[3][7] = ""  # 첫 시스템 _ox 결측
    bad = tmp_path / "bad.csv"
    with open(bad, "w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows(rows)
    with pytest.raises(ValueError, match="^2행 .*O/X가 아닌 값 ''"):
        allganize_ko.load(bad)


def test_load_cleans_and_validates(tmp_path):
    def load(text, encoding="utf-8"):
        path = tmp_path / "x.csv"
        path.write_text(text, encoding=encoding)
        return allganize_ko.load(path)

    # BOM·앞뒤 공백은 걷어 내고, _ox 로 끝나는 열만 시스템으로 읽는다. 모르는 이름은 그대로 둔다
    cm = load("domain,q,새모델_ox,note\n law ,a, O ,x\nfinance,b,X,y\nlaw,c,O,z\n", "utf-8-sig")
    assert cm.systems == ["새모델"] and cm.X.tolist() == [[1.0, 0.0, 1.0]]
    assert cm.domains == ["law", "finance", "law"]
    assert cm.qids == ["law-001", "finance-001", "law-002"]
    with pytest.raises(ValueError, match="도메인 없음"):
        cm.subset("public")
    with pytest.raises(ValueError, match="알 수 없는 도메인.*sports"):
        load("domain,a_ox\nsports,O\n")
    with pytest.raises(ValueError, match="빈 CSV"):
        load("domain,a_ox\n")
    with pytest.raises(ValueError, match="0행 b_ox"):  # 열이 모자란 줄
        load("domain,a_ox,b_ox\nlaw,O\n")


def test_matrix_csv_roundtrip(tmp_path):
    cm = allganize_ko.load(FIX)
    cm.to_csv(tmp_path / "새 폴더" / "m.csv")
    again = CorrectnessMatrix.from_csv(tmp_path / "새 폴더" / "m.csv")
    assert again.systems == cm.systems and again.domains == cm.domains
    assert again.qids == cm.qids
    assert np.array_equal(again.X, cm.X)


def test_download_verifies_hash(tmp_path):
    url = FIX.resolve().as_uri()
    good = hashlib.sha256(FIX.read_bytes()).hexdigest()
    assert allganize_ko.sha256_of(FIX) == good
    path = allganize_ko.download(tmp_path / "a.csv", url=url, expected_sha256=good)
    assert allganize_ko.sha256_of(path) == good
    # 이미 있고 해시가 맞으면 다시 받지 않는다. 다르면 다시 받는다
    gone = (tmp_path / "없음.csv").as_uri()
    assert allganize_ko.download(path, url=gone, expected_sha256=good) == path
    path.write_text("깨진 파일")
    allganize_ko.download(path, url=url, expected_sha256=good)
    assert allganize_ko.sha256_of(path) == good
    new_dir = tmp_path / "새" / "폴더" / "c.csv"
    assert allganize_ko.download(new_dir, url=url, expected_sha256=good).exists()
    with pytest.raises(RuntimeError, match="SHA-256"):
        allganize_ko.download(tmp_path / "b.csv", url=url, expected_sha256="0" * 64)
    assert not (tmp_path / "b.csv").exists() and not (tmp_path / "b.part").exists()


def test_pinned_revision_constants():
    assert len(allganize_ko.REVISION) == 40 and allganize_ko.REVISION in allganize_ko.URL
    assert len(allganize_ko.DISPLAY_NAMES) == 23


def test_run_experiment_outputs(tmp_path):
    res = run(FIX, tmp_path / "reports", tmp_path / "web", n_boot=200, seed=0, log=lambda _: None)
    sub = tmp_path / "reports" / "rank_stability"
    for name in (
        "leaderboard.csv",
        "curve_overall.csv",
        "curve_domain.csv",
        "adjacent_pairs.csv",
        "approx_check.csv",
        "extrapolation_check.csv",
        "domain_best_share.csv",
        "domain_rank_corr.csv",
        "correctness_matrix.csv",
        "tau_vs_n.png",
        "held_vs_n.png",
        "pairs_n_required.png",
        "approx_check.png",
        "domain_best_share.png",
    ):
        assert (sub / name).exists(), name
    report = (tmp_path / "reports" / "REPORT.md").read_text(encoding="utf-8")
    assert allganize_ko.REVISION in report and "200회" in report
    lb = list(csv.DictReader(open(sub / "leaderboard.csv", encoding="utf-8")))
    assert [r["system"] for r in lb] == [
        "Alli (claude3.5-sonnet)",
        "Alli (gpt-4o)",
        "Cohere (command-r)",
    ]
    web = json.loads((tmp_path / "web" / "results.json").read_text(encoding="utf-8"))
    assert web["correct_bits"]["Alli (gpt-4o)"] == "1111111000"
    assert len(res["pairs"]) == 2


# ---------------------------------------------------------------- 데모 API


@pytest.fixture
def client(tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from rag_eval.demo.app import create_app

    web = tmp_path / "web"
    shutil.copytree(ROOT / "web", web, ignore=shutil.ignore_patterns("data"))
    run(FIX, tmp_path / "reports", web / "data", n_boot=100, seed=0, log=lambda _: None)
    return TestClient(create_app(web))


def test_api_endpoints(client):
    assert client.get("/api/health").json() == {"ok": True, "results": True}
    lb = client.get("/api/leaderboard").json()
    assert lb["leaderboard"][0]["system"] == "Alli (claude3.5-sonnet)"
    st = client.get("/api/stability").json()
    assert set(st) == {"meta", "overall_curve", "domain_curves", "domain_winners", "pairs"}
    assert len(st["pairs"]) == 2 and st["meta"] == lb["meta"] and st["meta"]["n_boot"] == 100
    r = client.get("/api/flip", params={"n": 3, "gap": 1 / 3, "discordance": 1.0}).json()
    assert r["p_flip"] == pytest.approx(7 / 27)
    assert (
        client.get("/api/flip", params={"n": 10, "gap": 0.3, "discordance": 0.2}).status_code == 422
    )
    # 경계: n 1~100000, 0 < gap ≤ 1, 0 < 불일치율 ≤ 1, 0 ≤ 정확도 ≤ 1
    good = {"n": 10, "gap": 0.3}
    for edge in ({"n": 1}, {"n": 100000}, {"gap": 1}, {"discordance": 1}, {"accuracy": 0.7}):
        assert client.get("/api/flip", params=good | edge).status_code == 200, edge
    for bad in (
        {"n": 0},
        {"n": 100001},
        {"gap": 0},
        {"gap": 1.01},
        {"discordance": 0},
        {"discordance": 1.01},
        {"accuracy": -0.01},
        {"accuracy": 1.01},
    ):
        body = client.get("/api/flip", params=good | bad)
        # 범위 검사는 어느 값이 틀렸는지 알려 준다
        assert body.status_code == 422 and body.json()["detail"][0]["loc"][1] in bad, bad
    assert client.get("/api/flip", params={"n": 10}).status_code == 422
    assert client.get("/api/flip", params={"gap": 0.1}).status_code == 422
    accurate = client.get("/api/flip", params=good | {"accuracy": 0.6}).json()
    want = flip_probability(10, 0.3, accuracy=0.6)
    assert accurate["p_flip"] == pytest.approx(want["p_flip"])
    # 부동소수 반올림 회귀: JS는 받는데 API가 422를 내던 입력
    ok = client.get("/api/flip", params={"n": 10, "gap": 0.1, "accuracy": 1.0})
    assert ok.status_code == 200 and ok.json()["p_reverse"] == 0.0
    assert "n_power80_normal" in ok.json()
    page = client.get("/")
    assert page.status_code == 200 and "순위 역전 확률 계산기" in page.text


def test_api_without_results(tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from rag_eval.demo.app import create_app

    (tmp_path / "web").mkdir()
    c = TestClient(create_app(tmp_path / "web"))
    assert c.get("/api/health").json()["results"] is False
    assert c.get("/api/leaderboard").status_code == 503
    # 결과가 나중에 생기면 서버를 다시 띄우지 않아도 읽는다
    run(FIX, tmp_path / "r", tmp_path / "web" / "data", n_boot=20, seed=0, log=lambda _: None)
    assert c.get("/api/health").json()["results"] is True
    assert c.get("/api/leaderboard").json()["meta"]["n_boot"] == 20


def test_api_web_dir_from_environment(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from rag_eval.demo.app import DEFAULT_WEB, _clean, create_app

    (tmp_path / "index.html").write_text("환경 변수 화면", encoding="utf-8")
    monkeypatch.setenv("RAG_EVAL_WEB_DIR", str(tmp_path))
    assert TestClient(create_app()).get("/").text == "환경 변수 화면"
    monkeypatch.delenv("RAG_EVAL_WEB_DIR")
    assert DEFAULT_WEB == ROOT / "web"
    assert "순위 역전 확률 계산기" in TestClient(create_app()).get("/").text
    # JSON 에 없는 값(무한대, NaN)은 안쪽에 있어도 null 로 바꾼다
    assert _clean({"a": [float("inf"), 1.5, {"b": float("nan")}], "c": "x"}) == {
        "a": [None, 1.5, {"b": None}],
        "c": "x",
    }


# ---------------------------------------------------------------- JS 계산기


@pytest.mark.skipif(shutil.which("node") is None, reason="node 없음")
@pytest.mark.parametrize(
    "n,gap,disc,acc",
    [
        (3, 1 / 3, 1.0, None),
        (2, 1 / 3, 1.0, None),
        (300, 0.01, 0.05, None),
        (50, 0.2, None, 0.8),
        (120, 0.05, None, None),
    ],
)
def test_js_calculator_matches_python(n, gap, disc, acc):
    js = (
        "const F=require(process.argv[1]);"
        "const a=process.argv.slice(2).map(v=>v==='null'?null:Number(v));"
        "console.log(JSON.stringify(F.flipProbability(...a)));"
    )
    args = [
        str(n),
        str(gap),
        "null" if disc is None else str(disc),
        "null" if acc is None else str(acc),
    ]
    out = subprocess.run(
        ["node", "-e", js, str(ROOT / "web" / "flip.js"), *args],
        capture_output=True,
        text=True,
        check=True,
    )
    got = json.loads(out.stdout)
    want = flip_probability(n, gap, discordance=disc, accuracy=acc)
    assert got["pFlip"] == pytest.approx(want["p_flip"], abs=1e-9)
    assert got["pReverse"] == pytest.approx(want["p_reverse"], abs=1e-9)
    assert got["pTie"] == pytest.approx(want["p_tie"], abs=1e-9)
    assert got["n95Exact"] == want["n_95_exact"]
    assert got["pFlipNormal"] == pytest.approx(want["p_flip_normal"], abs=1e-6)
    assert got["nPower80Normal"] == pytest.approx(want["n_power80_normal"], rel=1e-9)


def _node(js: str, *args: str) -> str:
    out = subprocess.run(
        ["node", "-e", js, str(ROOT / "web" / "flip.js"), *args],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    return out.stdout


def _outcome(func, *args, **kwargs):
    try:
        return func(*args, **kwargs)
    except ValueError:
        return "입력 오류"


@pytest.mark.skipif(shutil.which("node") is None, reason="node 없음")
def test_js_matches_python_on_a_grid():
    """입력 검사, 가정한 불일치율, 확률, 필요한 질문 수까지 파이썬과 같다."""
    eps = 1e-13  # 허용 오차(1e-12) 안의 반올림
    cases = [
        (n, gap, disc, acc)
        for n in (1, 2, 7, 40)
        for gap in (0.05, 0.1, 0.5, 1.0)
        for disc, acc in [
            *((d, None) for d in (0.05, gap, gap - eps, gap - 1e-6, 0.6, 1.0, 1 + eps, 1 + 1e-6)),
            *((None, a) for a in (None, 0.0, 0.1, 0.5, 0.95, 1.0)),
        ]
    ]
    # 정규 근사 n95 가 5,000 이하면 정확해를 찾고(4,798), 넘으면 건너뛴다(5,278)
    cases += [(9, 0.02, 0.5, None), (9, 0.02, 0.55, None)]
    cases += [(0, 0.1, None, None), (-3, 0.1, None, None), (2.5, 0.1, None, None)]
    cases += [(9, 0.0, None, None), (9, -0.1, None, None), (9, 1.1, 1.0, None), (9, 1.1, None, 1.0)]
    probs = [(n, p, m) for n in (0, 1, 2, 9, 60) for p in (0, 0.2, 0.5) for m in (0, 0.3, 0.5)]
    needs = [
        (p, m, 0.975, top)
        for p, m in (
            (0.3, 0.1),
            (0.6, 0.2),
            (0.9, 0.05),
            (1.0, 0.0),
            (0.1, 0.1),
            (0.1, 0.2),
            (0.3, 0),
        )
        for top in (4, 9, 10, 20, 47, 48, 49, 50, 51, 52, 400)
    ]
    js = (
        "const F=require(process.argv[1]);const [a,b,c]=JSON.parse(process.argv[2]);"
        "const t=f=>v=>{try{return f(...v)}catch(e){return '입력 오류'}};"
        "console.log(JSON.stringify([a.map(t(F.flipProbability)),b.map(t(F.pairedSumProbs)),"
        "c.map(t(F.exactNRequired)),[-9,-1.5,0,0.3,1.5,9].map(F.normCdf)]));"
    )
    flips, sums, ns, cdf = json.loads(_node(js, json.dumps([cases, probs, needs])))
    names = {
        "pReverse": "p_reverse",
        "pTie": "p_tie",
        "pFlip": "p_flip",
        "discordance": "discordance",
        "n95Normal": "n_95_normal",
        "nPower80Normal": "n_power80_normal",
        "discordanceAssumedIndependent": "discordance_assumed_independent",
    }
    errors = 0
    for (n, gap, disc, acc), got in zip(cases, flips, strict=True):
        case = (n, gap, disc, acc)
        want = (
            _outcome(flip_probability, n, gap, discordance=disc, accuracy=acc)
            if n == int(n)
            else "입력 오류"
        )
        if want == "입력 오류" or got == "입력 오류":
            errors += 1
            assert got == want, case
            continue
        for a, b in names.items():
            assert got[a] == pytest.approx(want[b], abs=1e-9, rel=1e-9), (case, a)
        assert got["pHold"] == pytest.approx(1 - want["p_reverse"] - want["p_tie"], abs=1e-9), case
        assert got["n95ExactSkipped"] is (want["n_95_normal"] > 5000), case
        assert got["n95Exact"] == (None if got["n95ExactSkipped"] else want["n_95_exact"]), case
        assert got["pFlipNormal"] == pytest.approx(want["p_flip_normal"], abs=1e-6), case
    assert 50 < errors < len(cases) - 50
    assert cdf == pytest.approx(norm.cdf([-9, -1.5, 0, 0.3, 1.5, 9]).tolist(), abs=1e-6)
    for args, got in zip(probs, sums, strict=True):
        assert got == pytest.approx(paired_sum_probs(*args), abs=1e-9), args
    for args, got in zip(needs, ns, strict=True):
        assert got == exact_n_required(*args), args


@pytest.mark.skipif(shutil.which("node") is None, reason="node 없음")
def test_js_worst_case_is_fast():
    # 예전에는 gap 1%p·불일치율 50%에서 정확해 n95 탐색이 약 12초 걸렸다
    js = (
        "const F=require(process.argv[1]);const t=Date.now();"
        "const r=F.flipProbability(20000,0.01,0.5,null);"
        "console.log(JSON.stringify({ms:Date.now()-t,skip:r.n95ExactSkipped,n95:r.n95Exact,"
        "p:r.pFlip}));"
    )
    got = json.loads(_node(js))
    assert got["ms"] < 2000
    assert got["skip"] is True and got["n95"] is None
    want = flip_probability(20000, 0.01, discordance=0.5)
    assert got["p"] == pytest.approx(want["p_flip"], abs=1e-9)


@pytest.mark.skipif(shutil.which("node") is None, reason="node 없음")
def test_js_and_python_accept_float_rounding_case():
    js = (
        "const F=require(process.argv[1]);"
        "console.log(JSON.stringify(F.flipProbability(10,0.1,null,1.0)));"
    )
    got = json.loads(_node(js))
    want = flip_probability(10, 0.1, accuracy=1.0)
    assert got["pFlip"] == pytest.approx(want["p_flip"], abs=1e-12)


# app.js 를 가짜 document·fetch 로 돌린다. /api/flip 응답은 시험이 정한 순서로 돌려준다.
APP_HARNESS = """
const fs = require("fs"), path = require("path"), web = path.dirname(process.argv[1]);
globalThis.Flip = require(process.argv[1]);
const els = {}, pending = [];
globalThis.document = { getElementById: (id) => (els[id] ??= {
  value: "", innerHTML: "", textContent: "", on: {}, addEventListener(t, f) { this.on[t] = f; },
}) };
document.getElementById("scope").value = "overall"; // 실제 select 는 첫 항목이 골라져 있다
const reply = (body) => ({ ok: true, json: async () => body });
globalThis.fetch = (url) => {
  if (url === "data/results.json") {
    return Promise.resolve(reply(JSON.parse(fs.readFileSync(path.join(web, url), "utf8"))));
  }
  if (url === "api/health") return Promise.resolve(reply({}));
  return new Promise((resolve, reject) => pending.push({
    n: new URL(url, "http://x").searchParams.get("n"),
    query: Object.fromEntries(new URL(url, "http://x").searchParams),
    resolve, reject,
  }));
};
const until = async (ok) => {
  for (let i = 0; i < 200 && !ok(); i++) await new Promise((r) => setTimeout(r, 10));
  if (!ok()) throw new Error("시간 초과: " + els.meta.textContent);
};
const settle = () => new Promise((r) => setTimeout(r, 20));
const type = (n) => { els.n.value = n; els.n.on.input(); };
const answer = (i) => pending[i].resolve(reply({ p_flip: 0.5, n_95_exact: `요청${pending[i].n}` }));
const out = () => document.getElementById("calc-out").innerHTML;
require(path.join(web, "app.js"));
(async () => {
  await until(() => pending.length === 1);
  %s
})().catch((e) => { console.error(e); process.exit(1); });
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node 없음")
def test_js_late_response_does_not_overwrite_newer_result():
    js = APP_HARNESS % (
        'type("2000"); await until(() => pending.length === 2);'
        "answer(1); await settle(); const fresh = out(); answer(0); await settle();"
        "console.log(JSON.stringify({ fresh, last: out() }));"
    )
    got = json.loads(_node(js))
    assert "요청2000" in got["fresh"]
    assert got["last"] == got["fresh"]


@pytest.mark.skipif(shutil.which("node") is None, reason="node 없음")
def test_js_late_response_does_not_hide_input_error():
    js = APP_HARNESS % (
        'type("0"); await until(() => out().includes("err")); answer(0); await settle();'
        "console.log(JSON.stringify(out()));"
    )
    assert "n은 1 이상의 정수" in json.loads(_node(js))


@pytest.mark.skipif(shutil.which("node") is None, reason="node 없음")
def test_js_question_count_is_not_truncated():
    """3e2는 300이고 3이 아니다. 300.9는 300으로 자르지 않고 오류로 알린다."""
    js = APP_HARNESS % (
        'type("3e2"); await until(() => pending.length === 2); const sent = pending[1].n;'
        'type("300.9"); await until(() => out().includes("err") || pending.length > 2);'
        "console.log(JSON.stringify({ sent, out: out() }));"
    )
    got = json.loads(_node(js))
    assert got["sent"] == "300"
    assert "정수" in got["out"]


@pytest.mark.skipif(shutil.which("node") is None, reason="node 없음")
def test_js_shows_server_failure():
    js = APP_HARNESS % (
        'pending[0].reject(new Error("끊김")); await until(() => out() !== "");'
        "console.log(JSON.stringify(out()));"
    )
    got = json.loads(_node(js))
    assert "서버 /api/flip" in got and "오류" in got


# 두 시스템을 골라 계산이 끝난 화면과 서버에 보낸 값을 돌려준다
PICK = """
const pick = async (a, b) => {
  const k = pending.length;
  els.sysA.value = a; els.sysB.value = b; els.sysB.on.change();
  await until(() => pending.length > k);
  return shown(k);
};
const edit = async (id, v) => {
  const k = pending.length;
  els[id].value = v; els[id].on.input();
  await until(() => pending.length > k);
  return shown(k);
};
const shown = async (k) => {
  answer(k); await settle();
  return { sent: pending[k].query, gap: els.gap.value, disc: els.disc.value, out: out() };
};
"""


def _stat(html: str, label: str) -> str:
    """결과 칸 하나의 값과 설명."""
    found = re.search(f'<div class="k">{label}</div><div class="v">(.*?)</div></div>', html)
    return found[1].replace('</div><div class="s">', " | ")


@pytest.mark.skipif(shutil.which("node") is None, reason="node 없음")
def test_js_picked_pair_matches_leaderboard():
    """두 시스템을 고르면 반올림한 표시값이 아니라 원래 값으로 계산해 리더보드와 같다."""
    pairs = json.loads((ROOT / "web/data/results.json").read_text(encoding="utf-8"))["pairs"]
    js = APP_HARNESS % (
        PICK + "const got = []; const pairs = JSON.parse(process.argv[2]);"
        "for (const p of pairs) got.push(await pick(p.upper, p.lower));"
        "const board = els.leaderboard.innerHTML.match(/[^>]+(?=문항<)/g);"
        "console.log(JSON.stringify({ got, board }));"
    )
    res = json.loads(_node(js, json.dumps(pairs)))
    assert len(res["got"]) == len(res["board"]) == len(pairs) == 22
    exact = 0
    for p, got, board in zip(pairs, res["got"], res["board"], strict=True):
        name = f"{p['upper']} / {p['lower']}"
        assert (got["gap"], got["disc"]) == (
            f"{100 * p['gap']:.2f}",
            f"{100 * p['discordance']:.2f}",
        ), name
        gap, disc = float(got["sent"]["gap"]), float(got["sent"]["discordance"])
        assert (gap, disc) == pytest.approx((p["gap"], p["discordance"]), abs=1e-12), name
        # 서버가 돌려줄 정확해. 화면이 정확해를 건너뛰는 쌍도 리더보드와 같아야 한다
        assert flip_probability(300, gap, discordance=disc)["n_95_exact"] == p["n_exact"], name
        n50 = _stat(got["out"], "95%로 가르는 n · 검정력 약 50%")
        normal = f"{math.ceil(p['n_normal']):,}"
        if p["n_normal"] > 5000:
            assert n50.startswith(f"{normal} | 근사값"), name
        else:
            exact += 1
            assert n50 == f"{board} | 정확해 · 정규 근사 {normal}", name
            assert board == f"{p['n_exact']:,}", name
        n80 = _stat(got["out"], "95%로 가르는 n · 검정력 80%")
        assert n80.startswith(f"{math.ceil(p['n_power80_normal']):,} | "), name
    assert exact == 13


@pytest.mark.skipif(shutil.which("node") is None, reason="node 없음")
def test_js_edited_box_replaces_picked_value():
    """칸을 고치면 적은 값으로, 고치지 않은 칸은 고른 쌍의 원래 값으로 계산한다."""
    js = APP_HARNESS % (
        PICK + 'const got = [await pick("Upstage (solar)", "Langchain (gpt-4-turbo)")];'
        'for (const [id, v] of [["n", "50"], ["gap", "3"], ["disc", "20.5"], ["gap", "2.33"],'
        '["disc", ""]]) got.push(await edit(id, v));'
        "console.log(JSON.stringify(got.map((g) => g.sent)));"
    )
    picked, n, gap, disc, back, empty = json.loads(_node(js))
    raw_gap, raw_disc = 7 / 300, float(picked["discordance"])
    assert float(picked["gap"]) == pytest.approx(raw_gap, abs=1e-12)
    assert n == {**picked, "n": "50"}
    assert (float(gap["gap"]), float(gap["discordance"])) == (0.03, raw_disc)
    assert (float(disc["gap"]), float(disc["discordance"])) == (0.03, 0.205)
    # 같은 칸 값이면 결과도 같다: 처음 표시값을 다시 적으면 고른 쌍의 값으로 돌아간다
    assert float(back["gap"]) == pytest.approx(raw_gap, abs=1e-12)
    assert "discordance" not in empty


@pytest.mark.skipif(shutil.which("node") is None, reason="node 없음")
def test_js_picked_order_does_not_matter():
    """정확도가 낮은 시스템을 먼저 골라도 차이는 양수이고 결과가 같다."""
    js = APP_HARNESS % (
        PICK + 'const a = "Upstage (solar)", b = "Langchain (gpt-4-turbo)";'
        "console.log(JSON.stringify([await pick(a, b), await pick(b, a)]));"
    )
    upper_first, lower_first = json.loads(_node(js))
    assert lower_first["gap"] == "2.33"
    assert lower_first == upper_first
