"""검색 구성 요소: BM25·RRF·리랭크 손계산, 가짜 임베딩으로 색인 → 매트릭스 실행까지 연결 검증."""

import json
import math
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from rag_eval import GoldenSet
from rag_eval.cli import main as cli_main
from rag_eval.matrix import run_matrix
from rag_eval.retrieval import (
    BM25Index,
    HybridRetriever,
    MatrixConfig,
    RerankRetriever,
    RetrievalStack,
    build_indexes,
    rrf,
    whitespace_tokenizer,
)
from rag_eval.retrieval.dense import DenseIndex
from rag_eval.retrieval.fusion import CrossEncoderScorer
from rag_eval.retrieval.lexical import KiwiTokenizer, idf_value

ROOT = Path(__file__).parent.parent


def test_bm25_hand_computed():
    # 문서 3개, 평균 길이 (2+3+1)/3 = 2
    docs = [["a", "b"], ["a", "a", "c"], ["c"]]
    idx = BM25Index(k1=1.2, b=0.75).fit(["d0", "d1", "d2"], docs)
    s = idx.scores(["a"])
    idf_a = math.log1p((3 - 2 + 0.5) / (2 + 0.5))  # df(a)=2
    # d0: tf=1, dl=2 → 1·2.2 / (1 + 1.2·(0.25 + 0.75·1))
    assert s[0] == pytest.approx(idf_a * 2.2 / (1 + 1.2))
    # d1: tf=2, dl=3 → 2·2.2 / (2 + 1.2·(0.25 + 0.75·1.5))
    assert s[1] == pytest.approx(idf_a * 4.4 / (2 + 1.2 * 1.375))
    assert s[2] == 0.0
    assert idf_value(3, 2) == pytest.approx(idf_a)
    # 질의 중복 토큰은 한 번만, 없는 토큰은 무시
    assert np.allclose(idx.scores(["a", "a", "zzz"]), s)
    # d1: 4.4/3.65 > d0: 2.2/2.2 → d1이 1위, 점수 0인 d2는 빠짐
    assert idx.top_k(["a"], 5) == [("d1", s[1]), ("d0", s[0])]
    assert idx.top_k(["a"], 1) == [("d1", s[1])]
    # 토큰이 둘이면 더한다. 기본값은 k1=1.2, b=0.75
    assert np.allclose(idx.scores(["a", "c"]), s + idx.scores(["c"]))
    default = BM25Index().fit(["d0", "d1", "d2"], docs)
    assert np.array_equal(default.scores(["a"]), s)


def test_bm25_empty_inputs():
    idx = BM25Index().fit(["x", "y"], [["가"], []])
    assert idx.scores(["없음"]).tolist() == [0.0, 0.0] and idx.top_k(["없음"], 5) == []
    assert BM25Index().fit(["x"], [[]]).scores(["가"]).tolist() == [0.0]
    assert BM25Index().fit([], []).top_k(["가"], 5) == []
    with pytest.raises(ValueError, match="길이가 다릅니다"):
        BM25Index().fit(["x"], [["가"], ["나"]])


def test_top_k_matches_full_sort():
    """일부만 뽑아 정렬해도 전체를 정렬한 앞부분과 같다."""
    rng = np.random.default_rng(0)
    ids = [f"d{i}" for i in range(40)]
    docs = [list(rng.choice(list("abcdef"), size=rng.integers(1, 9))) for _ in ids]
    bm25 = BM25Index().fit(ids, docs)
    s = bm25.scores(["a", "c"])
    vectors = rng.random((40, 8))
    dense, q = DenseIndex(ids, vectors), rng.random(8)
    for k in (1, 7, 39, 40, 50):
        want = sorted((v for v in s if v > 0), reverse=True)[:k]
        got = bm25.top_k(["a", "c"], k)
        assert [v for _, v in got] == want and all(v == s[int(d[1:])] for d, v in got)
        got = dense.top_k(q, k)
        order = np.argsort(-(vectors @ q))[:k]
        assert [d for d, _ in got] == [ids[i] for i in order]
        assert [v for _, v in got] == pytest.approx((vectors @ q)[order].tolist(), abs=1e-5)


def test_bm25_save_load(tmp_path):
    idx = BM25Index().fit(["x", "y"], [["가", "나"], ["나"]])
    idx.save(tmp_path / "bm.pkl")
    again = BM25Index.load(tmp_path / "bm.pkl")
    assert np.allclose(again.scores(["가"]), idx.scores(["가"]))


def test_rrf_hand_computed():
    fused = dict(rrf([["a", "b", "c"], ["b", "d"]], k=60))
    assert fused["a"] == pytest.approx(1 / 61)
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused["d"] == pytest.approx(1 / 62)
    assert rrf([["a", "b", "c"], ["b", "d"]], k=60)[0][0] == "b"
    assert rrf([["a", "b", "c"], ["b", "d"]]) == rrf([["a", "b", "c"], ["b", "d"]], k=60)
    assert [d for d, _ in rrf([["z"], ["y"], ["x"]])] == ["x", "y", "z"]  # 동점은 이름순


class ListRetriever:
    def __init__(self, docs):
        self.docs = docs
        self.asked = []

    def search(self, query, k):
        self.asked.append(k)
        return [(d, 1.0 / (i + 1)) for i, d in enumerate(self.docs[:k])]


class LengthScorer:
    """텍스트 길이를 점수로 쓰는 가짜 크로스인코더."""

    def score(self, query, texts):
        return [float(len(t)) for t in texts]


def test_hybrid_and_rerank():
    h = HybridRetriever([ListRetriever(["a", "b", "c"]), ListRetriever(["b", "d"])], rrf_k=60)
    assert [d for d, _ in h.search("q", 2)] == ["b", "a"]
    texts = {"a": "x", "b": "xxx", "c": "xx", "d": "xxxx"}
    rr = RerankRetriever(ListRetriever(["a", "b", "c", "d"]), LengthScorer(), texts, candidates=3)
    out = rr.search("q", 4)
    # 상위 3건만 길이순 재정렬, d는 뒤에 남는다
    assert [d for d, _ in out] == ["b", "c", "a", "d"]
    assert out[3][1] < out[2][1]


def test_hybrid_and_rerank_depths():
    docs = [f"d{i}" for i in range(200)]
    base = ListRetriever(docs)
    # 결합은 k 보다 깊게 100위까지 받아서 한다. k 가 더 크면 k 까지
    h = HybridRetriever([base])
    assert len(h.search("q", 10)) == 10 and len(h.search("q", 150)) == 150
    assert base.asked == [100, 150]
    assert h.search("q", 1)[0][1] == pytest.approx(1 / 61)
    base.asked.clear()
    texts = {d: "x" * (i % 60) for i, d in enumerate(docs)}
    rr = RerankRetriever(base, LengthScorer(), texts)
    out = rr.search("q", 60)
    assert base.asked == [50 + 10] and len(out) == 60
    # 상위 50건은 점수순, 51위부터는 기반 순서 그대로이고 점수는 계속 낮아진다
    assert [d for d, _ in out] == docs[:50][::-1] + docs[50:60]
    assert [v for _, v in out[50:]] == [-1.0 - i for i in range(1, 11)]
    assert [d for d, _ in rr.search("q", 3)] == ["d49", "d48", "d47"] and base.asked == [60, 50]
    assert RerankRetriever(ListRetriever([]), LengthScorer(), {}).search("q", 5) == []


class HashEmbedder:
    """글자 bag-of-chars 가짜 임베딩 (dim 64, L2 정규화). 실행 간 결정적."""

    def __init__(self, name: str = "stub"):
        self.name = name

    def encode(self, texts, batch_size=32):
        out = np.zeros((len(texts), 64), dtype=np.float32)
        for i, t in enumerate(texts):
            for ch in t.replace(" ", ""):
                out[i, ord(ch) % 64] += 1
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


def test_dense_index_top_k():
    idx = DenseIndex(["a", "b", "c"], np.eye(3, dtype=np.float32))
    assert [d for d, _ in idx.top_k(np.array([0.1, 0.9, 0.0]), 2)] == ["b", "a"]
    assert idx.top_k(np.array([[0.1, 0.9, 0.0]]), 1)[0][0] == "b"  # (1, d) 모양도 받는다
    with pytest.raises(ValueError, match="벡터 수"):
        DenseIndex(["a", "b"], np.eye(3, dtype=np.float32))


def test_stack_end_to_end(tmp_path):
    cfg = MatrixConfig.from_dict(
        {
            "configs": [
                {"name": "bm25", "lexical": True},
                {"name": "dense", "dense": "stub"},
                {"name": "hybrid-rerank", "dense": "stub", "lexical": True, "rerank": "rr"},
            ],
            "models": {"stub": "stub-model", "rr": "stub-reranker"},
            "ks": [1, 2],
            "depth": 3,
            "rerank_candidates": 2,
            "answer_config": "hybrid-rerank",
        }
    )
    assert cfg.extra == {"answer_config": "hybrid-rerank"}
    docs = {
        "c1": "주민등록 등본 발급 온라인",
        "c2": "자동차 등록 이전 서류",
        "c3": "세금 신고 기한 연장",
    }
    build_indexes(
        cfg,
        tmp_path,
        list(docs),
        list(docs.values()),
        embedder_factory=HashEmbedder,
        tokenizer=whitespace_tokenizer,
        log=lambda _: None,
    )
    assert (tmp_path / "dense__stub.npy").exists() and (tmp_path / "bm25.pkl").exists()
    built = []

    def embedder_factory(name):
        built.append(name)
        return HashEmbedder(name)

    stack = RetrievalStack(
        cfg,
        tmp_path,
        docs,
        embedder_factory=embedder_factory,
        scorer_factory=lambda _: LengthScorer(),
        tokenizer=whitespace_tokenizer,
    )
    gs = GoldenSet(
        name="real",
        queries={"q1": "등본 발급", "q2": "세금 신고"},
        qrels={"q1": {"c1": 2}, "q2": {"c3": 1}},
    )
    rows = run_matrix(stack.factories(), [gs], ks=cfg.ks, depth=cfg.depth, log=lambda _: None)
    by = {(r["config"], r["qid"]): r for r in rows}
    assert by[("bm25", "q1")]["hit@1"] == 1.0
    assert by[("bm25", "q2")]["hit@1"] == 1.0
    assert len(rows) == 6
    # 같은 임베딩 모델은 설정 두 개가 써도 한 번만 적재
    assert built == ["stub-model"]


def test_index_is_rebuilt_when_docs_or_model_change(tmp_path):
    built = []

    class CountingEmbedder(HashEmbedder):
        def encode(self, texts, batch_size=32):
            built.append(self.name)
            return super().encode(texts, batch_size)

    logged = []

    def index(docs, model="m1", **others):
        models = {"stub": model, **others}
        cfg = MatrixConfig(configs=[{"name": "dense", "dense": "stub"}], models=models)
        logged.clear()
        build_indexes(
            cfg,
            tmp_path,
            list(docs),
            list(docs.values()),
            embedder_factory=CountingEmbedder,
            log=logged.append,
        )
        assert not (tmp_path / "bm25.pkl").exists()  # 어휘 검색을 안 쓰면 만들지 않는다
        return np.load(tmp_path / "dense__stub.npy")

    first = index({"c1": "등본 발급", "c2": "세금 신고"})
    assert np.array_equal(index({"c1": "등본 발급", "c2": "세금 신고"}), first)
    index({"c1": "등본 발급", "c2": "세금 신고"}, unused="m9")
    assert built == ["m1"]  # 그대로면 다시 만들지 않는다. 안 쓰는 모델이 늘어도 같다
    assert len(logged) == 1 and "기존 색인 사용" in logged[0]

    changed = {"c1": "등본 발급", "c3": "차량 이전"}
    assert not np.array_equal(index(changed), first)  # 건수는 같고 문서가 다름
    assert len(logged) == 2 and "다시 만듦" in logged[0] and "임베딩" in logged[1]
    index({"c1": "등본 발급", "c3": "차량 말소"})  # id는 같고 본문이 다름
    index(changed, model="m2")
    assert built == ["m1", "m1", "m1", "m2"]

    (tmp_path / "dense__stub.sha256").unlink()  # 해시 없이 남은 예전 색인
    index(changed, model="m2")
    assert built == ["m1", "m1", "m1", "m2", "m2"]


def test_interrupted_rebuild_leaves_no_stale_index(tmp_path):
    cfg = MatrixConfig(
        configs=[{"name": "a", "dense": "a", "lexical": True}, {"name": "b", "dense": "b"}],
        models={"a": "model-a", "b": "model-b"},
    )

    class Broken(HashEmbedder):
        def encode(self, texts, batch_size=32):
            raise RuntimeError("중단")

    def index(docid, factory):
        build_indexes(
            cfg,
            tmp_path,
            [docid],
            [docid],
            embedder_factory=factory,
            tokenizer=whitespace_tokenizer,
            log=lambda _: None,
        )

    index("c1", HashEmbedder)
    assert (tmp_path / "bm25.pkl").exists()
    with pytest.raises(RuntimeError):
        index("c2", Broken)
    # 첫 모델에서 멈춰도 아직 다시 만들지 않은 두 번째 모델의 옛 벡터와 옛 BM25 까지 남지 않는다
    assert json.loads((tmp_path / "docids.json").read_text(encoding="utf-8")) == ["c2"]
    assert [p.name for p in tmp_path.iterdir()] == ["docids.json"]


def test_matrix_config_validation():
    with pytest.raises(ValueError, match="모델 별칭"):
        MatrixConfig.from_dict({"models": {}, "configs": [{"name": "x", "dense": "nope"}]})
    bm25 = {"name": "x", "lexical": True}
    with pytest.raises(ValueError, match="별칭 rr"):
        MatrixConfig.from_dict({"models": {}, "configs": [{**bm25, "rerank": "rr"}]})
    with pytest.raises(ValueError, match="하나는 있어야"):
        MatrixConfig.from_dict({"models": {"m": "m"}, "configs": [{"name": "x", "rerank": "m"}]})
    with pytest.raises(ValueError, match="baseline"):
        MatrixConfig.from_dict({"models": {}, "configs": [bm25], "baseline": "y"})
    with pytest.raises(ValueError, match="중복"):
        MatrixConfig.from_dict({"models": {}, "configs": [{"name": "x", "lexical": True}] * 2})
    with pytest.raises(ValueError, match="lexical_backend"):
        MatrixConfig.from_dict(
            {"models": {}, "configs": [{"name": "x", "lexical": True}], "lexical_backend": "es"}
        )


def test_matrix_config_defaults():
    cfg = MatrixConfig.from_dict({"models": {}, "configs": [{"name": "x", "lexical": True}]})
    assert (cfg.ks, cfg.depth, cfg.rrf_k, cfg.rerank_candidates) == ([1, 5, 10, 20], 100, 60, 50)
    assert cfg.lexical_backend == "kiwi_bm25" and cfg.baseline is None and cfg.extra == {}
    assert cfg.uses_lexical() and cfg.dense_aliases() == [] and cfg.names() == ["x"]


def test_stack_builds_each_config_from_its_spec(tmp_path, monkeypatch):
    """설정값(결합 k·깊이, 리랭크 건수)이 검색기에 그대로 전달되고, 모델은 한 번만 만든다."""
    cfg = MatrixConfig(
        configs=[
            {"name": "l", "lexical": True},
            {"name": "d", "dense": "e"},
            {"name": "h", "dense": "e", "lexical": True},
            {"name": "r1", "lexical": True, "rerank": "s"},
            {"name": "r2", "dense": "e", "rerank": "s"},
        ],
        models={"e": "embed-model", "s": "score-model"},
        rrf_k=7,
        depth=9,
        rerank_candidates=2,
    )
    # 토큰화기를 넘겼으면 기본 토큰화기는 만들지 않는다
    monkeypatch.setattr("rag_eval.retrieval.stack.KiwiTokenizer", lambda: pytest.fail("Kiwi"))
    docs, logged, made = {"c1": "가 나", "c2": "다 라"}, [], []
    args = (cfg, tmp_path / "a" / "b", list(docs), list(docs.values()))
    kwargs = {"embedder_factory": HashEmbedder, "tokenizer": whitespace_tokenizer}
    build_indexes(*args, **kwargs, log=logged.append)
    assert logged == ["[index] e: 2건 임베딩 (embed-model)", "[index] BM25 2건"]
    logged.clear()
    build_indexes(*args, **kwargs, log=logged.append)
    assert "기존 색인 사용" in logged[0] and len(logged) == 2
    with pytest.raises(ValueError, match="길이가 다릅니다"):
        build_indexes(cfg, tmp_path, ["c1"], ["가", "나"], **kwargs)

    def scorer_factory(name):
        made.append(name)
        return LengthScorer()

    stack = RetrievalStack(
        cfg,
        tmp_path / "a" / "b",
        docs,
        embedder_factory=HashEmbedder,
        scorer_factory=scorer_factory,
        tokenizer=whitespace_tokenizer,
    )
    built = {name: make() for name, make in stack.factories().items()}
    assert stack.tokenizer() is whitespace_tokenizer
    assert built["l"] is stack.lexical() and built["d"] is stack.dense("e")
    hybrid = built["h"]
    assert (hybrid.rrf_k, hybrid.depth) == (7, 9)
    assert hybrid.retrievers == [stack.lexical(), stack.dense("e")]
    for name, base in (("r1", "l"), ("r2", "d")):
        assert built[name].base is built[base] and built[name].candidates == 2
        assert built[name].doc_texts is docs
    assert made == ["score-model"] and stack.docids == ["c1", "c2"]


def test_stack_default_models(tmp_path, monkeypatch):
    """따로 넘기지 않으면 설정의 모델 이름·장치로 만들고, 만든 것과 읽은 것은 다시 쓴다."""
    from rag_eval.retrieval import opensearch, stack

    calls = []

    def fake(kind, result):
        return lambda *args: calls.append((kind, *args)) or result(*args)

    monkeypatch.setattr(
        stack, "SentenceTransformerEmbedder", fake("embed", lambda name, device: HashEmbedder(name))
    )
    monkeypatch.setattr(
        stack, "CrossEncoderScorer", fake("score", lambda name, device: LengthScorer())
    )
    monkeypatch.setattr(stack, "KiwiTokenizer", fake("kiwi", lambda: whitespace_tokenizer))
    monkeypatch.setattr(opensearch, "OpenSearchRetriever", fake("os", lambda url, index: object()))
    configs = [
        {"name": "h", "dense": "e", "lexical": True, "rerank": "s"},
        {"name": "d", "dense": "e"},
    ]
    cfg = MatrixConfig(configs=configs, models={"e": "embed-model", "s": "score-model"})
    build_indexes(cfg, tmp_path, ["c1", "c2"], ["가 나", "다 라"], device="cpu", log=lambda _: None)
    assert calls == [("embed", "embed-model", "cpu"), ("kiwi",)]
    calls.clear()
    st = RetrievalStack(cfg, tmp_path, {"c1": "가 나", "c2": "다 라"}, device="mps")
    for make in [*st.factories().values(), *st.factories().values()]:
        assert len(make().search("가 나", 2)) == 2
    assert calls == [("kiwi",), ("embed", "embed-model", "mps"), ("score", "score-model", "mps")]
    assert st.embedder("e") is st.embedder("e") and st.docids is st.docids
    assert st.tokenizer() is whitespace_tokenizer and st.lexical() is st.lexical()
    calls.clear()
    indexed, logged = [], []

    def index_docs(url, index, docs):
        indexed.append((url, index, list(docs)))
        return 2

    monkeypatch.setattr(opensearch, "build_index", index_docs)
    cfg.lexical_backend = "opensearch"
    build_indexes(cfg, tmp_path, ["c1", "c2"], ["가 나", "다 라"], log=logged.append)
    where = (cfg.opensearch_url, cfg.opensearch_index)
    assert indexed == [(*where, [("c1", "가 나"), ("c2", "다 라")])]
    assert logged[-1] == "[index] OpenSearch 2건" and not (tmp_path / "bm25.pkl").exists()
    assert calls == []
    RetrievalStack(cfg, tmp_path, {}).lexical()
    assert calls == [("os", cfg.opensearch_url, cfg.opensearch_index)]


def test_cross_encoder_scorer(monkeypatch):
    asked = []

    class Model:
        def __init__(self, name, device, max_length):
            asked.append((name, device, max_length))

        def predict(self, pairs, batch_size):
            asked.append(pairs)
            return np.array([len(t) for _, t in pairs], dtype=np.float32)

    module = types.ModuleType("sentence_transformers")
    module.CrossEncoder = Model
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    scorer = CrossEncoderScorer("m", "cpu")
    assert scorer.score("질의", []) == [] and asked == [("m", "cpu", 512)]
    assert scorer.score("질의", ["가", "나다"]) == [1.0, 2.0]
    assert asked[1] == [("질의", "가"), ("질의", "나다")]


def test_example_config_loads():
    cfg = MatrixConfig.load(ROOT / "configs" / "matrix.example.yaml")
    assert cfg.baseline in cfg.names()
    assert cfg.dense_aliases() == ["bge-m3", "kure"]


def test_tokenizers_lowercase_latin(monkeypatch):
    assert whitespace_tokenizer("PDF  파일\n열기") == ["pdf", "파일", "열기"]

    class Kiwi:  # 형태소 분석 결과만 흉내 낸다
        def tokenize(self, text):
            tags = ("SL", "NNG", "JKO", "VV-R", "SF")
            forms = zip(text.split(), tags, strict=True)
            return [types.SimpleNamespace(form=f, tag=t) for f, t in forms]

    monkeypatch.setitem(sys.modules, "kiwipiepy", types.SimpleNamespace(Kiwi=Kiwi))
    # 소문자로 바꾸는 것은 외국어(SL)뿐이고, 조사와 기호는 뺀다. 불규칙 어간은 남긴다
    assert KiwiTokenizer()("PDF K팝 을 굽 .") == ["pdf", "K팝", "굽"]


def test_kiwi_tokenizer():
    pytest.importorskip("kiwipiepy")
    toks = KiwiTokenizer()("주민등록등본을 인터넷으로 발급받으려면")
    assert "인터넷" in toks and "발급" in toks
    assert "을" not in toks and "으로" not in toks


def test_cli_stability_and_report(tmp_path):
    # 설정 a는 질의 3건 중 2건에서 b를 이긴다 (합성 값)
    rows = [
        {"golden": "real", "config": c, "qid": f"q{i}", "ndcg@10": v}
        for c, vals in {"a": [1.0, 1.0, 0.0], "b": [0.0, 0.0, 1.0]}.items()
        for i, v in enumerate(vals)
    ]
    pq = tmp_path / "per_query.jsonl"
    pq.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    out = tmp_path / "stability.json"
    cli_main(
        ["stability", "--per-query", str(pq), "--ns", "1,3", "--n-boot", "50", "--out", str(out)]
    )
    res = json.loads(out.read_text(encoding="utf-8"))
    assert [r["n"] for r in res["results"]] == [1, 3]
    cli_main(["report", "--stability", str(out), "--out", str(tmp_path / "rep")])
    assert (tmp_path / "rep" / "stability_real_ndcg_at_10.md").exists()
    assert (tmp_path / "rep" / "stability_real_ndcg_at_10.png").exists()
