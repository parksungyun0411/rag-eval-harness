"""합성 질의에서 출처 문서를 정답과 순위 양쪽에서 빼고 지표를 다시 계산한다.

synthetic 골든셋은 질의를 만든 문서가 코퍼스와 정답(등급 2)에 들어 있다. 실제 질의 골든셋에는 그런
문서가 없으므로, 점수 차이 중 출처 문서가 만든 몫을 가르려고 쓴다. 검색은 다시 하지 않고
scripts/kaggle_golden.py 가 남긴 순위를 읽는다. 출처 문서만 정답이던 질의는 빠진다.
순위 파일이 없거나 일부만 있으면 기존 행을 건드리지 않고 실패로 끝난다.

    uv run python scripts/golden_without_source.py <커널 출력>/out results/golden_per_query.jsonl
"""

import sys
from pathlib import Path

from rag_eval import GoldenSet
from rag_eval.metrics import evaluate_query
from rag_eval.types import read_jsonl, write_jsonl

NAME = "synthetic-no-source"

out, per_query = Path(sys.argv[1]), sys.argv[2]
gs = GoldenSet.load(out / "golden/synthetic", name="synthetic")
runs_dir = out / "eval_synth/runs/synthetic"
runs = {p.stem: list(read_jsonl(p)) for p in sorted(runs_dir.glob("*.jsonl"))}
rows = [r for r in read_jsonl(per_query) if r["golden"] != NAME]
expected = {(r["config"], r["qid"]) for r in rows if r["golden"] == "synthetic"}
got = {(config, r["qid"]) for config, run in runs.items() for r in run}
if not expected or got != expected:
    sys.exit(
        f"{runs_dir} 의 순위(설정 {len(runs)}종, {len(got)}건)가 {per_query} 의 synthetic "
        f"{len(expected)}건과 맞지 않아 멈춤. 파일은 바꾸지 않음"
    )
for config, run in runs.items():
    for r in run:
        src = gs.meta[r["qid"]]["source_docid"]
        rels = {d: g for d, g in gs.qrels[r["qid"]].items() if d != src and g > 0}
        if rels:
            ranked = [d for d in r["docids"] if d != src]
            row = {"golden": NAME, "config": config, "qid": r["qid"], "latency_ms": 0.0}
            rows.append({**row, **evaluate_query(ranked, rels)})
print(write_jsonl(per_query, rows), "행")
