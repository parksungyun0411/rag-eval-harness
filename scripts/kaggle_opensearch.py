# OpenSearch+nori 어휘 백엔드 확인용 Kaggle CPU 커널. 절차와 결과는 docs/kaggle_golden.md.
#   OpenSearch 2.17.1(min 배포판) + analysis-nori 를 띄우고, 같은 코퍼스·실제 질의 150건으로
#   lexical_backend 두 가지(kiwi_bm25, opensearch)를 build_indexes → RetrievalStack → run_matrix 로 잰다.
# 개발 환경에 Docker 가 없어 Kaggle 에서 돌린다. 입력은 scripts/kaggle_golden.py 와 같은 비공개 데이터셋이다.
import subprocess
import sys

SH = r"""
set -uo pipefail   # curl 이 실패하면 tar·tee 로 넘긴 줄도 실패로 본다
W=/kaggle/working; mkdir -p $W/logs $W/out
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $W/logs/steps.log; }
V=2.17.1
C=$(find /kaggle/input -name corpus.jsonl | head -1)
[ -n "$C" ] || { log "INPUT_MISSING"; exit 1; }
curl -sSfL https://artifacts.opensearch.org/releases/core/opensearch/$V/opensearch-min-$V-linux-x64.tar.gz \
  | tar xz -C /opt || { log "DOWNLOAD_FAILED"; exit 1; }
O=/opt/opensearch-$V
$O/bin/opensearch-plugin install --batch analysis-nori > $W/logs/plugin.log 2>&1 || { log "PLUGIN_FAILED"; cat $W/logs/plugin.log; exit 1; }
useradd -m osuser 2>/dev/null; chown -R osuser $O   # OpenSearch 는 root 로 뜨지 않는다
su osuser -c "cd $O && OPENSEARCH_JAVA_OPTS='-Xms1g -Xmx1g' bin/opensearch -E discovery.type=single-node" > $W/logs/opensearch.log 2>&1 &
for i in $(seq 1 60); do curl -sf localhost:9200 > /dev/null && break; sleep 3; done
curl -sf localhost:9200 | tee $W/logs/opensearch_info.json || { log "OPENSEARCH_DOWN"; tail -40 $W/logs/opensearch.log; exit 1; }
curl -s localhost:9200/_cat/plugins | tee $W/logs/plugins.txt
log "OPENSEARCH_UP"

git clone -q https://github.com/parksungyun0411/rag-eval-harness /tmp/h && cd /tmp/h && git checkout -q __SHA__ || { log "CLONE_FAILED"; exit 1; }
which uv >/dev/null || pip install -q uv
uv sync -q --frozen --python 3.12 --extra kiwi --extra opensearch > $W/logs/setup.log 2>&1 || { log "SETUP_FAILED"; tail -30 $W/logs/setup.log; exit 1; }
uv pip freeze --python .venv/bin/python > $W/logs/freeze.txt
log "SETUP_DONE harness=$(git rev-parse --short HEAD)"
cat > /tmp/lexical.py <<'PY'
import sys
from collections import defaultdict
from pathlib import Path

from rag_eval import GoldenSet
from rag_eval.matrix import run_matrix, summarize
from rag_eval.retrieval import MatrixConfig, RetrievalStack, build_indexes
from rag_eval.types import read_jsonl, write_jsonl

src, out = Path(sys.argv[1]), Path(sys.argv[2])
queries = {r["qid"]: r["text"] for r in read_jsonl(src / "real_queries.jsonl")}
qrels = defaultdict(dict)
for r in read_jsonl(src / "real_qrels.jsonl"):
    qrels[r["qid"]][r["docid"]] = int(r["grade"])
real = GoldenSet(name="real", queries=queries, qrels=dict(qrels))
# minwon-rag 의 문서 단위와 같다: 제목·질의·답변을 이어 붙인 민원 1건
docs = {
    r["docid"]: "\n".join(x for x in (r["title"], r["question"], r["answer"]) if x)
    for r in read_jsonl(src / "corpus.jsonl")
}
factories = {}
for backend in ("kiwi_bm25", "opensearch"):
    cfg = MatrixConfig.from_dict(
        {"models": {}, "configs": [{"name": backend, "lexical": True}], "lexical_backend": backend}
    )
    index_dir = Path("/tmp/index") / backend
    build_indexes(cfg, index_dir, list(docs), list(docs.values()))
    factories.update(RetrievalStack(cfg, index_dir, docs).factories())
rows = run_matrix(factories, [real], out_dir=out)
for s in summarize(rows):
    print(s["config"], {k: round(v, 4) for k, v in s.items() if isinstance(v, float)})
PY
.venv/bin/python /tmp/lexical.py "$(dirname "$C")" $W/out 2>&1 | tee $W/logs/lexical.log
RC=${PIPESTATUS[0]}
log "LEXICAL rc=$RC"
curl -s "localhost:9200/_cat/indices?v" | tee $W/logs/indices.txt
pkill -u osuser java
[ $RC -eq 0 ] || exit 1
log "ALL_DONE"
"""
SH = SH.replace("__SHA__", "fbd08dc75cc91f66ae94f299b85b4604bda997d3")
r = subprocess.run(["timeout", "-k", "60", "3600s", "bash", "-c", SH])
print("rc", r.returncode)
print(open("/kaggle/working/logs/steps.log").read())
sys.exit(r.returncode)
