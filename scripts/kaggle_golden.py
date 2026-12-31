# 보조 실험(실제 질의 대 합성 질의, 답변 LLM 판정) Kaggle T4×2 커널. 절차와 결과는 docs/kaggle_golden.md.
#   synth:  A.X-4.0-Light 로 합성 질의 2종 생성
#           synthetic        = minwon synth (코퍼스 문서 150건의 답변에서 생성, 출처 문서가 정답에 포함)
#           synthetic-paired = 실제 질의 150건의 기관 답변에서 생성, 정답 라벨은 실제 질의 것을 그대로 사용
#   index / eval: configs/matrix.yaml 7개 설정 × 골든셋 3종
#   answers / judge: 실제 질의 50건의 답변 초안을 만들고 다른 계열 모델 2종이 채점
# 입력은 minwon-rag 의 make split 결과(코퍼스·실제 질의 골든셋)를 담은 비공개 데이터셋이다.
import subprocess
import sys

SH = r"""
set -u
W=/kaggle/working; mkdir -p $W/logs $W/out
export HF_HOME=/tmp/hf PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $W/logs/steps.log; }

git clone -q https://github.com/parksungyun0411/minwon-rag /tmp/mr && cd /tmp/mr && git checkout -q __MINWON_SHA__ \
  || { log "CLONE_FAILED"; exit 1; }
C=$(find /kaggle/input -name corpus.jsonl | head -1)
[ -n "$C" ] || { log "INPUT_MISSING"; find /kaggle/input -maxdepth 6; exit 1; }
I=$(dirname "$C"); mkdir -p data/processed data/golden/real
cp "$C" data/processed/ && cp "$I/real_queries.jsonl" data/golden/real/queries.jsonl \
  && cp "$I/real_qrels.jsonl" data/golden/real/qrels.jsonl || { log "COPY_FAILED"; exit 1; }
sha256sum data/processed/corpus.jsonl data/golden/real/*.jsonl | tee $W/logs/inputs.sha256
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv | tee $W/logs/gpu.txt

which uv >/dev/null || pip install -q uv
uv sync -q --frozen --python 3.12 --extra models --extra llm > $W/logs/setup.log 2>&1 \
  || { log "SETUP_FAILED"; tail -30 $W/logs/setup.log; exit 1; }
uv venv -q --python 3.13 /tmp/vs && uv pip install -q --python /tmp/vs "vllm==0.30.0" >> $W/logs/setup.log 2>&1 \
  || { log "SETUP_VLLM_FAILED"; tail -30 $W/logs/setup.log; exit 1; }
uv pip freeze --python .venv/bin/python > $W/logs/freeze_minwon.txt
uv pip freeze --python /tmp/vs/bin/python > $W/logs/freeze_vllm.txt
.venv/bin/python - > $W/logs/models.txt 2>&1 <<'PY'
import torch, yaml
from huggingface_hub import HfApi
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
for alias, mid in yaml.safe_load(open("configs/matrix.yaml"))["models"].items():
    print(alias, mid, HfApi().model_info(mid).sha)
PY
log "SETUP_DONE minwon=$(git rev-parse --short HEAD) $(head -1 $W/logs/models.txt)"

cat > /tmp/paired.py <<'PY'
from minwon_rag.cli import SYNTH_TEMPLATE
from rag_eval import GoldenSet
from rag_eval.llm import get_provider
from rag_eval.synth import generate_synthetic_golden

real = GoldenSet.load("data/golden/real", name="real")
pool = [{"docid": q, "text": real.meta[q]["reference"]} for q in real.judged_qids()]
gs = generate_synthetic_golden(pool, get_provider(), n=len(pool), template=SYNTH_TEMPLATE)
src = {q: m["source_docid"] for q, m in gs.meta.items()}  # 실제 질의와 같은 qid 로 되돌린다
GoldenSet(
    name="synthetic-paired",
    queries={src[q]: t for q, t in gs.queries.items()},
    qrels={r: real.qrels[r] for r in src.values()},
    meta={src[q]: {"generator": m["generator"]} for q, m in gs.meta.items()},
).save("data/golden/synthetic-paired")
print(f"[paired] {len(gs.queries)}건")
PY
cat > /tmp/evalset.py <<'PY'
import sys
from minwon_rag.cli import _components
from minwon_rag.config import Settings
from rag_eval import GoldenSet
from rag_eval.matrix import run_matrix

out, *names = sys.argv[1:]
cfg, comps = _components(Settings())
goldens = [GoldenSet.load(f"data/golden/{g}", name=g) for g in names]
run_matrix(comps.factories(), goldens, ks=cfg.ks, depth=cfg.depth, out_dir=out)
PY
cat > /tmp/answers.py <<'PY'
# 검색은 eval 단계가 남긴 순위를 그대로 쓴다(vLLM 이 GPU 를 쓰는 동안 임베딩·리랭커를 다시 올리지 않는다)
import sys
from minwon_rag.answer import draft_answers
from minwon_rag.normalize import doc_text
from rag_eval import GoldenSet
from rag_eval.llm import get_provider
from rag_eval.types import read_jsonl, write_jsonl

run_path, out = sys.argv[1:]
real = GoldenSet.load("data/golden/real", name="real")
hits = {real.queries[r["qid"]]: list(zip(r["docids"], r["scores"])) for r in read_jsonl(run_path)}

class FromRun:
    def search(self, query, k):
        return hits[query][:k]

texts = {r["docid"]: doc_text(r) for r in read_jsonl("data/processed/corpus.jsonl")}
print(write_jsonl(out, draft_answers(real, FromRun(), texts, get_provider(), n=50, seed=42)), "건")
PY

step() {  # step <이름> <명령...>
  local name=$1; shift
  log "START $name"
  local t0=$(date +%s)
  "$@" > "$W/logs/$name.log" 2>&1; local rc=$?
  local dt=$(( $(date +%s) - t0 ))
  if [ $rc -eq 0 ]; then log "OK $name ${dt}s"; else log "FAILED $name rc=$rc ${dt}s"; tail -20 "$W/logs/$name.log"; fi
  return $rc
}
PID=""
serve() {  # serve <HF ID> <리비전> <텐서 병렬 수> [vllm 추가 인자...]
  local model=$1; local rev=$2; local tp=$3; shift 3
  local vlog="$W/logs/vllm_$(basename "$model").log"
  local t0=$(date +%s)
  /tmp/vs/bin/vllm serve "$model" --revision "$rev" --served-model-name "$model" --port 8000 --seed 42 \
    --dtype float16 --max-model-len 16384 --tensor-parallel-size "$tp" --gpu-memory-utilization 0.90 "$@" > "$vlog" 2>&1 &
  PID=$!
  until curl -sf http://localhost:8000/v1/models > /dev/null; do
    kill -0 $PID 2>/dev/null || { log "VLLM_DIED $model"; tail -30 "$vlog"; return 1; }
    [ $(( $(date +%s) - t0 )) -gt 1800 ] && { log "VLLM_TIMEOUT $model"; stop; return 1; }
    sleep 5
  done
  export LLM_PROVIDER=openai_compat LLM_MODEL="$model" OPENAI_BASE_URL=http://localhost:8000/v1 OPENAI_API_KEY=none
  log "READY $model $(( $(date +%s) - t0 ))s"
}
stop() { kill $PID 2>/dev/null; wait $PID 2>/dev/null; sleep 15; }
B=.venv/bin
GEN="skt/A.X-4.0-Light ba21c20ea1b31ded1ec3e2fb432335077dc4be98 2"

serve $GEN || exit 1
step synth $B/minwon synth --n 150 && step synth_paired $B/python /tmp/paired.py; RC=$?
stop
cp -r data/golden $W/out/
[ $RC -eq 0 ] || exit 1

step index $B/minwon index || exit 1
CUDA_VISIBLE_DEVICES=0 step eval_real $B/python /tmp/evalset.py $W/out/eval_real real & P0=$!
CUDA_VISIBLE_DEVICES=1 step eval_synth $B/python /tmp/evalset.py $W/out/eval_synth synthetic synthetic-paired & P1=$!
wait $P0; R0=$?
wait $P1; R1=$?
[ $R0 -eq 0 ] && [ $R1 -eq 0 ] || exit 1

serve $GEN && step answers $B/python /tmp/answers.py $W/out/eval_real/runs/real/hybrid-kure-rerank.jsonl $W/out/answers.jsonl; RC=$?
stop
[ $RC -eq 0 ] || exit 1
judge() {  # judge <이름> <serve 인자...>
  local name=$1; shift
  serve "$@" && step "judge_$name" $B/rag-eval judge --answers $W/out/answers.jsonl --out "$W/out/judgments_$name.jsonl" --n 50
  local rc=$?
  stop
  return $rc
}
judge kanana-8b kakaocorp/kanana-1.5-8b-instruct-2505 c963a5f4f6496c749f94064a20b33028b0db9f19 2; R0=$?
judge qwen3-4b Qwen/Qwen3-4B 1cfa9a7208912126459214e8b04321603b3df60c 1 --default-chat-template-kwargs '{"enable_thinking": false}'; R1=$?
[ $R0 -eq 0 ] && [ $R1 -eq 0 ] || exit 1
log "ALL_DONE"
"""
SH = SH.replace("__MINWON_SHA__", "b2d8a23100a57632f78257b3c569b341fc50a24c")
# GNU timeout 은 프로세스 그룹 전체에 신호를 보내므로 멈춘 단계가 GPU 를 계속 잡지 않는다
r = subprocess.run(["timeout", "-k", "60", "18000s", "bash", "-c", SH])
print("rc", r.returncode)
print(open("/kaggle/working/logs/steps.log").read())
sys.exit(r.returncode)
