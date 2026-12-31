"""Kaggle 커널 스크립트의 종료 코드. 어느 단계가 실패해도 커널이 실패로 끝나야 한다.

스크립트를 그대로 돌리되 /kaggle, /tmp, /opt 를 임시 폴더로 바꾸고, 바깥 명령은 PATH 앞에 둔
대역으로 가린다. 이름과 인자를 이은 줄에 FAIL 이 들어 있는 명령만 실패한다. FAIL 이 입력 파일
이름이면 그 파일을 만들지 않고, hang 이면 vLLM 이 뜨지 않은 채 sleep 한 번에 1,000초가 지난다.
"""

import os
import re
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).parent.parent / "scripts"
CLONE = {"golden": "tmp/mr", "opensearch": "tmp/h"}
PLUGIN = "opensearch-2.17.1/bin/opensearch-plugin"
COMMANDS = "timeout git curl uv date sleep nvidia-smi sha256sum useradd chown su pkill".split()

# 모든 대역이 이 파일 하나를 가리키는 링크다. 따로 적지 않은 명령은 아무 일도 하지 않고 성공한다
STUB = r"""#!/bin/bash
name=${0##*/}
# timeout 의 인자에는 셸 본문이 통째로 들어 있어 FAIL 을 보지 않는다
if [[ -n $FAIL && $name != timeout && "$name $*" == *"$FAIL"* ]]; then exit 7; fi
case "$name $*" in
  timeout*) shift 3; exec "$@" ;;
  git*) echo abc1234 ;;
  curl*.tar.gz) cat "$ROOT/dist.tar.gz" ;;
  curl*:8000/*) [ -f "$ROOT/up" ] ;;
  "date +%s") [ "$FAIL" = hang ] || exec /bin/date +%s
    echo $(( $(cat "$ROOT/clock" 2>/dev/null | wc -l) * 1000 )) ;;
  date*) exec /bin/date "$@" ;;
  sleep*) echo >> "$ROOT/clock" ;;
  vllm*) /bin/sleep 60 &
    trap 'rm -f "$ROOT/up"; kill $!; exit' TERM
    [ "$FAIL" = hang ] || touch "$ROOT/up"
    wait ;;
esac
"""


@pytest.fixture(scope="session")
def stub(tmp_path_factory):
    path = tmp_path_factory.mktemp("stub") / "stub"
    path.write_text(STUB, encoding="utf-8")
    path.chmod(0o755)
    return path


@pytest.fixture
def run_kernel(tmp_path, stub):
    def run(name, fail=""):
        bins = [f"bin/{c}" for c in COMMANDS] + ["tmp/vs/bin/vllm", PLUGIN]
        bins += [f"{CLONE[name]}/.venv/bin/{c}" for c in ("python", "minwon", "rag-eval")]
        for path in (tmp_path / b for b in bins):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.symlink_to(stub)
        with tarfile.open(tmp_path / "dist.tar.gz", "w:gz") as tar:
            tar.add(tmp_path / PLUGIN, PLUGIN)
        (tmp_path / "opt").mkdir()
        data = tmp_path / "kaggle/input/set"
        data.mkdir(parents=True)
        for f in ("corpus.jsonl", "real_queries.jsonl", "real_qrels.jsonl"):
            if f != fail:
                (data / f).touch()
        text = (SCRIPTS / f"kaggle_{name}.py").read_text(encoding="utf-8")
        script = tmp_path / "kernel.py"
        moved = re.sub(r"(?<![\w./])/(kaggle|tmp|opt)\b", rf"{tmp_path}/\1", text)
        script.write_text(moved, encoding="utf-8")
        path = f"{tmp_path / 'bin'}:{os.environ['PATH']}"
        env = {**os.environ, "PATH": path, "FAIL": fail, "ROOT": str(tmp_path)}
        res = subprocess.run([sys.executable, script], env=env, capture_output=True, text=True)
        log = tmp_path / "kaggle/working/logs/steps.log"
        return res.returncode, log.read_text(encoding="utf-8")

    return run


@pytest.mark.parametrize("name", ["golden", "opensearch"])
def test_kernel_succeeds_when_every_step_does(run_kernel, name):
    code, log = run_kernel(name)
    assert code == 0, log
    assert log.rstrip().endswith("ALL_DONE")


@pytest.mark.parametrize(
    ("name", "fail", "logged"),
    [
        ("golden", "git clone", "CLONE_FAILED"),
        ("golden", "corpus.jsonl", "INPUT_MISSING"),
        ("golden", "real_qrels.jsonl", "COPY_FAILED"),
        ("golden", "uv sync", "SETUP_FAILED"),
        ("golden", "uv venv", "SETUP_VLLM_FAILED"),
        ("golden", "hang", "VLLM_TIMEOUT skt"),
        ("golden", "vllm serve skt", "VLLM_DIED skt"),
        ("golden", "minwon synth", "FAILED synth "),
        ("golden", "paired.py", "FAILED synth_paired"),
        ("golden", "minwon index", "FAILED index"),
        ("golden", "out/eval_real real", "FAILED eval_real"),
        ("golden", "out/eval_synth synthetic", "FAILED eval_synth"),
        ("golden", "answers.py", "FAILED answers"),
        ("golden", "vllm serve kakaocorp", "VLLM_DIED kakaocorp"),
        ("golden", "vllm serve Qwen", "VLLM_DIED Qwen"),
        ("golden", "judgments_kanana-8b", "FAILED judge_kanana-8b"),
        ("golden", "judgments_qwen3-4b", "FAILED judge_qwen3-4b"),
        ("opensearch", "corpus.jsonl", "INPUT_MISSING"),
        ("opensearch", ".tar.gz", "DOWNLOAD_FAILED"),
        ("opensearch", "opensearch-plugin", "PLUGIN_FAILED"),
        ("opensearch", "localhost:9200", "OPENSEARCH_DOWN"),
        ("opensearch", "git clone", "CLONE_FAILED"),
        ("opensearch", "uv sync", "SETUP_FAILED"),
        ("opensearch", "lexical.py", "LEXICAL rc=7"),
    ],
)
def test_kernel_fails_when_a_step_does(run_kernel, name, fail, logged):
    code, log = run_kernel(name, fail)
    assert code == 1, log
    lines = log.splitlines()
    at = [i for i, line in enumerate(lines) if logged in line]
    # 나란히 도는 평가 둘과 먼저 도는 판정 모델(kanana)만 나머지를 마친 뒤 끝낸다
    if any(k in fail for k in ("eval_", "kakaocorp", "kanana")):
        assert at and "ALL_DONE" not in log
    else:
        assert at == [len(lines) - 1], log
