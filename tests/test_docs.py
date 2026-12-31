"""reports/README.md 의 표가 실제 파일, 그리고 make golden-report 가 읽는 원자료와 맞는지."""

import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).parent.parent
REPORTS = ROOT / "reports"


def table_rows():
    """표의 행마다 (첫 칸의 파일 이름들, 마지막 칸). '`a.md`, `.png`' 는 a.md 와 a.png 다."""
    for line in (REPORTS / "README.md").read_text(encoding="utf-8").splitlines():
        if line.startswith("| `"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            names = re.findall(r"`([^`]+)`", cells[0])
            first = names[0].rsplit(".", 1)[0]
            yield [first + n if n.startswith(".") else n for n in names], cells[-1]


def test_reports_readme_lists_the_real_files():
    names = [n for row, _ in table_rows() for n in row]
    assert [n for n in names if not list(REPORTS.glob(n))] == []
    listed = {p for n in names for p in REPORTS.glob(n)}
    actual = {p for p in REPORTS.rglob("*") if p.is_file() and p.name != ".DS_Store"}
    assert actual - listed == {REPORTS / "README.md"}


def test_golden_report_reads_every_listed_source():
    # make test 로 돌리면 바깥 make 의 옵션이 MAKEFLAGS 로 넘어온다
    env = {k: v for k, v in os.environ.items() if not k.startswith("MAKE")}
    dry = subprocess.run(
        ["make", "-n", "golden-report"], cwd=ROOT, env=env, capture_output=True, text=True
    )
    assert dry.returncode == 0, dry.stderr
    sources = re.findall(r"`(results/[^`]+)`", " ".join(last for _, last in table_rows()))
    assert len(sources) == 6
    assert [s for s in sources if s not in dry.stdout] == []
