"""문서의 표가 실제 파일과 맞는지.

reports/README.md 는 파일 이름과 make golden-report 가 읽는 원자료를,
README.md 는 순위 안정성 표와 골든셋 비교 표의 숫자를 본다.
"""

import csv
import json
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


def readme_table(header):
    """README.md 에서 header 로 시작하는 표의 본문 행을 칸 목록으로."""
    lines = (ROOT / "README.md").read_text(encoding="utf-8").splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(header))
    end = lines.index("", start)
    return [[c.strip() for c in line.strip("|").split("|")] for line in lines[start + 2 : end]]


def test_readme_stability_table_matches_csv():
    with open(REPORTS / "rank_stability/curve_overall.csv", encoding="utf-8") as f:
        curve = {r["n"]: {k: float(v) for k, v in r.items()} for r in csv.DictReader(f)}
    rows = readme_table("| 질문 수 n | Kendall tau-b")
    assert [r[0] for r in rows] == ["30", "50", "100", "300"]
    for n, *cells in rows:
        c = curve[n]
        assert cells == [
            f"{c['tau_mean']:.3f} [{c['tau_lo']:.3f}, {c['tau_hi']:.3f}]",
            f"{c['top1_held']:.3f} [{c['top1_lo']:.3f}, {c['top1_hi']:.3f}]",
            f"{c['top3_held']:.3f}",
            f"{c['order_held']:.4f}",
        ], n


def test_readme_golden_table_matches_results():
    rows = readme_table("| 합성 골든셋 |")
    names = ["golden", "golden_no_source", "golden_paired"]
    for (_, *cells), name in zip(rows, names, strict=True):
        r = json.loads((ROOT / f"results/{name}.json").read_text(encoding="utf-8"))
        m = r["metrics"]["ndcg@10"]
        gap, tau = m["mean_gap_ci"], m["kendall_tau_interval"]
        assert cells == [
            str(m["n_queries"][r["b"]]),
            f"{m['mean_gap']:+.3f} [{gap[0]:.3f}, {gap[1]:.3f}]",
            f"{m['kendall_tau']:.3f} [{tau[0]:.3f}, {tau[1]:.3f}]",
        ], name
