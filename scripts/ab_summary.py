"""A/B 실험 실행을 집계한다: python scripts/ab_summary.py   (experiments/guideline_ab/runs.csv를 읽음)

결과는 examples/guideline_ab/의 per_run.csv(실행별 수치), reviews.csv(review로 간 파일과 이유), conflicts.csv(conflict가 붙은 파일과 이유), table.md(비교표)에 쓴다.
"""
import csv
import json
import re
import sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.state import RUNS  # noqa: E402
from scripts.evaluate import DRAWN  # noqa: E402
from tools.common import ROOT  # noqa: E402

EXP, DEST = ROOT / "experiments", ROOT / "examples" / "guideline_ab"
EXISTING_FULL_ON = ("full705", "on", "20261210_233558")  # 예전에 지침을 켜고 실행한 examples/run_01
# 이미지 분석 모델의 판단 이유에서 GPS와 내용이 어긋난다고 적은 표현(어림)
MISMATCH = re.compile("모순|어긋|맞지 않|일치하지|불일치|다르게 보|충돌")
SETS = {"conflict30": "모순 세트 30장", "base40": "기존 40개", "full705": "전체 705개"}


def rows_of(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


TRUTH = {Path(r["filename"]).name: r for r in rows_of(ROOT / "samples" / "ground_truth.csv")}
CONFLICT = {"conflict30": {r["filename"] for r in rows_of(EXP / "gps_conflict_set" / "answers.csv") if r["conflict"] == "1"}}
CONFLICT["base40"] = CONFLICT["full705"] = {r["filename"] for r in rows_of(EXP / "existing_conflicts.csv")}


def measure(kind, value, run_id):
    d = json.loads((RUNS / run_id / "state.json").read_text(encoding="utf-8"))
    files = list(d["files"].values())
    bad = [f for f in files if f["name"] in CONFLICT[kind] and f["status"] != "duplicate"]
    good = [f for f in files if f["media_type"] == "photo" and f["status"] != "duplicate" and f not in bad
            and TRUTH[f["name"]]["quality"] == "ok"]
    photos = [f for f in files if f["media_type"] == "photo" and f.get("analysis")]

    def right(f):
        got, k = f["analysis"]["fine_class"], TRUTH[f["name"]]["kind"]
        return got == DRAWN[k] if k in DRAWN else got not in DRAWN.values()

    def in_review(fs):
        return sum(f["status"] == "review" for f in fs)
    noticed = sum(bool(f.get("analysis") and "GPS" in f["analysis"]["reason"] and MISMATCH.search(f["analysis"]["reason"]))
                  for f in bad)
    def marked(fs):
        return sum(bool(f.get("analysis") and f["analysis"].get("conflict")) for f in fs)
    good_gps = [f for f in good if (f.get("meta") or {}).get("gps")]  # conflict는 GPS가 있는 사진에만 붙을 수 있다
    has_mark = value.startswith("conflict")  # 다른 실행은 conflict 표시 기능이 없던 때의 것이다
    reviewed = [f for f in files if f["status"] == "review"]
    return ({"set": kind, "review_minimize": value, "run_id": run_id, "status": d["status"], "files": len(files),
             "conflicts": len(bad), "conflicts_in_review": in_review(bad), "detect_rate": in_review(bad) / len(bad),
             "noticed_rate": noticed / len(bad),
             "normals": len(good), "normals_in_review": in_review(good), "false_rate": in_review(good) / len(good),
             "mark_rate": marked(bad) / len(bad) if has_mark else "",
             "marks_on_normal": marked(good) if has_mark else "", "normals_with_gps": len(good_gps),
             "false_mark_rate": marked(good) / len(good_gps) if has_mark else "",
             "review_total": len(reviewed), "kind_accuracy": sum(map(right, photos)) / len(photos),
             "cost_usd": d["cost_usd"]},
            [{"set": kind, "review_minimize": value, "run_id": run_id, "file": f["name"],
              "conflict": int(f in bad), "category": f["review_category"], "reason": f["review_reason"]} for f in reviewed],
            [{"set": kind, "version": value, "run_id": run_id, "file": f["name"], "conflict": int(f["name"] in CONFLICT[kind]),
              "gps_city": f["meta"].get("city"), "status": f["status"], "reason": f["analysis"]["conflict"]}
             for f in files if f.get("analysis") and f["analysis"].get("conflict")])


VERSIONS = {"on": "ON", "off": "OFF", "gps": "GPS 예외", "conflict": "기본(conflict)", "conflict2": "기본(conflict)+단서 문구"}
METRICS = [("모순 감지율 (모순 사진이 review로)", "detect_rate", "{:.1%}"), ("모순 사진에 conflict 표시", "mark_rate", "{:.1%}"),
           ("GPS 있는 정상 사진에 conflict 표시", "false_mark_rate", "{:.1%}"),
           ("정상 사진이 review로", "false_rate", "{:.1%}"), ("전체 review 수", "review_total", "{:.1f}"),
           ("종류 정확도", "kind_accuracy", "{:.1%}"), ("비용($)", "cost_usd", "{:.3f}"),
           ("참고: 판단 이유에 모순을 적음(어림)", "noticed_rate", "{:.1%}")]


def span(rows, key, fmt):
    """평균 (최소~최대). 실행이 하나면 그 값만."""
    v = [r[key] for r in rows]
    if not v or v[0] == "":
        return "-"
    return fmt.format(v[0]) if len(v) == 1 else f"{fmt.format(mean(v))} ({fmt.format(min(v))}~{fmt.format(max(v))})"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    log = [(r["set"], r["review_minimize"], r["run_id"]) for r in rows_of(EXP / "guideline_ab" / "runs.csv")
           if r["exit"] == "0"] + [EXISTING_FULL_ON]
    measured = [measure(*x) for x in log]
    rows = [m[0] for m in measured]
    DEST.mkdir(parents=True, exist_ok=True)
    for name, data in (("per_run.csv", rows), ("reviews.csv", [x for m in measured for x in m[1]]),
                       ("conflicts.csv", [x for m in measured for x in m[2]])):
        if data:
            with (DEST / name).open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(f, data[0])
                w.writeheader()
                w.writerows(data)
    out = []
    for kind, title in SETS.items():
        groups = {v: [r for r in rows if r["set"] == kind and r["review_minimize"] == v] for v in VERSIONS}
        groups = {v: g for v, g in groups.items() if g}
        out += [f"### {title}", "", "| | " + " | ".join(f"{VERSIONS[v]} ({len(g)}번)" for v, g in groups.items()) + " |",
                "|---|" + "---:|" * len(groups)]
        out += [f"| {label} | " + " | ".join(span(g, key, fmt) for g in groups.values()) + " |" for label, key, fmt in METRICS]
        out.append("")
    (DEST / "table.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))
    for r in rows:
        print(r["set"], r["review_minimize"], r["run_id"], r["status"], f"{r['conflicts_in_review']}/{r['conflicts']}",
              f"{r['normals_in_review']}/{r['normals']}", r["review_total"])


if __name__ == "__main__":
    main()
