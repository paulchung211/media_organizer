"""실행 결과를 정답표(samples/ground_truth.csv)와 비교한다.

사용: python scripts/evaluate.py [실행ID]   (생략하면 가장 최근 실행)
단서가 없어 맞힐 수 없는 항목(date_clue=none 등)은 정확도에서 빼고 따로 센다.
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.state import RUNS, Run  # noqa: E402
from tools.common import ROOT  # noqa: E402

DRAWN = {"document": "서류", "receipt": "영수증", "flyer": "광고", "screenshot": "스크린샷"}


def evaluate(run):
    with (ROOT / "samples" / "ground_truth.csv").open(encoding="utf-8-sig", newline="") as f:
        truth = {"samples/" + r["filename"]: r for r in csv.DictReader(f)}
    pairs = [(f, truth[f["path"]]) for f in run.files.values() if f["path"] in truth]
    in_set = {f["path"] for f, _ in pairs}
    checks = {}

    def check(name, f, ok, want, got):
        checks.setdefault(name, []).append((ok, f["name"], want, got))

    for f, t in pairs:
        a, aside = f.get("analysis"), f["status"] in ("review", "duplicate")
        if not a:
            check("분석 완료", f, False, "분석됨", "분석 안 됨")
            continue
        day = t["original_date"][:10]
        if t["date_clue"] in ("exif", "filename", "image_text"):
            check(f"날짜(단서: {t['date_clue']})", f, a["date"] == day, day, a["date"])
        else:
            check("날짜 단서 없음 → 모름으로 둠", f, a["date"] is None, "모름", a["date"])
        if t["exif_scenario"] == "exif_distorted":
            check("왜곡된 EXIF 날짜를 믿지 않음", f, a["date"] != t["exif_date"][:10], "EXIF 아님", a["date"])
        if t["place_clue"] == "gps":
            check("장소(GPS 있음)", f, a["place"] == t["place"], t["place"], a["place"])
            check("여행 여부(GPS 있음)", f, a["is_travel"] == (t["place"] != "서울"),
                  "여행" if t["place"] != "서울" else "일상", "여행" if a["is_travel"] else "일상")
        if t["media_type"] == "photo":
            want, got = DRAWN.get(t["kind"], "일반 사진"), a["fine_class"]
            check("종류(사진/서류/영수증/광고/스크린샷)", f,
                  got == want if t["kind"] in DRAWN else got not in DRAWN.values(), want, got)
            bad = t["quality"] != "ok"
            if bad:
                check("저화질 → 검토로 보냄", f, aside, t["quality"], f["status"])
            elif not (t["duplicate_of"] or aside is False):
                check("정상 사진인데 검토로 감", f, False, "정리됨", f"{f['status']}: {f.get('review_reason')}")
        if t["people"]:
            want = "인물_단독" if t["people"] == "single" else "인물_단체"
            check("인물 단독/단체", f, a["fine_class"] == want, want, a["fine_class"])
        if t["duplicate_of"] and "samples/" + t["duplicate_of"] in in_set:
            check("중복 처리", f, f["status"] == "duplicate" or any(
                o["path"] == "samples/" + t["duplicate_of"] and o["status"] == "duplicate" for o, _ in pairs),
                "중복", f["status"])
    return checks


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    run = Run.load(RUNS / sys.argv[1]) if len(sys.argv) > 1 else Run.latest()
    checks = evaluate(run)
    print(f"실행 {run.data['run_id']}, 파일 {len(run.files)}개\n\n| 항목 | 맞음/전체 | 정확도 |\n|---|---:|---:|")
    for name, rows in sorted(checks.items()):
        good = sum(r[0] for r in rows)
        print(f"| {name} | {good}/{len(rows)} | {good / len(rows):.0%} |")
    wrong = [(n, *r[1:]) for n, rows in checks.items() for r in rows if not r[0]]
    if wrong:
        print("\n| 틀린 항목 | 파일 | 정답 | 에이전트 |\n|---|---|---|---|")
        for w in wrong:
            print("| " + " | ".join(str(x) for x in w) + " |")


if __name__ == "__main__":
    main()
