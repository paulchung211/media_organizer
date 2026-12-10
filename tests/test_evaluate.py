"""평가 스크립트가 엉뚱한 항목으로 채점하지 않는지 확인한다."""
from types import SimpleNamespace

from scripts.evaluate import evaluate
from scripts.pick_check_sample import pick


def perfect(path, r):
    fine = {"document": "서류", "receipt": "영수증", "flyer": "광고", "screenshot": "스크린샷"}.get(r["kind"], "풍경")
    fine = {"single": "인물_단독", "group": "인물_단체"}.get(r["people"], fine)
    known = r["date_clue"] in ("exif", "filename", "image_text")
    a = {"fine_class": fine, "date": r["original_date"][:10] if known else None, "place": r["place"],
         "is_travel": r["place"] != "서울"}
    status = "duplicate" if r["duplicate_of"] else "review" if r["quality"] in ("blur", "dark") else "pending"
    return {"path": path, "name": path, "status": status, "analysis": a, "media_type": r["media_type"]}


def test_perfect_answers_score_100(truth):
    run = SimpleNamespace(files={p: perfect(p, r) for p, r in truth.items()})
    checks = evaluate(run)
    assert not [(n, r) for n, rows in checks.items() for r in rows if not r[0]]
    assert len(checks["동영상 분류(내용 분석·정리 완료)"]) == 25
    assert sum(len(v) for n, v in checks.items() if n.startswith("중복 찾기")) == 40


def test_false_duplicate_is_wrong(truth):
    files = {p: perfect(p, r) for p, r in truth.items()}
    victim = next(p for p, r in truth.items() if r["kind"] == "receipt")
    files[victim]["status"] = "duplicate"
    rows = evaluate(SimpleNamespace(files=files))["중복 표시가 맞음(오탐 없음)"]
    assert [r[1] for r in rows if not r[0]] == [victim]


def test_check_sample_is_stratified(truth):
    rows = list(truth.values())
    names = pick(rows, 100, 7)
    chosen = [r for r in rows if r["filename"] in names]
    assert len(names) == len(set(names)) == 100 and names == pick(rows, 100, 7)
    for key, value in (("quality", "blur"), ("quality", "dark"), ("kind", "document"), ("kind", "receipt"),
                       ("kind", "screenshot"), ("media_type", "video")):
        assert sum(r[key] == value for r in chosen) >= 5
    assert sum(r["duplicate_of"] in names for r in chosen) >= 5
