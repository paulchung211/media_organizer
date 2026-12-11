"""LLM은 모의 응답으로 대신한다. 실제 API를 부르지 않는다."""
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

import main as cli
from agent.analyze import THEMES, analyze_files, clean
from agent.config import load_config, validate
from agent.llm import LLM, BudgetExceeded, cost_of, inflate
from agent.loop import run_agent
from agent.organize import CATEGORY_IDS, date_parts, plan, safe, target_folder
from agent.state import Run, redact
from agent.toolbox import SCHEMAS, Toolbox, ToolError
from tools.common import ROOT

OPTS = {"date_depth": "month", "fine_class": True, "travel_only": False}


class Block(SimpleNamespace):
    pass


class FakeClient:
    """script에 적힌 순서대로 지휘 모델의 응답을 흉내 낸다. 분석 요청에는 override를 반영해 답한다."""

    def __init__(self, script=(), override=None, drop=()):
        self.script, self.override, self.drop = list(script), override or {}, set(drop)
        self.requests, self.messages = [], self

    def create(self, **p):
        self.requests.append(p)
        usage = SimpleNamespace(input_tokens=1000, output_tokens=100, cache_creation_input_tokens=0,
                                cache_read_input_tokens=None)
        if p["model"] == "claude-haiku-5-5":
            ids = p["output_config"]["format"]["schema"]["required"]
            files = {i: answer(**self.override.get(i, {})) for i in ids if not (i in self.drop and len(ids) > 1)}
            return SimpleNamespace(usage=usage, stop_reason="end_turn",
                                   content=[Block(type="thinking", thinking=""),
                                            Block(type="text", text=json.dumps(files))])
        step = self.script.pop(0)
        if isinstance(step, BaseException):
            raise step
        content, stop = step if isinstance(step, tuple) else (step, None)
        stop = stop or ("tool_use" if any(b["type"] == "tool_use" for b in content) else "end_turn")
        return SimpleNamespace(usage=usage, stop_reason=stop, content=[], to_dict=lambda: {"content": content})


def answer(*_, **kw):
    return {"seen": "들판", "theme": "일상", "subtopic": "풍경", "fine_class": "풍경", "is_travel": False, "date": None,
            "date_basis": "none", "date_confidence": "low", "place": None, "place_basis": "none",
            "confidence": "high", "reason": "모의 근거", **kw}


_n = iter(range(10 ** 6))


def use(name, **args):
    return {"type": "tool_use", "id": f"t{next(_n)}", "name": name, "input": {"reason": "시험", **args}}


def text(t):
    return {"type": "text", "text": t}


@pytest.fixture
def media(tmp_path, truth):
    """작은 입력 폴더: EXIF가 있는 사진 3장과 동영상 1개."""
    folder = tmp_path / "in"
    folder.mkdir()
    names = [p for p, r in truth.items() if r["scenario"] == "exif_gps"][:3]
    names += [p for p, r in truth.items() if r["media_type"] == "video"][:1]
    for n in names:
        shutil.copy2(ROOT / n, folder)
    return folder


def make_run(tmp_path, media, **cfg):
    dry = cfg.pop("dry_run", False)
    return Run.create("정리해줘", media, validate(cfg), dry_run=dry, runs_dir=tmp_path / "runs", output_dir=tmp_path / "out")


def start(run, client):
    return run_agent(run, LLM(run, client), say=lambda t: None)


FULL = [[text("계획"), use("scan_folder")], [use("read_metadata", files=["all"]), use("assess_quality", files=["photos"])],
        [use("analyze_images", files=["all"])],
        [use("send_to_review", items=[{"files": ["f001"], "category": "화질불량", "why": "흐림"}])],
        [use("organize_files")], [use("make_upload_package")], [text("끝")]]


# ---------- 루프
def test_full_run(tmp_path, media):
    before = {p: p.read_bytes() for p in media.iterdir()}
    run = make_run(tmp_path, media)
    client = FakeClient(FULL)
    start(run, client)
    assert run.data["status"] == "done" and run.data["final_text"] == "끝"
    out = Path(run.data["output_dir"])
    copied = [p for p in out.rglob("*") if p.is_file() and "upload_package" not in p.parts]
    assert sorted(p.name for p in copied) == sorted(p.name for p in before)
    assert [p.name for p in (out / "_review" / "화질불량").iterdir()] == [run.files["f001"]["name"]]
    m = json.loads((out / "upload_package" / "일상" / "upload_manifest.json").read_text(encoding="utf-8"))
    assert (m["category_id"], m["category_name"]) == ("daily", "일상")
    assert {f["category_id"] for f in m["files"]} == {"daily"}
    assert m["count"] == 3 and all((out / f["file"]).exists() for f in m["files"])
    assert "f001" not in {f["id"] for f in m["files"]}
    page = (out / "upload_package" / "index.html").read_text(encoding="utf-8")
    assert page.count("<img") == 3
    assert {p: p.read_bytes() for p in media.iterdir()} == before
    assert "흐림" in (run.dir / "report.md").read_text(encoding="utf-8")
    events = [json.loads(x) for x in (run.dir / "agent_log.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {"start", "api_call", "tool_call", "tool_result", "decision", "stop"} <= {e["event"] for e in events}
    assert len([e for e in events if e["event"] == "decision" and e["kind"] == "analysis"]) == 4


def test_model_decides_order(tmp_path, media):
    """모델이 바로 끝내면 코드는 아무 도구도 억지로 부르지 않는다."""
    run = start(make_run(tmp_path, media), FakeClient([[text("할 일이 없습니다")]]))
    assert run.data["status"] == "done" and not run.files


def test_requests_follow_api_rules(tmp_path, media):
    client = FakeClient(FULL)
    start(make_run(tmp_path, media), client)
    main_calls = [r for r in client.requests if r["model"] == "claude-sonnet-5-5"]
    for r in main_calls:
        assert "temperature" not in r and "tool_choice" not in r and "thinking" not in r
        for i, m in enumerate(r["messages"]):
            if m["role"] == "assistant":
                ids = [b["id"] for b in m["content"] if b["type"] == "tool_use"]
                if ids:
                    assert [b["tool_use_id"] for b in r["messages"][i + 1]["content"]] == ids
    # 대화는 뒤에 덧붙기만 해야 한다(캐시와 thinking 블록 유지)
    for a, b in zip(main_calls, main_calls[1:]):
        assert b["messages"][:len(a["messages"])] == a["messages"]


def test_tool_error_goes_back_to_model(tmp_path, media):
    client = FakeClient([[use("read_metadata", files=["all"])], [use("no_such")], [use("scan_folder", x=1)], [text("끝")]])
    run = start(make_run(tmp_path, media), client)
    results = [m["content"][0] for m in run.data["messages"] if m["role"] == "user" and isinstance(m["content"], list)]
    assert [r.get("is_error") for r in results] == [True] * 3 and run.data["status"] == "done"


def test_truncated_tool_call_is_not_run(tmp_path, media):
    run = start(make_run(tmp_path, media), FakeClient([([use("scan_folder")], "max_tokens"), [text("끝")]]))
    assert not run.files and run.data["status"] == "done"


def test_refusal_and_max_turns(tmp_path, media):
    assert start(make_run(tmp_path, media), FakeClient([([], "refusal")])).data["status"] == "refused"
    run = start(make_run(tmp_path, media, max_turns=2), FakeClient([[use("scan_folder")]] * 5))
    assert run.data["status"] == "max_turns" and run.data["turns"] == 2


# ---------- 중단과 이어서 하기
def test_resume_after_crash(tmp_path, media):
    run = make_run(tmp_path, media)
    with pytest.raises(ConnectionError):
        start(run, FakeClient([*FULL[:3], ConnectionError("끊김")]))
    again = Run.load(run.dir)
    assert again.data["status"] == "interrupted" and len(again.files) == 4
    client = FakeClient(FULL[3:])
    start(again, client)
    assert again.data["status"] == "done"
    assert not [r for r in client.requests if r["model"] == "claude-haiku-5-5"], "이미 분석한 파일을 다시 분석함"
    assert Run.latest(tmp_path / "runs").dir == run.dir


def test_resume_runs_pending_tool(tmp_path, media, monkeypatch):
    """도구 실행 도중 꺼졌으면 그 도구부터 다시 실행한다."""
    run = make_run(tmp_path, media)
    real = Toolbox.read_metadata
    monkeypatch.setattr(Toolbox, "read_metadata", lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        start(run, FakeClient(FULL[:2]))
    monkeypatch.setattr(Toolbox, "read_metadata", real)
    again = Run.load(run.dir)
    start(again, FakeClient(FULL[2:]))
    assert again.data["status"] == "done" and all(f.get("meta") for f in again.files.values())


# ---------- 예산
def test_budget_stops_and_resumes(tmp_path, media):
    run = make_run(tmp_path, media, max_cost_usd=0.105)  # 호출 두세 번이면 닿는 한도
    with pytest.raises(BudgetExceeded):
        start(run, FakeClient(FULL))
    assert run.data["status"] == "budget" and run.data["cost_usd"] < 0.105
    again = Run.load(run.dir)
    again.config["max_cost_usd"] = 3
    start(again, FakeClient(FULL[again.data["turns"]:]))
    assert again.data["status"] == "done"


def test_budget_inside_analysis_keeps_pending_call(tmp_path, media):
    run = make_run(tmp_path, media)
    client = FakeClient([[use("scan_folder")], [use("analyze_images", files=["all"])], [text("끝")]])
    llm = LLM(run, client)
    real = llm.analyze
    llm.analyze = lambda *a: (_ for _ in ()).throw(BudgetExceeded("한도"))
    with pytest.raises(BudgetExceeded):
        run_agent(run, llm, say=lambda t: None)
    assert run.data["messages"][-1]["role"] == "assistant"
    llm.analyze = real
    run_agent(run, llm, say=lambda t: None)
    assert run.data["status"] == "done" and all(f.get("analysis") for f in run.files.values())


def test_cost():
    u = dict(input_tokens=1_000_000, output_tokens=100_000, cache_write_tokens=0, cache_read_tokens=1_000_000)
    assert cost_of("claude-sonnet-5-5", u) == pytest.approx(2 + 1 + 0.10)
    small = dict(input_tokens=10_000, output_tokens=1000, cache_write_tokens=0, cache_read_tokens=0)
    assert cost_of("claude-haiku-5-5", small) == pytest.approx(0.0015)


def test_unknown_model_is_rejected(tmp_path, media):
    with pytest.raises(ValueError):
        LLM(make_run(tmp_path, media, vision_model="no-price"), FakeClient())


# ---------- API 키 보호
def test_key_never_written(tmp_path, media, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "my-secret-value-123")
    run = make_run(tmp_path, media)
    with pytest.raises(RuntimeError):
        start(run, FakeClient([RuntimeError("my-secret-value-123 sk-ant-api03-abc_DEF-9")]))
    start(Run.load(run.dir), FakeClient([[text("my-secret-value-123")]]))
    for p in run.dir.rglob("*"):
        if p.is_file():
            body = p.read_bytes()
            assert b"my-secret-value-123" not in body and b"sk-ant-api03" not in body, p
    assert redact("sk-ant-api03-abc") == "[REDACTED]"


# ---------- 분석
def test_missing_answers_are_retried(tmp_path, media):
    run = make_run(tmp_path, media)
    client = FakeClient(drop=["f002"])
    box = Toolbox(run, LLM(run, client))
    box.scan_folder()
    r = box.analyze_images(["all"])
    assert r["analyzed"] == 4 and not r["errors"] and len(client.requests) == 2


def test_each_image_sits_inside_its_own_file_tag(tmp_path, media):
    """답이 옆 사진으로 밀리는 버그의 재발 방지: 파일 구역과 id별 답을 강제한다."""
    run = make_run(tmp_path, media)
    client = FakeClient(override={"f002": {"subtopic": "둘째"}})
    box = Toolbox(run, LLM(run, client))
    box.scan_folder()
    box.analyze_images(["all"])
    r = client.requests[0]
    schema, content = r["output_config"]["format"]["schema"], r["messages"][0]["content"]
    assert schema["required"] == list(schema["properties"]) == list(run.files)
    assert next(iter(schema["$defs"]["file"]["properties"])) == "seen"
    inside = None
    for b in content:
        if b["type"] == "image":
            path = run.files[inside]["previews"][seen]
            assert b["source"]["data"] == inflate([{"role": "user", "content": [
                {"type": "tool_result", "content": [{"type": "image_ref", "path": path}]}]}])[0]["content"][0]["content"][0]["source"]["data"]
            seen += 1
        elif b["text"].startswith("<file"):
            inside, seen = b["text"].split('"')[1], 0
        else:
            assert inside in b["text"] and seen == len(run.files[inside]["previews"])
            inside = None
    assert [f["analysis"]["subtopic"] for f in run.files.values()] == ["풍경", "둘째", "풍경", "풍경"]


def test_failed_batch_keeps_other_batches(tmp_path, media):
    run = make_run(tmp_path, media, vision_batch_size=2)
    box = Toolbox(run, LLM(run, FakeClient()))
    box.scan_folder()
    for f in run.files.values():
        box._previews(f)

    class Flaky:
        def __init__(self):
            self.run = run

        def analyze(self, system, content, schema):
            ids = schema["required"]
            if "f001" in ids:
                raise BudgetExceeded("한도")
            return {i: answer() for i in ids}

    got = {}
    with pytest.raises(BudgetExceeded):
        analyze_files(Flaky(), list(run.files.values()), got.update)
    assert set(got) == {"f003", "f004"}


def test_clean_uses_metadata():
    f = {"meta": {"exif_date": "2023-04-15 10:00:00", "filename_date": "2022-01-02", "gps": {"lat": 1}, "city": "제주"}}
    a = clean(answer("f1", date="2023-99-99", date_basis="exif", place="부산", place_basis="gps"), f)
    assert (a["date"], a["place"]) == ("2023-04-15", "제주")
    assert clean(answer("f1", date="x", date_basis="filename"), f)["date"] == "2022-01-02"
    b = clean(answer("f1", date="작년", date_basis="content", place="서울", place_basis="gps"), {"meta": {}})
    assert (b["date"], b["date_basis"], b["place"], b["place_basis"]) == (None, "none", None, "none")


def test_clean_fills_obvious_clues_the_model_left_blank():
    """파일명 날짜나 GPS가 있는데 모델이 비워 두던 오답의 재발 방지."""
    blank = answer(date="2023-05-05", date_basis="none")
    name = {"date_reliability": "missing", "filename_date": "2023-01-09 23:09:21"}
    a = clean(blank, {"meta": name})
    assert (a["date"], a["date_basis"], a["date_confidence"]) == ("2023-01-09", "filename", "medium")
    a = clean(blank, {"meta": {**name, "date_reliability": "normal", "exif_date": "2022-05-16 01:02:03"}})
    assert (a["date"], a["date_basis"]) == ("2022-05-16", "exif")
    a = clean(blank, {"meta": {"date_reliability": "suspect", "exif_date": "2026-12-01 21:00:00"}})
    assert (a["date"], a["date_basis"]) == (None, "none"), "의심되는 EXIF를 그냥 쓰면 안 된다"
    a = clean(blank, {"meta": {"gps": {"lat": 37.5}, "city": "서울"}})
    assert (a["place"], a["place_basis"]) == ("서울", "gps")


def test_suspect_exif_is_not_used_as_date():
    """왜곡이 의심되는 EXIF를 모델이 근거로 쓰던 오답(전체 실행 8건)의 재발 방지."""
    m = {"date_reliability": "suspect", "exif_date": "2026-12-01 22:00:00"}
    assert clean(answer(date="2026-12-01", date_basis="exif"), {"meta": m})["date"] is None
    assert clean(answer(date="2026-12", date_basis="content"), {"meta": m})["date"] is None
    a = clean(answer(date="2026-12-01", date_basis="exif"), {"meta": {**m, "filename_date": "2023-01-09 10:00:00"}})
    assert (a["date"], a["date_basis"]) == ("2023-01-09", "filename")


def test_travel_mismatch_is_reported_and_class_selector(tmp_path, media):
    """목록이 100개에서 끊겨 GPS와 어긋난 분류를 못 본 오답(전체 실행 61건)의 재발 방지."""
    run = make_run(tmp_path, media, home_city="달")
    box = Toolbox(run, LLM(run, FakeClient()))
    box.scan_folder()
    box.analyze_images(["all"])
    cities = {f["id"] for f in run.files.values() if f["meta"].get("city")}
    odd = box.organize_files()["travel_mismatch"]
    assert cities and {x for ids in odd.values() for x in ids} == cities
    assert len(box.pick(["class:일상/풍경"])) == len(run.files)
    with pytest.raises(ToolError):
        box.pick(["class:일상/없음"])
    box.update_classification([{"files": ["class:일상/풍경"], "set": {"theme": "여행", "is_travel": True}, "why": "x"}])
    assert "travel_mismatch" not in box.organize_files()


def test_content_date_is_never_borrowed_or_too_precise(tmp_path, media):
    """시각 모델이 같은 묶음의 다른 파일 날짜를 옮겨 적던 오답의 재발 방지."""
    guess = answer(date="2021-04-21", date_basis="content", date_confidence="high")
    assert clean(guess, {}, {"2021-04-21"})["date"] is None
    a = clean(guess, {}, {"2020-01-01"})
    assert (a["date"], a["date_confidence"]) == ("2021-04", "low")
    run = make_run(tmp_path, media)
    client = FakeClient()
    box = Toolbox(run, LLM(run, client))
    box.scan_folder()
    box.read_metadata(["all"])
    other = run.files["f001"]["meta"]["exif_date"][:10]
    video = run.files["f004"]
    video["meta"]["filename_date"] = None
    client.override = {"f004": {"date": other, "date_basis": "content"}}
    box.analyze_images(["all"])
    assert video["analysis"]["date"] is None


def test_poor_quality_left_behind_is_reported(tmp_path, media):
    """흐린 사진을 보지도 않고 남기던 오답의 재발 방지: 정리 결과가 모델에게 알려 준다."""
    run = make_run(tmp_path, media)
    box = Toolbox(run, LLM(run, FakeClient()))
    box.scan_folder()
    box.analyze_images(["all"])
    run.files["f002"]["quality"] = {"is_dark": False, "is_blurry": True}
    assert box.organize_files()["poor_quality_kept"] == ["f002"]
    box.send_to_review([{"files": ["f002"], "category": "화질불량", "why": "흐림"}])
    assert "poor_quality_kept" not in box.organize_files()


def test_review_principles_reach_the_model(tmp_path, media):
    """여러 장면의 동영상이나 날짜 모르는 사진을 review로 보내던 오답: 원칙이 요청에 실제로 실리는지 확인한다."""
    client = FakeClient(FULL)
    start(make_run(tmp_path, media), client)
    chief = [r["system"] for r in client.requests if r["model"] == "claude-sonnet-5-5"]
    eyes = [r["system"] for r in client.requests if r["model"] == "claude-haiku-5-5"]
    assert all("동영상에 여러 장면이 섞였다는 것은 review에 보낼 이유가 아니다" in s for s in chief)
    assert all("가장 대표적인 장면으로 분류" in s for s in eyes)


def test_images_stored_as_paths(tmp_path, media):
    client = FakeClient([[use("scan_folder")], [use("make_thumbnail", files=["f001"])], [text("끝")]])
    run = start(make_run(tmp_path, media), client)
    block = run.data["messages"][4]["content"][0]["content"][1]
    assert block["type"] == "image_ref"
    assert inflate(run.data["messages"])[4]["content"][0]["content"][1]["source"]["media_type"] == "image/jpeg"


# ---------- 분류 구조와 스위치
def test_folder_switches():
    a = answer("x", theme="여행", subtopic="제주", fine_class="인물_단독", date="2023-04-15")
    assert target_folder(a, OPTS) == "여행/제주/인물_단독/2023/04"
    assert target_folder(a, {**OPTS, "fine_class": False, "date_depth": "year"}) == "여행/제주/2023"
    assert target_folder(a, {**OPTS, "date_depth": "day"}) == "여행/제주/인물_단독/2023/04/15"
    assert target_folder({**a, "subtopic": "인물_단독"}, OPTS) == "여행/인물_단독/2023/04"
    assert date_parts(None, "day") == ["날짜미상"] and date_parts("2023", "day") == ["2023"]


@pytest.mark.parametrize("bad", ["../..", "a/b", "..\\x", "CON", "  ", 'x:<>|?*"', "끝."])
def test_safe_names(bad):
    s = safe(bad)
    assert s and not set(s) & set('/\\:<>|?*"') and s not in (".", "..") and s.upper() != "CON" and not s.endswith(".")


def test_plan_travel_only_and_collisions():
    base = {"status": "pending", "analysis": answer("x")}
    files = {"a": {**base, "id": "a", "name": "x.jpg"}, "b": {**base, "id": "b", "name": "X.jpg"},
             "c": {**base, "id": "c", "name": "y.jpg", "analysis": answer("c", is_travel=True)}}
    todo, skipped, unplaced = plan(files, OPTS)
    assert len({d.lower() for _, d in todo}) == 3 and not skipped and not unplaced
    todo, skipped, _ = plan(files, {**OPTS, "travel_only": True})
    assert [i for i, _ in todo] == ["c"] and skipped == ["a", "b"]


def test_dry_run_copies_nothing(tmp_path, media):
    run = start(make_run(tmp_path, media, dry_run=True), FakeClient(FULL))
    assert run.data["status"] == "done" and not (tmp_path / "out").exists()
    assert all(f["dest"] for f in run.files.values())


def test_config(tmp_path):
    cfg = load_config(ROOT / "config.yaml")
    assert cfg["fine_class"] is True and cfg["travel_only"] is False and cfg["max_cost_usd"] == 50
    assert validate({"fine_class": "off"})["fine_class"] is False
    for bad in ({"date_depth": "week"}, {"typo": 1}, {"fine_class": "maybe"}, {"max_cost_usd": 0}):
        with pytest.raises(ValueError):
            validate(bad)


# ---------- 도구 판단
@pytest.fixture
def box(tmp_path, media):
    run = make_run(tmp_path, media)
    b = Toolbox(run, LLM(run, FakeClient()))
    b.scan_folder()
    return b


def test_duplicates_never_lose_both(box):
    box.mark_duplicates([{"keep": "f001", "duplicates": ["f002"], "why": "같음"}])
    with pytest.raises(ToolError):
        box.mark_duplicates([{"keep": "f002", "duplicates": ["f001"], "why": "거꾸로"}])
    with pytest.raises(ToolError):
        box.mark_duplicates([{"keep": "f003", "duplicates": ["f003"], "why": "자기 자신"}])
    assert box.run.files["f001"]["status"] == "pending"


def test_update_is_all_or_nothing(box):
    box.analyze_images(["all"])
    with pytest.raises(ToolError):
        box.update_classification([{"files": ["f001"], "set": {"subtopic": "바다"}, "why": "a"},
                                   {"files": ["f002"], "set": {"date": "어제"}, "why": "b"}])
    assert box.run.files["f001"]["analysis"]["subtopic"] == "풍경"
    box.update_classification([{"files": ["all"], "set": {"subtopic": "바다", "date": None}, "why": "통일"}])
    assert all(f["analysis"]["subtopic"] == "바다" and f["analysis"]["date_basis"] == "none" for f in box.run.files.values())


def test_organize_refuses_unfinished_or_inside_input(box, media):
    with pytest.raises(ToolError, match="분석도 검토"):
        box.organize_files()
    box.analyze_images(["all"])
    box.run.data["output_dir"] = str(media / "out")
    with pytest.raises(ToolError, match="입력 폴더"):
        box.organize_files()


def test_every_tool_asks_reason():
    for s in SCHEMAS:
        assert "reason" in s["input_schema"]["required"] and hasattr(Toolbox, s["name"])


def test_only_listed_files(tmp_path, media):
    run = make_run(tmp_path, media)
    run.data["only"] = [p.as_posix() for p in sorted(media.iterdir())[:2]]
    assert Toolbox(run, None).scan_folder()["total"] == 2
    run.files.clear()
    run.data["only"] += ["없는파일.jpg"]
    with pytest.raises(ToolError):
        Toolbox(run, None).scan_folder()


def test_category_ids_are_fixed():
    """웹 갤러리가 기억하는 값이라 바꾸면 안 된다. 주제를 새로 만들면 여기에도 id를 더한다."""
    assert CATEGORY_IDS == {"여행": "travel", "일상": "daily", "문서": "document", "광고": "ad",
                            "스크린샷": "screenshot", "기타": "etc"}
    assert set(CATEGORY_IDS) == set(THEMES)


# ---------- 명령줄
def test_cli(tmp_path, media, monkeypatch):
    monkeypatch.setattr(cli, "load_dotenv", lambda *a, **k: None)
    monkeypatch.setattr(cli, "RUNS", tmp_path / "runs")
    run = make_run(tmp_path, media)
    monkeypatch.setattr(cli.Run, "create", classmethod(lambda cls, *a, **k: run))
    script = [[use("scan_folder")], BudgetExceeded("한도")]
    monkeypatch.setattr(cli, "LLM", lambda r: LLM(r, FakeClient(script)))
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: False, raising=False)
    assert cli.main(["정리해줘", "--input", str(media)]) == 2  # 물어볼 수 없으면 멈춘다
    monkeypatch.setattr(cli, "LLM", lambda r: LLM(r, FakeClient([[text("끝")]])))
    assert cli.main(["--resume", run.data["run_id"], "--max-cost", "5"]) == 0
    with pytest.raises(SystemExit):
        cli.main([])


# ---------- review 최소화 지침
def test_review_rule_switch():
    from agent.loop import REVIEW_RULE, SYSTEM, system_for
    assert system_for({}) == system_for(load_config(ROOT / "config.yaml")) == SYSTEM  # 기본은 켜짐
    off = system_for(validate({"review_minimize": "off"}))
    assert REVIEW_RULE in SYSTEM and REVIEW_RULE not in off
    assert len(SYSTEM) - len(off) == len(REVIEW_RULE)  # 그 한 줄만 다르다
    gps = system_for(validate({"review_minimize": "gps"}))
    assert "어긋나면 review로 보낸다" in gps and gps.replace(" 단, GPS 위치와 사진 내용이 어긋나면 review로 보낸다.", "") == SYSTEM


# ---------- GPS와 내용이 어긋난 파일(conflict)
def test_conflict_is_marked_not_reviewed(tmp_path, media):
    """conflict는 state·로그·report·upload_manifest에 남고, review로 가거나 장소가 바뀌지 않는다."""
    why = "GPS는 내륙 도시인데 바다가 보임"
    script = [FULL[0], FULL[1], FULL[2], FULL[4], FULL[5], FULL[6]]  # send_to_review 없이
    run = make_run(tmp_path, media)
    start(run, FakeClient(script, override={"f001": {"conflict": why, "place": "하와이", "place_basis": "content"},
                                            "f002": {"conflict": None}}))
    f1 = run.files["f001"]
    assert f1["status"] == "pending" and not f1["dest"].startswith("_review/")
    assert f1["analysis"]["conflict"] == why
    assert (f1["analysis"]["place"], f1["analysis"]["place_basis"]) == (f1["meta"]["city"], "gps")  # GPS 우선
    saved = json.loads((run.dir / "state.json").read_text(encoding="utf-8"))["files"]
    assert saved["f001"]["analysis"]["conflict"] == why
    entries = {e["id"]: e for m in Path(run.data["output_dir"]).glob("upload_package/*/upload_manifest.json")
               for e in json.loads(m.read_text(encoding="utf-8"))["files"]}
    assert entries["f001"]["conflict"] == why
    assert len(entries) == 4 and all("conflict" not in e for i, e in entries.items() if i != "f001")
    report = (run.dir / "report.md").read_text(encoding="utf-8")
    assert "(conflict) 1개" in report and f"| {f1['name']} | {f1['meta']['city']} | {why} |" in report
    logged = [json.loads(x) for x in (run.dir / "agent_log.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [e["file"] for e in logged if e.get("conflict")] == ["f001"]


def test_conflict_needs_gps_and_a_reason():
    gps = {"meta": {"gps": {"lat": 37.5}, "city": "서울"}}
    assert clean(answer(conflict="바다가 보임"), gps)["conflict"] == "바다가 보임"
    for blank in (None, "", " ", "null", "없음"):
        assert "conflict" not in clean(answer(conflict=blank), gps)
    assert "conflict" not in clean(answer(), gps)  # 예전 기록 재생
    assert "conflict" not in clean(answer(conflict="바다가 보임"), {"meta": {}})


def test_conflict_is_asked_for():
    from agent.analyze import SYSTEM, schema_for
    item = schema_for(["f001"])["$defs"]["file"]
    assert "conflict" in item["required"] and "\nconflict:" in SYSTEM
