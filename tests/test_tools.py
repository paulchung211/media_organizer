import json
import shutil
from datetime import datetime

import pytest
from PIL import Image

from tools import SCHEMAS, run_tool
from tools.assess_quality import assess_quality
from tools.common import ROOT, filename_date
from tools.find_duplicates import find_duplicates
from tools.make_thumbnail import make_thumbnail
from tools.read_metadata import judge_date, nearest_city, read_metadata
from tools.scan_folder import scan_folder
from tools.video_keyframes import video_keyframes


# ---------- 도구 목록
def test_schemas():
    assert {s["name"] for s in SCHEMAS} == {"scan_folder", "read_metadata", "find_duplicates", "assess_quality",
                                            "make_thumbnail", "video_keyframes"}
    for s in SCHEMAS:
        assert s["description"]
        assert s["input_schema"]["type"] == "object"
        assert set(s["input_schema"]["required"]) <= set(s["input_schema"]["properties"])


def test_run_tool(photos):
    result = run_tool("read_metadata", {"paths": photos[:2]})
    assert len(result["files"]) == 2
    json.dumps(result)


@pytest.mark.parametrize("name,args", [
    ("no_such_tool", {}), ("scan_folder", {}), ("scan_folder", {"folder": "no_such_folder"}),
    ("make_thumbnail", {"paths": ["a.jpg"], "out_dir": "samples"}), ("video_keyframes", {"path": "nope.mp4"})])
def test_run_tool_reports_errors(name, args):
    assert "error" in run_tool(name, args)


# ---------- scan_folder
def test_scan_matches_truth(truth):
    r = scan_folder("samples", limit=1000)
    assert {f["path"] for f in r["files"]} == set(truth)
    assert r["next_offset"] is None
    json.dumps(r)


def test_scan_pages(truth):
    seen, offset = [], 0
    while offset is not None:
        r = scan_folder("samples", offset=offset, limit=200)
        seen += [f["path"] for f in r["files"]]
        offset = r["next_offset"]
    assert len(seen) == len(set(seen)) == len(truth)


@pytest.mark.parametrize("name,expected", [
    ("KakaoTalk_20230415_143022123.jpg", "2023-04-15 14:30:22"), ("20230415_143022.jpg", "2023-04-15 14:30:22"),
    ("Screenshot_20230415-143022.png", "2023-04-15 14:30:22"), ("VID_20230415_143022 (1).mp4", "2023-04-15 14:30:22"),
    ("photo 2023-04-15.jpg", "2023-04-15"), ("IMG_0001.jpg", None), ("20231399_000000.jpg", None),
    ("1681536622123.jpg", None)])
def test_filename_date(name, expected):
    assert filename_date(name) == expected


# ---------- read_metadata
@pytest.fixture(scope="module")
def metadata(photos):
    return {f["path"]: f for f in read_metadata(photos)["files"]}


def test_metadata_date_and_gps(metadata, truth):
    for path, m in metadata.items():
        t = truth[path]
        assert "error" not in m
        assert (m["exif_date"] or "") == t["exif_date"], path
        assert (m["gps"] is not None) == bool(t["lat"]), path
        if t["lat"]:
            assert abs(m["gps"]["lat"] - float(t["lat"])) < 0.001 and abs(m["gps"]["lon"] - float(t["lon"])) < 0.001
            assert m["city"] == t["place"], path


def test_metadata_reliability(metadata, truth):
    expected = {"exif_gps": "normal", "exif_date_only": "normal", "exif_none": "missing", "exif_distorted": "suspect"}
    for path, m in metadata.items():
        assert m["date_reliability"] == expected[truth[path]["exif_scenario"]], path
        assert bool(m["reliability_reasons"]) == (m["date_reliability"] == "suspect")


def test_judge_date_rules():
    now, cam = datetime(2026, 1, 1), "Canon R6"
    ok = datetime(2023, 4, 15, 14, 0)
    assert judge_date(ok, "x", None, cam, now)[0] == "normal"
    assert judge_date(ok, "x", "2023-04-16", cam, now)[0] == "normal"  # 자정 전후·시차 허용
    assert judge_date(ok, "x", "2022-01-01", cam, now)[0] == "suspect"
    assert judge_date(datetime(2030, 1, 5), "x", None, cam, now)[0] == "suspect"
    assert judge_date(datetime(1980, 1, 5), "x", None, cam, now)[0] == "suspect"
    assert judge_date(None, "0000:00:00 00:00:00", None, cam, now)[0] == "suspect"
    assert judge_date(None, None, "2022-01-01", cam, now)[0] == "missing"


def test_nearest_city():
    assert nearest_city(37.55, 126.99)[0] == "서울"
    assert nearest_city(-33.87, 151.21)[0] == "시드니"
    assert nearest_city(0, -140) == (None, None)


def test_metadata_video(videos):
    for m in read_metadata(videos)["files"]:
        assert 5 <= m["duration_sec"] <= 10 and m["date_reliability"] == "missing"


def test_bad_file_does_not_stop_others(photos, tmp_path):
    broken = tmp_path / "broken.jpg"
    broken.write_bytes(b"not an image")
    for tool in (read_metadata, assess_quality):
        files = tool([str(broken), "missing.jpg", photos[0]])["files"]
        assert ["error" in f for f in files] == [True, True, False]
    assert "error" in make_thumbnail([str(broken)], out_dir=tmp_path / "t")["files"][0]


# ---------- find_duplicates
@pytest.fixture(scope="module")
def duplicates():
    return find_duplicates("samples")


def together(groups, a, b):
    return any({a, b} <= {f["path"] for f in g["files"]} for g in groups)


def test_duplicates_found(duplicates, truth):
    assert not duplicates["errors"]
    exact = [g for g in duplicates["groups"] if g["type"] == "exact"]
    copies = [(p, "samples/" + r["duplicate_of"]) for p, r in truth.items() if r["duplicate_type"] == "copy"]
    assert len(exact) == len(copies)
    assert all(together(exact, a, b) for a, b in copies)
    pairs = [(p, "samples/" + r["duplicate_of"]) for p, r in truth.items() if r["duplicate_of"]]
    assert sum(together(duplicates["groups"], a, b) for a, b in pairs) >= 0.9 * len(pairs)
    json.dumps(duplicates)


def test_no_false_candidates_among_photos(duplicates, truth):
    for g in duplicates["groups"]:
        origins = {truth[f["path"]]["duplicate_of"] or truth[f["path"]]["filename"] for f in g["files"]}
        drawn = all(truth[f["path"]]["kind"] != "photo" for f in g["files"])
        assert len(origins) == 1 or drawn, g


# ---------- assess_quality
def test_quality(photos, truth):
    for f in assess_quality(photos)["files"]:
        want = truth[f["path"]]["quality"]
        assert f["is_dark"] == (want == "dark"), f
        assert bool(f["is_blurry"]) == (want == "blur"), f
        json.dumps(f)


# ---------- make_thumbnail / video_keyframes
def test_thumbnail(photos, tmp_path):
    for f in make_thumbnail(photos[:30], out_dir=tmp_path)["files"]:
        with Image.open(ROOT / f["thumbnail"]) as im:
            assert max(im.size) <= 512 and im.size == (f["width"], f["height"])
            assert not im.getexif()


def test_thumbnail_does_not_enlarge_or_collide(tmp_path):
    for d in ("a", "b"):
        (tmp_path / d).mkdir()
        Image.new("RGB", (100, 50)).save(tmp_path / d / "x.jpg")
    files = make_thumbnail([str(tmp_path / d / "x.jpg") for d in ("a", "b")], out_dir=tmp_path / "t")["files"]
    assert files[0]["width"] == 100
    assert files[0]["thumbnail"] != files[1]["thumbnail"]


def test_keyframes(videos, tmp_path):
    for v in videos:
        r = video_keyframes(v, out_dir=tmp_path)
        assert len(r["frames"]) == 3
        times = [f["time_sec"] for f in r["frames"]]
        assert times == sorted(set(times)) and times[-1] < r["duration_sec"]
        assert all(max(f["width"], f["height"]) <= 512 for f in r["frames"])


def test_korean_names(videos, photos, tmp_path):
    folder = tmp_path / "한글 폴더"
    folder.mkdir()
    v, p = folder / "여행 영상.mp4", folder / "가족 사진.jpg"
    shutil.copyfile(ROOT / videos[0], v)
    shutil.copyfile(ROOT / photos[0], p)
    assert len(video_keyframes(str(v), out_dir=tmp_path / "k")["frames"]) == 3
    assert "error" not in make_thumbnail([str(p)], out_dir=tmp_path / "t")["files"][0]
    assert scan_folder(str(folder))["summary"]["total"] == 2
