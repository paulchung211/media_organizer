import csv
import hashlib

import pytest

from tools.common import ROOT

SAMPLES = ROOT / "samples"


def snapshot():
    return {p: (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest())
            for p in SAMPLES.rglob("*") if p.is_file()}


@pytest.fixture(scope="session", autouse=True)
def originals_untouched():
    """모든 테스트가 끝난 뒤 샘플 원본이 하나도 바뀌지 않았는지 확인한다."""
    before = snapshot()
    yield
    assert snapshot() == before, "도구가 원본을 건드렸습니다"


@pytest.fixture(scope="session")
def truth():
    with (SAMPLES / "ground_truth.csv").open(encoding="utf-8-sig", newline="") as f:
        return {"samples/" + r["filename"]: r for r in csv.DictReader(f)}


@pytest.fixture(scope="session")
def photos(truth):
    return [p for p, r in truth.items() if r["media_type"] == "photo"]


@pytest.fixture(scope="session")
def videos(truth):
    return [p for p, r in truth.items() if r["media_type"] == "video"]
