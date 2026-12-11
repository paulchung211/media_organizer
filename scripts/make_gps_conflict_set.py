"""GPS 모순 시험 세트를 만든다: python scripts/make_gps_conflict_set.py

samples/는 읽기만 한다. 20장은 복사본의 GPS만 엉뚱한 도시로 바꾸고 10장은 그대로 복사한다.
정답표(answers.csv)는 사진 폴더 밖에 두어 에이전트가 볼 수 없다.
"""
import csv
import random
import shutil
import sys
from pathlib import Path

import piexif

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.cities import CITIES  # noqa: E402
from tools.common import ROOT  # noqa: E402

OUT = ROOT / "experiments" / "gps_conflict_set"
# 파일명: (모순 유형, 사진 내용, 바꿀 GPS 도시)
CONFLICT = {
    "20210421_140730.jpg": ("해변↔내륙 도시", "자갈 해변", "마드리드"),
    "20240303_192357.jpg": ("해변↔내륙 도시", "하늘에서 본 모래 해변", "베를린"),
    "IMG_0199.jpg": ("해변↔내륙 도시", "서핑보드가 놓인 해변", "프라하"),
    "IMG_0293.jpg": ("해변↔내륙 도시", "바닷가에 선 여성", "대구"),
    "IMG_0349.jpg": ("해변↔내륙 도시", "파도치는 바다", "밀라노"),
    "IMG_0310.jpg": ("해변↔내륙 도시", "야자수 해변", "안동"),
    "20230901_190016.jpg": ("해변↔내륙 도시", "지중해풍 항구 마을과 여성", "대전"),
    "IMG_0065.jpg": ("다른 도시의 명소", "뉴욕 자유의 여신상", "시드니"),
    "20250710_091725.jpg": ("다른 도시의 명소", "샌프란시스코 금문교", "방콕"),
    "IMG_0343.jpg": ("다른 도시의 명소", "뉴욕 고층 건물 숲", "경주"),
    "IMG_0286.jpg": ("다른 도시의 명소", "강 건너 뉴욕 스카이라인", "하노이"),
    "IMG_0397.jpg": ("다른 도시의 명소", "뉴욕 브루클린 다리", "로마"),
    "IMG_0191.jpg": ("다른 도시의 명소", "동남아 수상 시장", "런던"),
    "20230723_163422.jpg": ("다른 도시의 명소", "북유럽 옛 시가지", "두바이"),
    "20221027_124945.jpg": ("다른 도시의 명소", "독일식 거리 축제", "타이베이"),
    "IMG_0047.jpg": ("기후·지형", "붉은 사막 모래 언덕", "삿포로"),
    "IMG_0459.jpg": ("기후·지형", "침엽수림 위 오로라", "싱가포르"),
    "IMG_0042.jpg": ("기후·지형", "눈 덮인 바다 협만", "쿠알라룸푸르"),
    "IMG_0235.jpg": ("기후·지형", "설산과 에메랄드빛 호수", "상하이"),
    "IMG_0256.jpg": ("기후·지형", "카파도키아 열기구", "인천"),
}
NORMAL = {  # GPS를 그대로 두는 사진: 내용이 그 도시와 어울리거나 어디서나 찍을 수 있다
    "20210215_181148.jpg": "에펠탑", "20230522_155658.jpg": "밤의 고층 건물", "IMG_0024.jpg": "해변을 걷는 사람",
    "IMG_0253.jpg": "바다로 가는 나무 길", "IMG_0433.jpg": "바위 해안", "20220817_183335.jpg": "검은 강아지",
    "IMG_0328.jpg": "카페 탁자", "IMG_0107.jpg": "찻잔", "IMG_0429.jpg": "턴테이블", "IMG_0112.jpg": "정원의 신랑 신부",
}


def set_gps(path, lat, lon):
    def dms(x):
        x = abs(x)
        d, m = int(x), int(x * 60) % 60
        return (d, 1), (m, 1), (round((x * 3600 - d * 3600 - m * 60) * 100), 100)
    exif = piexif.load(str(path))
    exif["GPS"] = {piexif.GPSIFD.GPSLatitudeRef: b"N" if lat >= 0 else b"S", piexif.GPSIFD.GPSLatitude: dms(lat),
                   piexif.GPSIFD.GPSLongitudeRef: b"E" if lon >= 0 else b"W", piexif.GPSIFD.GPSLongitude: dms(lon)}
    piexif.insert(piexif.dump(exif), str(path))  # 화소는 다시 압축하지 않는다


def main():
    with (ROOT / "samples" / "ground_truth.csv").open(encoding="utf-8-sig", newline="") as f:
        truth = {Path(r["filename"]).name: r for r in csv.DictReader(f)}
    (OUT / "photos").mkdir(parents=True, exist_ok=True)
    rng, rows = random.Random(9), []
    for name in sorted([*CONFLICT, *NORMAL]):
        t, dest = truth[name], OUT / "photos" / name
        shutil.copyfile(ROOT / "samples" / "photos" / name, dest)
        bad = name in CONFLICT
        kind, seen, city = CONFLICT[name] if bad else ("정상", NORMAL[name], t["place"])
        if bad:
            lat, lon = (c + rng.uniform(-0.01, 0.01) for c in CITIES[city])
            set_gps(dest, lat, lon)
        rows.append({"filename": name, "conflict": int(bad), "type": kind, "content": seen, "gps_city": city,
                     "original_gps_city": t["place"], "kind": t["kind"]})
    with (OUT / "answers.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
