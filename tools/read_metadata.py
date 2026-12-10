import math
from datetime import datetime, timedelta

import cv2
from PIL import Image

from .cities import CITIES
from .common import PATHS, filename_date, for_each, media_type, schema

CITY_RADIUS_KM = 40

SCHEMA = schema(
    "read_metadata",
    "사진의 EXIF 날짜, GPS와 가까운 도시명, 카메라 정보, 날짜 신뢰도를 읽는다. 동영상은 길이와 해상도를 읽는다. "
    "date_reliability: normal=믿을 만함, missing=EXIF 날짜 없음, suspect=왜곡 의심(이유는 reliability_reasons). "
    "missing이나 suspect면 filename_date나 이미지 내용으로 날짜를 추정하고 근거를 남겨야 한다. "
    "suspect는 확정이 아니라 의심이다. city는 내장된 주요 도시 목록에서 "
    f"{CITY_RADIUS_KM}km 이내인 곳이며, 없으면 null이고 좌표로 판단해야 한다.",
    {"paths": PATHS}, ["paths"])


def _distance_km(a, b):
    la1, lo1, la2, lo2 = map(math.radians, (*a, *b))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 6371 * 2 * math.asin(math.sqrt(h))


def nearest_city(lat, lon):
    name, km = min(((c, _distance_km((lat, lon), pos)) for c, pos in CITIES.items()), key=lambda x: x[1])
    return (name, round(km, 1)) if km <= CITY_RADIUS_KM else (None, None)


def _degrees(values, ref):
    d, m, s = (float(v) for v in values)
    return (d + m / 60 + s / 3600) * (-1 if str(ref).upper().startswith(("S", "W")) else 1)


def _gps(exif):
    g = exif.get_ifd(0x8825)
    try:
        lat, lon = _degrees(g[2], g[1]), _degrees(g[4], g[3])
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return None
    valid = math.isfinite(lat) and math.isfinite(lon) and abs(lat) <= 90 and abs(lon) <= 180
    # (0, 0)은 위치를 못 잡았을 때 기록되는 값이다.
    return (round(lat, 5), round(lon, 5)) if valid and (lat, lon) != (0.0, 0.0) else None


def _exif_date(exif):
    raw = exif.get_ifd(0x8769).get(36867) or exif.get_ifd(0x8769).get(36868) or exif.get(306)
    if not raw:
        return None, None
    raw = str(raw).strip("\x00 ")
    try:
        return datetime.strptime(raw[:19], "%Y:%m:%d %H:%M:%S"), raw
    except ValueError:
        return None, raw


def judge_date(dt, raw, name_date, camera, now=None):
    """날짜 신뢰도와 의심 이유를 정한다."""
    if not raw:
        return "missing", []
    if dt is None:
        return "suspect", [f"EXIF 날짜 형식이 잘못됨: {raw}"]
    reasons = []
    if dt > (now or datetime.now()) + timedelta(days=1):
        reasons.append("미래 날짜")
    if dt.year < 1995:
        reasons.append("디지털카메라 보급 이전 날짜")
    if (dt.month, dt.day) == (1, 1) and dt.time() == datetime.min.time():
        reasons.append("카메라 시계 초기값으로 보임(1월 1일 0시)")
    if name_date:
        gap = abs((dt.date() - datetime.strptime(name_date[:10], "%Y-%m-%d").date()).days)
        if gap > 1:
            reasons.append(f"파일명 날짜({name_date[:10]})와 {gap}일 차이")
    if not camera:
        reasons.append("카메라 정보가 없어 다운로드·편집한 날짜일 수 있음")
    return ("suspect" if reasons else "normal"), reasons


def _photo(path):
    with Image.open(path) as im:
        exif = im.getexif()
        width, height = im.size
    camera = " ".join(str(exif[t]).strip("\x00 ") for t in (271, 272) if exif.get(t)) or None
    dt, raw = _exif_date(exif)
    name_date = filename_date(path.name)
    reliability, reasons = judge_date(dt, raw, name_date, camera)
    gps = _gps(exif)
    city, km = nearest_city(*gps) if gps else (None, None)
    return {"media_type": "photo", "width": width, "height": height,
            "exif_date": dt.strftime("%Y-%m-%d %H:%M:%S") if dt else None, "filename_date": name_date,
            "date_reliability": reliability, "reliability_reasons": reasons,
            "gps": {"lat": gps[0], "lon": gps[1]} if gps else None, "city": city, "city_distance_km": km,
            "camera": camera}


def _video(path):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError("동영상을 열 수 없습니다")
        fps, frames = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()
    return {"media_type": "video", "width": w, "height": h, "duration_sec": round(frames / fps, 1) if fps else None,
            "exif_date": None, "filename_date": filename_date(path.name), "date_reliability": "missing",
            "reliability_reasons": [], "gps": None, "city": None, "city_distance_km": None, "camera": None}


def read_metadata(paths):
    return {"files": for_each(paths, lambda p: _video(p) if media_type(p) == "video" else _photo(p))}
