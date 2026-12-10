"""사진·동영상 분류기용 더미 데이터 생성기.

실행:  python scripts/make_dummy_data.py

- 난수 시드(SEED)를 고정하고, 사용한 Picsum 사진 목록을 samples/picsum_manifest.json에
  저장하므로 다시 실행해도 파일명·시나리오·정답표가 같다.
- 인물 사진은 Openverse API에서 CC0 사진을 검색해 사람이 눈으로 단독/단체를 확인하고 고른 목록
  samples/people_manifest.json을 사용한다.
- 내려받은 원본은 output/ 아래 캐시에 보관해 재실행 시 다시 받지 않는다.
- 재실행 시 이전 ground_truth.csv에 적힌 파일만 지운다(직접 넣은 파일은 건드리지 않음).
"""
import csv
import io
import json
import random
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import piexif
import requests
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont
from tqdm import tqdm

SEED = 20261210
ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "samples"
PHOTOS = SAMPLES / "photos"
VIDEOS = SAMPLES / "videos"
CACHE = ROOT / "output" / "picsum_cache"
PEOPLE_CACHE = ROOT / "output" / "people_cache"
PEOPLE_MANIFEST = SAMPLES / "people_manifest.json"
MANIFEST = SAMPLES / "picsum_manifest.json"
TRUTH = SAMPLES / "ground_truth.csv"
CREDITS = SAMPLES / "CREDITS.md"

MAX_SIDE = 1024
MAX_BYTES = 200 * 1024
MAX_VIDEO_BYTES = 3 * 1024 * 1024
N_LOWQ = 30
# 일반 사진 450장의 EXIF 시나리오별 개수
EXIF_PLAN = {"exif_gps": 200, "exif_date_only": 100, "exif_none": 90, "exif_distorted": 60}
N_PHOTOS = sum(EXIF_PLAN.values())
# 인물 사진 100장의 EXIF 시나리오별 개수
PEOPLE_EXIF_PLAN = {"exif_gps": 45, "exif_date_only": 22, "exif_none": 20, "exif_distorted": 13}
N_PEOPLE_TRAVEL = 30  # exif_gps 45장 중 여행지 GPS를 넣을 장수(나머지는 서울 일상)
DUP_PLAN = {"copy": 14, "resize": 13, "crop": 13}
DRAWN_PLAN = {"document": 15, "receipt": 15, "flyer": 15, "screenshot": 15}
N_VIDEOS = 25
# '다운로드한 날'로 덮어써진 왜곡 EXIF 날짜
DOWNLOAD_DAY = datetime(2026, 12, 1, 21, 0, 0)

CITIES = {
    "서울": (37.5665, 126.9780), "부산": (35.1796, 129.0756), "제주": (33.4996, 126.5312),
    "강릉": (37.7519, 128.8761), "경주": (35.8562, 129.2247), "도쿄": (35.6762, 139.6503),
    "오사카": (34.6937, 135.5023), "파리": (48.8566, 2.3522), "런던": (51.5074, -0.1278),
    "뉴욕": (40.7128, -74.0060),
}
CAMERAS = [("Apple", "iPhone 13"), ("samsung", "SM-S911N"), ("Canon", "Canon EOS R6")]
FIELDS = ["filename", "scenario", "original_date", "place", "duplicate_of", "media_type", "kind",
          "exif_scenario", "duplicate_type", "quality", "exif_date", "lat", "lon",
          "date_clue", "place_clue", "source",
          "people", "travel"]  # people: single/group (빈칸은 표시하지 않은 사진)

rng = random.Random(SEED)


# ---------------------------------------------------------------- 공통 도우미
def fmt(dt):
    return dt.strftime("%Y-%m-%d %H:%M:%S")


def jpeg_bytes(img, exif=b"", limit=MAX_BYTES):
    """limit 이하가 될 때까지 화질을 낮춰 JPEG로 만든다."""
    img = img.convert("RGB")
    while True:
        for q in (85, 75, 65, 55, 45):
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=q, exif=exif)
            if buf.tell() <= limit:
                return buf.getvalue()
        img = img.resize((int(img.width * 0.85), int(img.height * 0.85)), Image.LANCZOS)


def dms(value):
    value = abs(value)
    d = int(value)
    m = int((value - d) * 60)
    s = round(((value - d) * 60 - m) * 60 * 100)
    return ((d, 1), (m, 1), (s, 100))


def make_exif(dt, camera=None, gps=None):
    stamp = dt.strftime("%Y:%m:%d %H:%M:%S").encode()
    zeroth = {piexif.ImageIFD.DateTime: stamp}
    if camera:
        zeroth[piexif.ImageIFD.Make] = camera[0].encode()
        zeroth[piexif.ImageIFD.Model] = camera[1].encode()
    exif = {piexif.ExifIFD.DateTimeOriginal: stamp, piexif.ExifIFD.DateTimeDigitized: stamp}
    data = {"0th": zeroth, "Exif": exif}
    if gps:
        lat, lon = gps
        data["GPS"] = {
            piexif.GPSIFD.GPSLatitudeRef: b"N" if lat >= 0 else b"S",
            piexif.GPSIFD.GPSLatitude: dms(lat),
            piexif.GPSIFD.GPSLongitudeRef: b"E" if lon >= 0 else b"W",
            piexif.GPSIFD.GPSLongitude: dms(lon),
        }
    return piexif.dump(data)


class Names:
    """휴대폰에서 나올 법한 파일명을 겹치지 않게 만든다."""

    def __init__(self):
        self.used = set()
        self.img = 0
        self.dl = 0

    def claim(self, name):
        stem, dot, ext = name.rpartition(".")
        out, n = name, 1
        while out.lower() in self.used:
            out = f"{stem} ({n}){dot}{ext}"
            n += 1
        self.used.add(out.lower())
        return out

    def img_seq(self, ext="jpg"):
        self.img += rng.randint(1, 3)
        return self.claim(f"IMG_{self.img:04d}.{ext}")

    def img_near(self, n):
        """이미 쓴 번호 사이의 빈 번호 중 n에 가장 가까운 것을 쓴다."""
        for d in range(10000):
            for k in (n + d, n - d):
                if k > 0 and f"img_{k:04d}.jpg" not in self.used:
                    return self.claim(f"IMG_{k:04d}.jpg")

    def samsung(self, dt):
        return self.claim(dt.strftime("%Y%m%d_%H%M%S.jpg"))

    def kakao(self, dt):
        return self.claim(dt.strftime("KakaoTalk_%Y%m%d_%H%M%S") + f"{rng.randint(0, 999):03d}.jpg")

    def screenshot(self, dt):
        return self.claim(dt.strftime("Screenshot_%Y%m%d-%H%M%S.png"))

    def download(self):
        self.dl += 1
        return self.claim(f"download_{self.dl}.jpg")


names = Names()


def row(**kw):
    unknown = set(kw) - set(FIELDS)
    assert not unknown, unknown
    return {f: kw.get(f, "") for f in FIELDS}


# ---------------------------------------------------------------- Picsum 사진
def http_get(url):
    for attempt in range(5):
        try:
            r = requests.get(url, timeout=40)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r
        except requests.RequestException:
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


def fetch(item):
    path = CACHE / f"{item['id']}.jpg"
    if not path.exists():
        scale = min(1.0, MAX_SIDE / max(item["width"], item["height"]))
        w, h = int(item["width"] * scale), int(item["height"] * scale)
        r = http_get(f"https://picsum.photos/id/{item['id']}/{w}/{h}.jpg")
        if r is None:
            return None
        Image.open(io.BytesIO(r.content)).verify()
        tmp = path.with_suffix(".part")
        tmp.write_bytes(r.content)
        tmp.replace(path)
    return item


def get_picsum(n):
    CACHE.mkdir(parents=True, exist_ok=True)
    if MANIFEST.exists():
        candidates = json.loads(MANIFEST.read_text(encoding="utf-8"))
    else:
        candidates = []
        for page in range(1, 21):
            chunk = http_get(f"https://picsum.photos/v2/list?page={page}&limit=100").json()
            if not chunk:
                break
            candidates += chunk
        candidates.sort(key=lambda x: int(x["id"]))
        random.Random(SEED).shuffle(candidates)
        candidates = candidates[:n + 20]  # 실패 대비 여유분
    with ThreadPoolExecutor(4) as pool:
        got = [x for x in tqdm(pool.map(fetch, candidates), total=len(candidates), desc="Picsum") if x]
    got = got[:n]
    if len(got) < n:
        sys.exit(f"Picsum 사진이 부족합니다: {len(got)}/{n}")
    keep = [{k: x[k] for k in ("id", "author", "width", "height", "url")} for x in got]
    MANIFEST.write_text(json.dumps(keep, ensure_ascii=False, indent=1), encoding="utf-8")
    return keep


def fetch_person(item):
    path = PEOPLE_CACHE / f"{item['id']}.jpg"
    if not path.exists():
        r = http_get(item["url"])
        if r is None:
            sys.exit(f"인물 사진을 받지 못했습니다: {item['url']}")
        Image.open(io.BytesIO(r.content)).verify()
        tmp = path.with_suffix(".part")
        tmp.write_bytes(r.content)
        tmp.replace(path)


def get_people():
    PEOPLE_CACHE.mkdir(parents=True, exist_ok=True)
    people = json.loads(PEOPLE_MANIFEST.read_text(encoding="utf-8"))
    with ThreadPoolExecutor(4) as pool:
        list(tqdm(pool.map(fetch_person, people), total=len(people), desc="인물 사진"))
    return people


def load(item):
    return Image.open(CACHE / f"{item['id']}.jpg").convert("RGB")


# ---------------------------------------------------------------- 직접 그리는 이미지
def find_font(names_):
    for name in names_:
        try:
            ImageFont.truetype(name, 20)
            return name
        except OSError:
            pass
    sys.exit("한글 글꼴을 찾지 못했습니다. 맑은 고딕 또는 나눔고딕을 설치해 주세요.")


FONT = find_font(["malgun.ttf", "NanumGothic.ttf", "AppleSDGothicNeo.ttc", "NotoSansCJK-Regular.ttc"])
BOLD = find_font(["malgunbd.ttf", "NanumGothicBold.ttf", "AppleSDGothicNeo.ttc", "NotoSansCJK-Bold.ttc"])


def font(size, bold=False):
    return ImageFont.truetype(BOLD if bold else FONT, size)


def on_desk(paper, size=(900, 1024)):
    """종이를 책상 위에 놓고 휴대폰으로 찍은 것처럼 만든다."""
    base = rng.choice([(120, 85, 60), (70, 70, 75), (200, 190, 175), (95, 110, 100)])
    noise = np.random.default_rng(rng.randrange(2 ** 32)).normal(0, 6, (size[1], size[0], 1))
    desk = Image.fromarray(np.clip(np.array(base) + noise, 0, 255).astype("uint8"))
    paper.thumbnail((size[0] - 110, size[1] - 110), Image.LANCZOS)
    mask = Image.new("L", paper.size, 255)
    angle = rng.uniform(-4, 4)
    paper = paper.rotate(angle, Image.BICUBIC, expand=True)
    mask = mask.rotate(angle, Image.BICUBIC, expand=True)
    desk.paste(paper, ((size[0] - paper.width) // 2, (size[1] - paper.height) // 2), mask)
    return ImageEnhance.Brightness(desk).enhance(rng.uniform(0.88, 1.05))


DOC_TYPES = [
    ("주간 회의록", ["참석자: 김가상, 이예시, 박샘플", "안건 1. 하반기 일정 점검", "안건 2. 홍보물 시안 검토",
                "결정 사항: 시안 B안으로 진행", "담당: 박샘플 / 기한: 다음 주 금요일"]),
    ("견 적 서", ["공급자: (주)가상상사", "품목: 사무용 의자 10개", "단가: 85,000원", "합계: 850,000원", "견적 유효기간: 30일"]),
    ("아파트 관리비 안내", ["동호수: 000동 0000호", "일반관리비: 48,200원", "전기료: 31,500원", "수도료: 14,300원", "합계: 94,000원"]),
    ("가정통신문", ["학부모님 안녕하십니까.", "현장 체험 학습을 아래와 같이 실시합니다.", "장소: 예시 과학관", "준비물: 도시락, 물, 편한 신발",
               "동의서를 이번 주까지 제출해 주십시오."]),
    ("교육 수료증", ["성명: 홍길동", "과정명: 생성형 AI 활용 기초", "위 사람은 본 과정을 성실히 이수하였기에", "이 증서를 수여합니다.", "예시교육원장"]),
]


def draw_document(i, dt):
    title, lines = DOC_TYPES[i % len(DOC_TYPES)]
    img = Image.new("RGB", (800, 1100), (253, 252, 248))
    d = ImageDraw.Draw(img)
    d.text((400, 110), title, font=font(48, True), fill=(20, 20, 20), anchor="mm")
    d.line((80, 165, 720, 165), fill=(60, 60, 60), width=3)
    d.text((720, 205), f"작성일: {dt:%Y년 %m월 %d일}", font=font(22), fill=(60, 60, 60), anchor="rm")
    d.text((80, 205), f"문서번호 제{dt:%Y}-{rng.randint(10, 999)}호", font=font(22), fill=(60, 60, 60), anchor="lm")
    y = 270
    for k, line in enumerate(lines):
        d.text((90, y), line, font=font(27), fill=(30, 30, 30))
        y += rng.choice([58, 64, 70])
        if i % 2:
            d.line((90, y - 12, 710, y - 12), fill=(205, 205, 205))
    if i % 3 == 0:
        for r in range(6):
            for c in range(4):
                d.rectangle((90 + c * 155, y + 20 + r * 46, 245 + c * 155, y + 66 + r * 46), outline=(120, 120, 120))
                d.text((102 + c * 155, y + 30 + r * 46), "구분" if r == 0 else str(rng.randint(1, 99)),
                       font=font(20), fill=(70, 70, 70))
    d.ellipse((600, 960, 690, 1050), outline=(200, 40, 40), width=4)
    d.text((645, 1005), "인", font=font(38, True), fill=(200, 40, 40), anchor="mm")
    return on_desk(img)


SHOPS = ["예시마트 중앙점", "가상커피 1호점", "샘플분식", "더미서점", "테스트약국"]
GOODS = ["아메리카노", "우유 1L", "식빵", "김밥", "라면", "사과 1봉", "노트", "볼펜", "샌드위치", "비타민", "생수 2L", "과자"]


def draw_receipt(i, dt):
    items = rng.sample(GOODS, rng.randint(3, 8))
    img = Image.new("RGB", (440, 470 + len(items) * 40), (250, 250, 246))
    d = ImageDraw.Draw(img)
    ink = (45, 45, 50)
    d.text((220, 50), SHOPS[i % len(SHOPS)], font=font(32, True), fill=ink, anchor="mm")
    d.text((220, 95), "[ 영 수 증 ]", font=font(24), fill=ink, anchor="mm")
    d.text((24, 130), f"판매일시 {dt:%Y-%m-%d %H:%M}", font=font(20), fill=ink)
    d.text((24, 160), "전화 02-000-0000", font=font(20), fill=ink)
    d.text((24, 190), "-" * 44, font=font(20), fill=ink)
    y, total = 222, 0
    for g in items:
        price = rng.randrange(1000, 15000, 100)
        total += price
        d.text((24, y), g, font=font(22), fill=ink)
        d.text((416, y), f"{price:,}", font=font(22), fill=ink, anchor="ra")
        y += 40
    d.text((24, y), "-" * 44, font=font(20), fill=ink)
    d.text((24, y + 32), "합계", font=font(30, True), fill=ink)
    d.text((416, y + 32), f"{total:,}원", font=font(30, True), fill=ink, anchor="ra")
    d.text((24, y + 82), "카드 ****-****-****-0000", font=font(20), fill=ink)
    x = 60
    while x < 380:
        w = rng.randint(2, 6)
        d.rectangle((x, y + 125, x + w, y + 180), fill=ink)
        x += w + rng.randint(2, 6)
    d.text((220, y + 208), "이용해 주셔서 감사합니다", font=font(20), fill=ink, anchor="mm")
    return on_desk(img)


FLYERS = [("가을맞이 대바겐세일", "전 품목 최대 {}% 할인"), ("헬스장 신규 오픈", "3개월 등록 시 {}% 할인"),
          ("영어회화 무료 체험", "수강료 {}% 환급 이벤트"), ("치킨 배달 이벤트", "첫 주문 {}% 할인 쿠폰"),
          ("아파트 분양 안내", "계약금 {}% 무이자 혜택")]


def draw_flyer(i, dt):
    w, h = rng.choice([(800, 1024), (1024, 768), (900, 900)])
    c1, c2, c3 = ([rng.randint(0, 255) for _ in range(3)], [rng.randint(0, 255) for _ in range(3)],
                  rng.choice([(255, 230, 0), (255, 255, 255), (255, 80, 60)]))
    t = np.linspace(0, 1, h)[:, None, None]
    grad = np.broadcast_to(np.array(c1) * (1 - t) + np.array(c2) * t, (h, w, 3)) * 0.75
    img = Image.fromarray(grad.astype("uint8"))
    d = ImageDraw.Draw(img)
    for _ in range(rng.randint(4, 10)):
        x, y, r = rng.randint(0, w), rng.randint(0, h), rng.randint(30, 140)
        d.ellipse((x - r, y - r, x + r, y + r), outline=c3, width=rng.randint(3, 10))
    title, sub = FLYERS[i % len(FLYERS)]
    d.rectangle((0, int(h * .2), w, int(h * .2) + 130), fill=(20, 20, 30))
    d.text((w / 2, h * .2 + 65), title, font=font(64, True), fill=c3, anchor="mm")
    cx, cy, r = w // 2, int(h * .55), 120
    pct = rng.choice([10, 20, 30, 50, 70])
    d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(220, 30, 40))
    d.text((cx, cy), f"{pct}%", font=font(84, True), fill="white", anchor="mm")
    d.text((w / 2, h * .75), sub.format(pct), font=font(40, True), fill="white", anchor="mm",
           stroke_width=3, stroke_fill="black")
    end = dt + timedelta(days=14)
    d.text((w / 2, h * .83), f"행사 기간 {dt:%Y.%m.%d} ~ {end:%Y.%m.%d}", font=font(30), fill="white",
           anchor="mm", stroke_width=2, stroke_fill="black")
    d.text((w / 2, h * .92), "문의 1500-0000 (가상 광고)", font=font(28), fill="white", anchor="mm",
           stroke_width=2, stroke_fill="black")
    return img


CHAT = ["오늘 몇 시에 만날까?", "6시 어때?", "좋아! 역 앞에서 봐", "사진 보내줘~", "방금 보냈어", "저녁 뭐 먹지", "국수 먹자",
        "회의 자료 확인했어?", "응 잘 봤어", "내일 비 온대", "우산 챙겨야겠다", "도착하면 연락해"]


def draw_screenshot(i, dt):
    w, h = 540, 1170
    dark = rng.random() < 0.4
    bg, fg = ((24, 24, 28), (235, 235, 235)) if dark else ((245, 246, 248), (25, 25, 25))
    img = Image.new("RGB", (w, h), bg)
    d = ImageDraw.Draw(img)
    d.text((24, 14), f"{dt:%H:%M}", font=font(22, True), fill=fg)
    d.text((w - 24, 14), f"LTE  {rng.randint(15, 100)}%", font=font(20), fill=fg, anchor="ra")
    kind = i % 3
    if kind == 0:  # 채팅
        d.text((w / 2, 75), "예시 채팅방", font=font(28, True), fill=fg, anchor="mm")
        d.text((w / 2, 125), f"{dt:%Y년 %m월 %d일}", font=font(18), fill=(140, 140, 140), anchor="mm")
        y = 165
        for msg in rng.sample(CHAT, 9):
            tw = d.textlength(msg, font=font(23)) + 36
            mine = rng.random() < 0.5
            x = w - 24 - tw if mine else 24
            d.rounded_rectangle((x, y, x + tw, y + 56), 18, fill=(255, 226, 90) if mine else (215, 220, 228))
            d.text((x + 18, y + 11), msg, font=font(23), fill=(20, 20, 20))
            y += 56 + rng.randint(18, 48)
        d.rounded_rectangle((20, h - 90, w - 20, h - 30), 24, outline=(150, 150, 150), width=2)
    elif kind == 1:  # 날씨
        d.rectangle((0, 50, w, h), fill=rng.choice([(70, 130, 200), (90, 100, 130), (235, 150, 90)]))
        d.text((w / 2, 130), rng.choice(list(CITIES)), font=font(46, True), fill="white", anchor="mm")
        d.text((w / 2, 290), f"{rng.randint(-8, 34)}°", font=font(150, True), fill="white", anchor="mm")
        d.text((w / 2, 420), f"{dt:%m월 %d일} 오늘의 날씨", font=font(26), fill="white", anchor="mm")
        for k in range(7):
            yy = 520 + k * 80
            d.text((40, yy), f"{dt + timedelta(days=k):%m/%d}", font=font(28), fill="white")
            d.text((w / 2, yy), rng.choice(["맑음", "흐림", "비", "구름 조금"]), font=font(28), fill="white", anchor="ma")
            lo = rng.randint(-5, 18)
            d.text((w - 40, yy), f"{lo}° / {lo + rng.randint(5, 12)}°", font=font(28), fill="white", anchor="ra")
    else:  # 설정 화면
        d.text((28, 75), "설정", font=font(44, True), fill=fg)
        y = 165
        for label in rng.sample(["와이파이", "블루투스", "알림", "화면 밝기", "배터리", "저장 공간", "보안", "위치", "접근성", "정보"], 9):
            d.text((36, y + 22), label, font=font(27), fill=fg)
            on = rng.random() < 0.5
            d.rounded_rectangle((w - 110, y + 24, w - 40, y + 60), 18, fill=(60, 140, 240) if on else (160, 160, 160))
            cx = w - 58 if on else w - 92
            d.ellipse((cx - 14, y + 28, cx + 14, y + 56), fill="white")
            d.line((36, y + 90, w - 36, y + 90), fill=(130, 130, 130))
            y += 100
    return img


DRAWERS = {"document": draw_document, "receipt": draw_receipt, "flyer": draw_flyer, "screenshot": draw_screenshot}


# ---------------------------------------------------------------- 생성 단계
def make_trips(n=30):
    """날짜와 도시가 묶인 '나들이' 목록. 같은 여행 사진은 날짜·장소가 이어진다."""
    start = datetime(2021, 1, 10)
    trips = []
    for i in range(n):
        day = start + timedelta(days=i * 70 + rng.randint(0, 40))
        trips.append((day, rng.randint(1, 4), rng.choice(list(CITIES))))
    return trips


def random_moment(trip):
    day, length, _ = trip
    return day + timedelta(days=rng.randrange(length), hours=rng.randint(8, 20),
                           minutes=rng.randrange(60), seconds=rng.randrange(60))


def write_photo(name, img, scenario, dt, city):
    """EXIF 시나리오에 맞춰 사진을 저장하고 정답표용 값을 돌려준다."""
    exif, info = b"", {}
    if scenario == "exif_gps":
        lat, lon = (round(v + rng.uniform(-0.01, 0.01), 5) for v in CITIES[city])
        exif = make_exif(dt, rng.choice(CAMERAS), (lat, lon))
        info = dict(exif_date=fmt(dt), lat=lat, lon=lon, date_clue="exif", place_clue="gps")
    elif scenario == "exif_date_only":
        exif = make_exif(dt, rng.choice(CAMERAS))
        info = dict(exif_date=fmt(dt), date_clue="exif")
    elif scenario == "exif_distorted":
        wrong = DOWNLOAD_DAY + timedelta(seconds=rng.randrange(7200))
        exif = make_exif(wrong)
        info = dict(exif_date=fmt(wrong))
    (PHOTOS / name).write_bytes(jpeg_bytes(img, exif))
    # EXIF를 믿을 수 없을 때 파일명에 남은 날짜가 단서가 된다.
    if not info.get("date_clue"):
        info["date_clue"] = "filename" if name.startswith(("KakaoTalk_", "20")) else "none"
    info.setdefault("place_clue", "none")
    return info


def pick_name(scenario, dt):
    if scenario in ("exif_gps", "exif_date_only"):
        return names.img_seq() if rng.random() < 0.65 else names.samsung(dt)
    if scenario == "exif_none":
        return names.kakao(dt) if rng.random() < 0.55 else names.img_seq()
    return rng.choice([names.download, names.img_seq, lambda: names.kakao(dt)])()


def make_photos(items, trips):
    plan = [s for s, n in EXIF_PLAN.items() for _ in range(n)]
    rng.shuffle(plan)
    shots = []
    for item, scenario in zip(items, plan):
        t = rng.randrange(len(trips))
        shots.append((random_moment(trips[t]), t, item, scenario))
    shots.sort(key=lambda s: (s[0], s[2]["id"]))  # 번호가 시간순으로 붙도록
    rows = []
    for dt, t, item, scenario in tqdm(shots, desc="사진"):
        city = trips[t][2]
        name = pick_name(scenario, dt)
        info = write_photo(name, load(item), scenario, dt, city)
        r = row(filename=f"photos/{name}", scenario=scenario, original_date=fmt(dt), place=city,
                media_type="photo", kind="photo", exif_scenario=scenario, quality="ok",
                source=f"picsum:{item['id']}", **info)
        rows.append((r, item, t, dt))
    return rows


def make_drawn():
    rows = []
    for kind, n in DRAWN_PLAN.items():
        for i in range(n):
            dt = datetime(2022, 1, 1) + timedelta(days=rng.randrange(1700), hours=rng.randint(8, 21),
                                                  minutes=rng.randrange(60), seconds=rng.randrange(60))
            img = DRAWERS[kind](i, dt)
            common = dict(scenario=f"drawn_{kind}", original_date=fmt(dt), media_type="photo", kind=kind,
                          quality="ok", source="generated")
            if kind == "screenshot":
                name = names.screenshot(dt)
                img.save(PHOTOS / name, optimize=True)
                info = dict(exif_scenario="exif_none", date_clue="filename", place_clue="none")
            else:
                if kind == "flyer":
                    scenario, name = "exif_none", (names.kakao(dt) if i % 2 else names.download())
                else:
                    scenario = rng.choice(["exif_date_only", "exif_none"])
                    name = pick_name(scenario, dt)
                info = dict(write_photo(name, img, scenario, dt, None), exif_scenario=scenario)
                if info["date_clue"] == "none":
                    info["date_clue"] = "image_text"  # 이미지 속 글자에서 날짜를 읽을 수 있음
            rows.append(row(filename=f"photos/{name}", **common, **info))
    return rows


def make_duplicates(photo_rows):
    kinds = [k for k, n in DUP_PLAN.items() for _ in range(n)]
    rows = []
    for (orig, _, _, dt), kind in zip(rng.sample(photo_rows, len(kinds)), kinds):
        src = SAMPLES / orig["filename"]
        new = dict(orig, scenario=f"duplicate_{kind}", duplicate_of=orig["filename"], duplicate_type=kind)
        if kind == "copy":  # 바이트까지 동일
            name = names.claim(src.name)
            shutil.copyfile(src, PHOTOS / name)
        else:
            with Image.open(src) as im:
                exif = im.info.get("exif", b"")
                im = im.convert("RGB")
            if kind == "resize":  # 메신저로 전송된 것처럼 작아지고 EXIF가 사라짐
                name = names.kakao(dt + timedelta(minutes=rng.randint(1, 600)))
                f = rng.uniform(0.4, 0.7)
                im = im.resize((int(im.width * f), int(im.height * f)), Image.LANCZOS)
                exif = b""
                same_day = name[10:18] == dt.strftime("%Y%m%d")
                new.update(exif_scenario="exif_none", exif_date="", lat="", lon="",
                           date_clue="filename" if same_day else "duplicate", place_clue="none")
            else:  # 가장자리 3~8% 자르기, EXIF 유지
                name = names.claim(src.name)
                m = [rng.uniform(0.03, 0.08) for _ in range(4)]
                im = im.crop((int(im.width * m[0]), int(im.height * m[1]),
                              int(im.width * (1 - m[2])), int(im.height * (1 - m[3]))))
            (PHOTOS / name).write_bytes(jpeg_bytes(im, exif))
        new["filename"] = f"photos/{name}"
        rows.append(new)
    return rows


def make_low_quality(items, trips):
    rows = []
    for i, item in enumerate(items):
        t = rng.randrange(len(trips))
        dt, city = random_moment(trips[t]), trips[t][2]
        quality = "blur" if i % 2 == 0 else "dark"
        img = load(item)
        if quality == "blur":
            img = img.filter(ImageFilter.GaussianBlur(rng.uniform(7, 12)))
        else:
            arr = np.asarray(img).astype("float32") * rng.uniform(0.05, 0.11)
            arr += np.random.default_rng(rng.randrange(2 ** 32)).normal(0, 3, arr.shape)
            img = Image.fromarray(np.clip(arr, 0, 255).astype("uint8"))
        scenario = rng.choice(list(EXIF_PLAN))
        name = pick_name(scenario, dt)
        info = write_photo(name, img, scenario, dt, city)
        rows.append(row(filename=f"photos/{name}", scenario=f"low_quality_{quality}", original_date=fmt(dt),
                        place=city, media_type="photo", kind="photo", exif_scenario=scenario,
                        quality=quality, source=f"picsum:{item['id']}", **info))
    return rows


def make_people(people, photo_rows, trips):
    """인물 사진을 시간순 번호의 빈자리에 끼워 기존 사진과 섞는다."""
    rng.seed(SEED + 1)  # 앞 단계와 독립적으로 고정
    plan = [s for s, n in PEOPLE_EXIF_PLAN.items() for _ in range(n)]
    assert len(plan) == len(people)
    rng.shuffle(plan)
    away = [t for t in trips if t[2] != "서울"]
    numbered = sorted((dt, int(r["filename"][11:15])) for r, _, _, dt in photo_rows
                      if r["filename"].startswith("photos/IMG_"))
    rows, n_gps = [], 0
    for item, scenario in zip(rng.sample(people, len(people)), plan):
        trip = rng.choice(away)
        dt, city, travel = random_moment(trip), trip[2], "yes"
        if scenario == "exif_gps":
            n_gps += 1
            if n_gps > N_PEOPLE_TRAVEL:
                dt = datetime(2021, 1, 10) + timedelta(days=rng.randrange(2100), hours=rng.randint(8, 20),
                                                       minutes=rng.randrange(60), seconds=rng.randrange(60))
                city, travel = "서울", "no"
        kind = rng.random()
        if scenario in ("exif_gps", "exif_date_only"):
            style = "img" if kind < 0.65 else "samsung"
        elif scenario == "exif_none":
            style = "kakao" if kind < 0.55 else "img"
        else:
            style = "download" if kind < 1 / 3 else "img" if kind < 2 / 3 else "kakao"
        if style == "img":
            name = names.img_near(min(numbered, key=lambda x: abs(x[0] - dt))[1])
        elif style == "download":
            name = names.download()
        else:
            name = getattr(names, style)(dt)
        img = Image.open(PEOPLE_CACHE / f"{item['id']}.jpg").convert("RGB")
        img.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
        info = write_photo(name, img, scenario, dt, city)
        rows.append(row(filename=f"photos/{name}", scenario=f"person_{item['people']}", original_date=fmt(dt),
                        place=city, media_type="photo", kind="photo", exif_scenario=scenario, quality="ok",
                        source=f"{item['source']}:{item['id']}", people=item["people"], travel=travel, **info))
    return rows


def cover(img, size):
    """비율을 유지하며 size를 꽉 채우도록 자른다."""
    s = max(size[0] / img.width, size[1] / img.height)
    img = img.resize((int(img.width * s + 1), int(img.height * s + 1)), Image.LANCZOS)
    x, y = (img.width - size[0]) // 2, (img.height - size[1]) // 2
    return img.crop((x, y, x + size[0], y + size[1]))


def encode_video(path, images, seconds, size, fps=15):
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not out.isOpened():
        sys.exit("mp4 인코더를 열 수 없습니다.")
    frames = [cv2.cvtColor(np.asarray(cover(im, size)), cv2.COLOR_RGB2BGR) for im in images]
    total = int(seconds * fps)
    per, fade = total / len(frames), fps // 2
    for n in range(total):
        k = min(int(n / per), len(frames) - 1)
        pos = n - k * per
        zoom = 1 + 0.06 * pos / per  # 천천히 확대
        m = cv2.getRotationMatrix2D((size[0] / 2, size[1] / 2), 0, zoom)
        frame = cv2.warpAffine(frames[k], m, size, borderMode=cv2.BORDER_REFLECT)
        left = per - pos
        if left < fade and k + 1 < len(frames):  # 다음 사진으로 부드럽게 전환
            a = 1 - left / fade
            frame = cv2.addWeighted(frame, 1 - a, frames[k + 1], a, 0)
        out.write(frame)
    out.release()


def make_videos(photo_rows, trips):
    by_trip = {}
    for _, item, t, _ in photo_rows:
        by_trip.setdefault(t, []).append(item)
    pool = sorted(t for t, v in by_trip.items() if len(v) >= 5)
    rows = []
    for i in tqdm(range(N_VIDEOS), desc="동영상"):
        t = pool[i % len(pool)]
        dt, seconds = random_moment(trips[t]), rng.randint(5, 10)
        picks = rng.sample(by_trip[t], rng.randint(3, 5))
        style = i % 5
        if style in (0, 1):
            name = names.claim(dt.strftime("VID_%Y%m%d_%H%M%S.mp4"))
        elif style == 2:
            name = names.claim(dt.strftime("KakaoTalk_Video_%Y%m%d_%H%M%S.mp4"))
        elif style == 3:
            name = names.img_seq("mp4")
        else:
            name = names.claim(f"MOV_{rng.randint(1, 9999):04d}.mp4")
        dated = style <= 2
        images = [load(x) for x in picks]
        for size in ((640, 480), (480, 360), (320, 240)):
            encode_video(VIDEOS / name, images, seconds, size)
            if (VIDEOS / name).stat().st_size <= MAX_VIDEO_BYTES:
                break
        rows.append(row(filename=f"videos/{name}", scenario="video_dated_name" if dated else "video_no_date",
                        original_date=fmt(dt), place=trips[t][2], media_type="video", kind="video", quality="ok",
                        exif_scenario="exif_none", date_clue="filename" if dated else "none", place_clue="none",
                        source=" ".join(f"picsum:{x['id']}" for x in picks)))
    return rows


# ---------------------------------------------------------------- 정리·기록
def clean_previous():
    if not TRUTH.exists():
        return
    with TRUTH.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            p = (SAMPLES / r["filename"]).resolve()
            if p.parent in (PHOTOS.resolve(), VIDEOS.resolve()):
                p.unlink(missing_ok=True)


def write_credits(items, people):
    lines = ["# 샘플 데이터 출처", "",
             "사진은 [Lorem Picsum](https://picsum.photos)에서 받은 Unsplash 사진이며 "
             "[Unsplash 라이선스](https://unsplash.com/license)를 따른다. "
             "크기·화질 조정, EXIF 추가, 흐림·어둡게 처리, 동영상 합성 등의 변형을 했다.", "",
             "**EXIF의 날짜·GPS·카메라 정보는 시험용으로 만든 가상의 값이며 실제 촬영 정보가 아니다.**", "",
             "서류·영수증·광고 전단·스크린샷은 `scripts/make_dummy_data.py`가 직접 그린 가상의 이미지다.", "",
             "| Picsum ID | 작가 | 원본 |", "|---|---|---|"]
    lines += [f"| {x['id']} | {x['author'].replace('|', '/')} | {x['url']} |"
              for x in sorted(items, key=lambda x: int(x["id"]))]
    lines += ["", "## 인물 사진", "",
              "[Openverse](https://openverse.org) API에서 찾은 [CC0](https://creativecommons.org/publicdomain/zero/1.0/) "
              "사진이다. 등장인물은 EXIF에 적힌 장소·날짜와 아무 관련이 없다.", "",
              "| 구분 | 제목 | 작가 | 라이선스 | 원본 |", "|---|---|---|---|---|"]
    lines += [f"| {'단독' if x['people'] == 'single' else '단체'} | {(x['title'] or '-').replace('|', '/')} "
              f"| {(x['creator'] or '-').replace('|', '/')} | {x['license'].upper()} | {x['page']} |" for x in people]
    CREDITS.write_text("\n".join(lines) + "\n", encoding="utf-8")


def report(rows):
    counts, sizes = {}, {}
    for r in rows:
        counts[r["scenario"]] = counts.get(r["scenario"], 0) + 1
        sizes[r["scenario"]] = sizes.get(r["scenario"], 0) + (SAMPLES / r["filename"]).stat().st_size
    print(f"\n{'시나리오':<24}{'개수':>6}{'MB':>9}")
    for s in counts:
        print(f"{s:<26}{counts[s]:>6}{sizes[s] / 1e6:>9.1f}")
    print(f"{'합계':<25}{len(rows):>6}{sum(sizes.values()) / 1e6:>9.1f}")


def main():
    for p in (PHOTOS, VIDEOS):
        p.mkdir(parents=True, exist_ok=True)
    items = get_picsum(N_PHOTOS + N_LOWQ)
    people = get_people()
    clean_previous()
    trips = make_trips()
    photos = make_photos(items[:N_PHOTOS], trips)
    rows = [p[0] for p in photos]
    rows += make_drawn()
    rows += make_duplicates(photos)
    # 저화질 사진은 다른 원본으로 만들어 중복 평가와 섞이지 않게 한다.
    rows += make_low_quality(items[N_PHOTOS:], trips)
    rows += make_videos(photos, trips)
    rows += make_people(people, photos, trips)
    with TRUTH.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    write_credits(items, people)
    report(rows)


if __name__ == "__main__":
    main()
