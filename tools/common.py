"""여러 도구가 함께 쓰는 도우미. 원본 파일은 읽기만 한다."""
import hashlib
import re
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "output"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff", ".heic", ".heif"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".3gp", ".webm"}

_NAME_DATE = re.compile(r"(?<!\d)((?:19|20)\d{2})[-_.]?(\d{2})[-_.]?(\d{2})(?:[-_ T]?(\d{2})[-_.]?(\d{2})[-_.]?(\d{2})\d{0,3})?(?!\d)")


def resolve(path):
    """상대 경로는 프로젝트 폴더 기준으로 해석한다."""
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def show(path):
    """결과에 적을 경로. 프로젝트 안이면 상대 경로로 줄인다."""
    p = Path(path)
    return p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else p.as_posix()


def media_type(path):
    ext = Path(path).suffix.lower()
    return "photo" if ext in IMAGE_EXTS else "video" if ext in VIDEO_EXTS else None


def list_media(folder):
    base = resolve(folder)
    if not base.is_dir():
        raise NotADirectoryError(f"폴더가 없습니다: {folder}")
    return sorted((p for p in base.rglob("*") if p.is_file() and media_type(p)), key=lambda p: p.as_posix())


def filename_date(name):
    """파일명 속 날짜를 'YYYY-MM-DD[ HH:MM:SS]'로 돌려준다. 없거나 말이 안 되면 None."""
    for m in _NAME_DATE.finditer(Path(name).stem):
        y, mo, d, h, mi, s = m.groups()
        try:
            if h:
                return datetime(int(y), int(mo), int(d), int(h), int(mi), int(s)).strftime("%Y-%m-%d %H:%M:%S")
            return datetime(int(y), int(mo), int(d)).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None


def open_rgb(path):
    """회전 정보를 반영한 RGB 이미지를 메모리에 연다."""
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def save_preview(img, dest, max_side, quality=80):
    """EXIF(GPS 등) 없이 작은 JPEG로 저장한다. 원본보다 키우지는 않는다."""
    img = img.copy()
    img.thumbnail((max_side, max_side), Image.LANCZOS)
    img.info.clear()
    dest.parent.mkdir(parents=True, exist_ok=True)
    img.save(dest, "JPEG", quality=quality)
    return img.size


def preview_name(path, suffix=""):
    """다른 폴더의 같은 이름 파일과 겹치지 않도록 경로 해시를 붙인다."""
    digest = hashlib.sha1(Path(path).resolve().as_posix().encode("utf-8")).hexdigest()[:10]
    return f"{Path(path).stem}_{digest}{suffix}.jpg"


def for_each(paths, fn):
    """파일 하나가 잘못되어도 나머지는 처리하고, 실패한 파일은 error로 알린다."""
    results = []
    for path in paths:
        try:
            p = resolve(path)
            if not p.is_file():
                raise FileNotFoundError("파일이 없습니다")
            results.append({"path": show(p), **fn(p)})
        except Exception as e:  # 깨진 파일 등 어떤 오류든 에이전트에게 알린다
            results.append({"path": str(path), "error": f"{type(e).__name__}: {e}"})
    return results


def schema(name, description, properties, required):
    return {"name": name, "description": description,
            "input_schema": {"type": "object", "properties": properties, "required": required,
                             "additionalProperties": False}}


PATHS = {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 100,
         "description": "파일 경로 목록(최대 100개). scan_folder가 준 path를 그대로 쓴다."}
