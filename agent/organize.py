"""organize_files와 make_upload_package: 결과를 output/에 복사하고 업로드 패키지를 만든다. 원본은 읽기만 한다."""
import hashlib
import html
import json
import re
import shutil
from collections import Counter
from pathlib import Path
from urllib.parse import quote

from tools.common import resolve

# 웹 갤러리가 카테고리를 알아보는 값. 화면에 보이는 이름(category_name)은 나중에 바꿔도 되지만 이 값은 바꾸지 않는다.
CATEGORY_IDS = {"여행": "travel", "일상": "daily", "문서": "document", "광고": "ad", "스크린샷": "screenshot",
                "기타": "etc"}

_RESERVED = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(1, 10))}


def safe(name):
    """폴더 이름으로 쓸 수 있게 다듬는다. 경로 이탈(..)과 Windows 금지 문자를 막는다."""
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "·", str(name)).strip(" .")[:40].strip(" .")
    return "기타" if not name or name.lower() in _RESERVED else name


def date_parts(date, depth):
    if not date:
        return ["날짜미상"]
    return date.split("-")[:{"year": 1, "month": 2, "day": 3}[depth]]


def target_folder(a, opts):
    parts = [safe(a["theme"]), safe(a["subtopic"])]
    if opts["fine_class"] and safe(a["fine_class"]) not in parts:
        parts.append(safe(a["fine_class"]))
    return "/".join(parts + date_parts(a["date"], opts["date_depth"]))


def plan(files, opts):
    """파일별 목적지를 정한다. (할 일, 여행이 아니라 뺀 파일, 아직 분류되지 않은 파일)"""
    todo, skipped, unplaced, used = [], [], [], set()
    for f in files.values():
        if f["status"] in ("review", "duplicate"):
            folder = f"_review/{safe(f['review_category'])}"
        elif not f.get("analysis"):
            unplaced.append(f["id"])
            continue
        elif opts["travel_only"] and not f["analysis"]["is_travel"]:
            skipped.append(f["id"])
            continue
        else:
            folder = target_folder(f["analysis"], opts)
        stem, ext, n = Path(f["name"]).stem, Path(f["name"]).suffix, 1
        dest = f"{folder}/{f['name']}"
        while dest.lower() in used:  # 다른 폴더에서 온 같은 이름
            n += 1
            dest = f"{folder}/{stem}_{n}{ext}"
        used.add(dest.lower())
        todo.append((f["id"], dest))
    return todo, skipped, unplaced


def copy_all(todo, files, out):
    if out.exists():
        shutil.rmtree(out)  # 이 실행이 만든 이전 결과만 지운다
    for fid, dest in todo:
        src, dst = resolve(files[fid]["path"]), out / dest
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        if dst.stat().st_size != src.stat().st_size:
            raise OSError(f"복사 확인 실패: {dest}")


def tree(dests):
    """폴더별 파일 수를 트리 글로 만든다."""
    counts = Counter()
    for d in dests:
        parts = d.split("/")[:-1]
        for i in range(1, len(parts) + 1):
            counts["/".join(parts[:i])] += 1
    return "\n".join(f"{'  ' * k.count('/')}{k.rsplit('/', 1)[-1]}/ ({n})" for k, n in sorted(counts.items()))


STYLE = ("body{font-family:sans-serif;margin:24px;background:#fafafa;color:#222}"
         ".g{display:grid;grid-template-columns:repeat(auto-fill,minmax(160px,1fr));gap:12px}"
         "figure{margin:0;position:relative}img{width:100%;height:140px;object-fit:cover;border-radius:6px}"
         "figcaption{font-size:12px;padding:4px 0}a{color:inherit;text-decoration:none}small{color:#888}"
         ".v{position:absolute;left:8px;top:6px;color:#fff}")


def make_package(files, out):
    """주제별 upload_manifest.json과 미리보기 index.html. 검토로 보낸 파일은 넣지 않는다."""
    pkg = out / "upload_package"
    if pkg.exists():
        shutil.rmtree(pkg)
    (pkg / "thumbs").mkdir(parents=True)
    themes = {}
    for f in files.values():
        if f.get("dest") and not f["dest"].startswith("_review/"):
            themes.setdefault(f["dest"].split("/")[0], []).append(f)
    sections = []
    for theme, items in sorted(themes.items()):
        cid = CATEGORY_IDS[theme]
        entries, cards = [], []
        for f in items:
            a, thumb, copied = f["analysis"], f"thumbs/{f['id']}.jpg", out / f["dest"]
            shutil.copyfile(resolve(f["previews"][0]), pkg / thumb)
            entries.append({"id": f["id"], "file": f["dest"], "original_name": f["name"],
                            "media_type": f["media_type"], "thumbnail": thumb, "category_id": cid,
                            "subtopic": a["subtopic"], "fine_class": a["fine_class"], "travel": a["is_travel"],
                            "date": a["date"], "date_basis": a["date_basis"], "date_confidence": a["date_confidence"],
                            "place": a["place"], "size_bytes": copied.stat().st_size,
                            "sha256": hashlib.sha256(copied.read_bytes()).hexdigest(),
                            # GPS와 내용이 어긋난 파일에만 있다. 장소는 GPS를 따랐고, 값은 어긋난 이유다
                            **({"conflict": a["conflict"]} if a.get("conflict") else {})})
            caption = html.escape(" · ".join(x for x in (a["subtopic"], a["date"] or "날짜미상", a["place"]) if x))
            play = '<b class="v">▶</b>' if f["media_type"] == "video" else ""
            cards.append(f'<a href="../{quote(f["dest"])}"><figure>{play}<img loading="lazy" src="{thumb}" '
                         f'alt="{html.escape(f["name"])}"><figcaption>{caption}</figcaption></figure></a>')
        (pkg / theme).mkdir()
        (pkg / theme / "upload_manifest.json").write_text(
            json.dumps({"category_id": cid, "category_name": theme, "count": len(entries), "files": entries}, ensure_ascii=False, indent=1),
            encoding="utf-8")
        sections.append(f"<h2>{html.escape(theme)} <small>{len(items)}</small></h2><div class='g'>{''.join(cards)}</div>")
    (pkg / "index.html").write_text(
        "<!DOCTYPE html><html lang='ko'><meta charset='utf-8'><meta name='viewport' content='width=device-width'>"
        f"<title>업로드 미리보기</title><style>{STYLE}</style><h1>업로드 미리보기</h1>{''.join(sections)}</html>",
        encoding="utf-8")
    return {t: len(v) for t, v in themes.items()}
