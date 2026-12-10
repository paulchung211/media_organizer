"""지휘 모델이 부르는 도구. tools/의 순수 함수를 실행 상태(Run)와 이어 준다.

파일은 짧은 id(f001)로 부르고 세부 정보는 state.json에 쌓는다. 파일이 수백 개여도 모델에게는
요약과 예외만 돌려줘 토큰을 아낀다.
"""
import json
import random
from collections import Counter
from pathlib import Path

from tools.assess_quality import assess_quality
from tools.common import list_media, media_type, resolve, schema, show
from tools.find_duplicates import find_duplicates
from tools.make_thumbnail import make_thumbnail
from tools.read_metadata import read_metadata
from tools.video_keyframes import video_keyframes

from . import organize
from .analyze import CONFIDENCE, DATE_BASIS, DATE_RE, FINE, PLACE_BASIS, THEMES, analyze_files


def _meta(f, key):
    return (f.get("meta") or {}).get(key)


def _class(f):
    a = f.get("analysis")
    return f"{a['theme']}/{a['subtopic']}" if a else None


SELECTORS = {
    "all": lambda f: True,
    "photos": lambda f: f["media_type"] == "photo",
    "videos": lambda f: f["media_type"] == "video",
    "unanalyzed": lambda f: not f.get("analysis"),
    "analyzed": lambda f: bool(f.get("analysis")),
    "date_missing": lambda f: _meta(f, "date_reliability") == "missing",
    "date_suspect": lambda f: _meta(f, "date_reliability") == "suspect",
    "date_unknown": lambda f: bool(f.get("analysis")) and not f["analysis"]["date"],
    "poor_quality": lambda f: any((f.get("quality") or {}).get(k) for k in ("is_dark", "is_blurry")),
    "low_confidence": lambda f: bool(f.get("analysis")) and f["analysis"]["confidence"] == "low",
    "pending": lambda f: f["status"] == "pending",
    "review": lambda f: f["status"] in ("review", "duplicate"),
}
FILES = {"type": "array", "items": {"type": "string"}, "minItems": 1,
         "description": "파일 id(예: f001) 목록. id 대신 묶음 이름도 쓸 수 있다: " + ", ".join(SELECTORS) + ". 'class:주제/소주제'(예: class:일상/도시)는 그 분류의 파일 전체"}


def tool(name, description, properties=None, required=()):
    """모든 도구에 reason을 붙여 왜 그 행동을 골랐는지 로그에 남게 한다."""
    props = {"reason": {"type": "string", "description": "지금 이 행동을 하는 이유 한 문장(로그에 기록됨)"},
             **(properties or {})}
    return schema(name, description, props, ["reason", *required])


def items_of(properties):
    return {"type": "array", "minItems": 1, "items": {"type": "object", "properties": properties,
                                                      "required": list(properties), "additionalProperties": False}}


OPTIONS = {"date_depth": {"type": "string", "enum": ["year", "month", "day"]},
           "fine_class": {"type": "boolean"}, "travel_only": {"type": "boolean"}}
CHANGE = {"theme": {"type": "string", "enum": THEMES}, "subtopic": {"type": "string"},
          "fine_class": {"type": "string", "enum": FINE}, "is_travel": {"type": "boolean"},
          "date": {"type": ["string", "null"], "description": "YYYY, YYYY-MM, YYYY-MM-DD 또는 null(모름)"},
          "date_basis": {"type": "string", "enum": DATE_BASIS}, "date_confidence": {"type": "string", "enum": CONFIDENCE},
          "place": {"type": ["string", "null"]}, "place_basis": {"type": "string", "enum": PLACE_BASIS},
          "confidence": {"type": "string", "enum": CONFIDENCE}}

SCHEMAS = [
    tool("scan_folder", "입력 폴더의 사진·동영상을 조사해 각 파일에 id를 붙이고 목록을 돌려준다."),
    tool("read_metadata", "EXIF 날짜·GPS·카메라와 날짜 신뢰도(normal/missing/suspect)를 읽어 저장하고 요약을 돌려준다. "
         "suspect는 규칙에 따른 의심일 뿐 확정이 아니다. 의심 파일들의 날짜가 한 날에 몰려 있으면 다운로드한 날일 가능성이 크다.",
         {"files": FILES}, ["files"]),
    tool("find_duplicates", "중복 '후보' 묶음을 찾는다. exact는 바이트까지 같고, similar는 pHash가 비슷할 뿐이라 특히 서류·영수증·"
         "스크린샷은 서로 다른 것이 묶이기 쉽다. similar는 make_thumbnail로 직접 본 뒤 mark_duplicates로 판단을 기록한다.",
         {"max_distance": {"type": "integer", "minimum": 0, "maximum": 20, "description": "pHash 최대 거리. 기본 12"}}),
    tool("assess_quality", "사진의 흐림·어두움을 재고 기준을 넘은 파일을 알려준다.", {"files": FILES}, ["files"]),
    tool("make_thumbnail", "사진 미리보기를 만들어 네가 직접 본다. 중복 판단이나 애매한 분류를 확인할 때 쓴다. 한 번에 최대 12장.",
         {"files": FILES}, ["files"]),
    tool("video_keyframes", "동영상 대표 프레임 3장씩을 뽑아 네가 직접 본다. 한 번에 최대 4개.", {"files": FILES}, ["files"]),
    tool("analyze_images", "저렴한 시각 모델이 파일마다 내용을 보고 주제·소주제·세분류·여행 여부·날짜·장소와 근거를 정해 저장한다. "
         "동영상도 된다. 메타데이터와 화질 정보가 이미 저장돼 있으면 함께 참고하므로 그 뒤에 부르는 것이 정확하다. "
         "이미 분석한 파일은 건너뛴다(force=true면 다시 분석).",
         {"files": FILES, "force": {"type": "boolean"}}, ["files"]),
    tool("list_files", "저장된 파일 정보와 분류 결과를 자세히 본다. 한 번에 최대 100개이며 offset으로 이어 본다.",
         {"files": FILES, "offset": {"type": "integer", "minimum": 0}}, ["files"]),
    tool("update_classification", "분류 결과를 고친다. 소주제 이름을 통일하거나, 날짜·주제 판단을 바로잡을 때 쓴다. "
         "set에 넣은 항목만 바뀐다.",
         {"changes": items_of({"files": FILES, "set": {"type": "object", "properties": CHANGE,
                                                       "additionalProperties": False},
                               "why": {"type": "string", "description": "고치는 근거"}})}, ["changes"]),
    tool("mark_duplicates", "중복 판단을 확정해 기록한다. keep은 남길 파일, duplicates는 _review/중복으로 보낼 파일(삭제하지 않음). "
         "중복이 아니라고 판단한 묶음은 부르지 않아도 된다.",
         {"groups": items_of({"keep": {"type": "string"},
                              "duplicates": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                              "why": {"type": "string"}})}, ["groups"]),
    tool("send_to_review", "사람이 봐야 할 애매한 파일을 _review/<category>/로 보내도록 표시하고 이유를 기록한다.",
         {"items": items_of({"files": FILES,
                             "category": {"type": "string", "description": "짧은 폴더명. 예: 화질불량, 분류불확실"},
                             "why": {"type": "string", "description": "파일을 보낸 구체적 이유"}})}, ["items"]),
    tool("organize_files", "저장된 분류대로 output/에 복사한다(원본은 그대로). 폴더 옵션을 안 주면 config를 따른다. "
         "아직 분류되지 않은 파일이 있으면 알려준다. 다시 부르면 처음부터 다시 정리한다.", OPTIONS),
    tool("make_upload_package", "정리된 결과로 주제별 upload_manifest.json과 미리보기 HTML을 만든다. organize_files 다음에 부른다."),
]
_SPECS = {s["name"]: s["input_schema"] for s in SCHEMAS}


class ToolError(Exception):
    pass


class Toolbox:
    def __init__(self, run, llm):
        self.run, self.llm = run, llm

    def call(self, name, args):
        if name not in _SPECS:
            raise ToolError(f"없는 도구입니다: {name}")
        spec = _SPECS[name]
        extra, missing = set(args) - set(spec["properties"]), set(spec["required"]) - set(args)
        if extra or missing:
            raise ToolError(f"잘못된 입력: 알 수 없는 항목 {sorted(extra)}, 빠진 항목 {sorted(missing)}")
        return getattr(self, name)(**{k: v for k, v in args.items() if k != "reason"})

    # ------------------------------------------------ 도우미
    def pick(self, names):
        if not self.run.files:
            raise ToolError("먼저 scan_folder를 호출하세요")
        out = {}
        for n in names:
            if n in self.run.files:
                out[n] = self.run.files[n]
            elif n in SELECTORS:
                out.update({k: f for k, f in self.run.files.items() if SELECTORS[n](f)})
            elif n.startswith("class:"):
                got = {k: f for k, f in self.run.files.items() if _class(f) == n[6:]}
                if not got:
                    raise ToolError(f"그런 분류의 파일이 없습니다: {n}")
                out.update(got)
            else:
                raise ToolError(f"없는 파일 id 또는 묶음 이름입니다: {n}")
        return list(out.values())

    def _decide(self, f, kind, why, **detail):
        self.run.log("decision", file=f["id"], name=f["name"], kind=kind, why=why, **detail)

    def _previews(self, f):
        """미리보기를 만들어 f['previews']에 둔다. 실패하면 이유를 돌려준다."""
        if f.get("previews") and all(resolve(p).exists() for p in f["previews"]):
            return None
        folder = self.run.dir / "previews"
        try:
            if f["media_type"] == "video":
                f["previews"] = [x["image"] for x in video_keyframes(f["path"], out_dir=folder)["frames"]]
            else:
                r = make_thumbnail([f["path"]], out_dir=folder)["files"][0]
                if "error" in r:
                    return r["error"]
                f["previews"] = [r["thumbnail"]]
        except Exception as e:
            return f"{type(e).__name__}: {e}"
        return None

    def _show_images(self, files, kind, limit):
        wrong = [f["id"] for f in files if f["media_type"] != kind]
        if wrong:
            raise ToolError(f"{kind}가 아닌 파일이 있습니다: {wrong[:10]}")
        if len(files) > limit:
            raise ToolError(f"한 번에 최대 {limit}개입니다(요청 {len(files)}개)")
        content = []
        for f in files:
            err = self._previews(f)
            content.append({"type": "text", "text": f"{f['id']} {f['name']}" + (f" - 열 수 없음: {err}" if err else "")})
            if not err:
                content += [{"type": "image_ref", "path": p} for p in f["previews"]]
        return content or [{"type": "text", "text": "해당 파일 없음"}]

    def _merge(self, files, results, key):
        """도구 결과를 파일에 저장하고 실패 목록을 돌려준다."""
        errors = {}
        for f, r in zip(files, results):
            if "error" in r:
                errors[f["id"]] = r["error"]
            else:
                f[key] = {k: v for k, v in r.items() if k != "path"}
        return errors

    # ------------------------------------------------ 조사
    def scan_folder(self):
        d = self.run.data
        if not self.run.files:
            paths = list_media(d["input"])
            if d.get("only"):  # --files로 고른 파일만
                wanted = set(d["only"])
                paths = [p for p in paths if show(p) in wanted]
                if len(paths) != len(wanted):
                    raise ToolError(f"목록의 파일 {len(wanted)}개 중 {len(paths)}개만 입력 폴더에 있습니다")
            if d["sample"] and d["sample"] < len(paths):
                paths = sorted(random.Random(d["seed"]).sample(paths, d["sample"]), key=lambda p: p.as_posix())
            for i, p in enumerate(paths, 1):
                fid = f"f{i:03d}"
                self.run.files[fid] = {"id": fid, "path": show(p), "name": p.name, "media_type": media_type(p),
                                       "size_bytes": p.stat().st_size, "status": "pending"}
        fs = list(self.run.files.values())
        return {"total": len(fs), "by_type": dict(Counter(f["media_type"] for f in fs)),
                "total_mb": round(sum(f["size_bytes"] for f in fs) / 1e6, 1),
                "files": " | ".join(f"{f['id']} {f['name']}" for f in fs[:100]),
                "note": None if len(fs) <= 100 else "100개만 표시. 나머지는 list_files로 볼 수 있음"}

    def read_metadata(self, files):
        fs = self.pick(files)
        errors = self._merge(fs, read_metadata([f["path"] for f in fs])["files"], "meta")
        ok = [f for f in fs if f.get("meta")]
        suspect = [f for f in ok if _meta(f, "date_reliability") == "suspect"]
        missing = [f for f in ok if _meta(f, "date_reliability") == "missing"]
        return {"date_reliability": {"normal": len(ok) - len(suspect) - len(missing), "suspect": len(suspect),
                                     "missing": len(missing)},
                "suspect_exif_days": dict(Counter((_meta(f, "exif_date") or "형식오류")[:10] for f in suspect)),
                "suspect": [f"{f['id']} {f['name']}: {'; '.join(_meta(f, 'reliability_reasons'))}" for f in suspect[:50]],
                "missing": " ".join(f["id"] for f in missing[:100]),
                "missing_but_filename_has_date": sum(bool(_meta(f, "filename_date")) for f in missing),
                "cities": dict(Counter(_meta(f, "city") for f in ok if _meta(f, "city"))),
                "no_gps": sum(not _meta(f, "gps") for f in ok), "errors": errors}

    def find_duplicates(self, max_distance=12):
        ids = {f["path"]: f["id"] for f in self.pick(["all"])}
        r = find_duplicates(None, max_distance, [resolve(p) for p in ids])
        groups = []
        for g in r["groups"]:
            out = {"type": g["type"], "files": []}
            for x in g["files"]:
                f = self.run.files[ids[x["path"]]]
                px = {"px": f"{x['width']}x{x['height']}"} if "width" in x else {}
                out["files"].append({"id": f["id"], "name": f["name"], "kb": x["size_bytes"] // 1024, **px})
            if "pairs" in g:
                out["pairs"] = [f"{ids[p['a']]}-{ids[p['b']]}:{p['distance']}" for p in g["pairs"][:20]]
            groups.append(out)
        self.run.data["dup_candidates"] = groups
        return {"groups": groups, "errors": r["errors"]}

    def assess_quality(self, files):
        fs = [f for f in self.pick(files) if f["media_type"] == "photo"]
        errors = self._merge(fs, assess_quality([f["path"] for f in fs])["files"], "quality")
        ok = [f for f in fs if f.get("quality")]
        return {"checked": len(ok),
                "dark": {f["id"]: f["quality"]["dark_score"] for f in ok if f["quality"]["is_dark"]},
                "blurry": {f["id"]: f["quality"]["blur_score"] for f in ok if f["quality"]["is_blurry"]},
                "errors": errors}

    def make_thumbnail(self, files):
        return self._show_images(self.pick(files), "photo", 12)

    def video_keyframes(self, files):
        return self._show_images(self.pick(files), "video", 4)

    # ------------------------------------------------ 분석과 판단
    def analyze_images(self, files, force=False):
        todo, errors = [], {}
        for f in self.pick(files):
            if f.get("analysis") and not force:
                continue
            if not f.get("meta"):
                self.read_metadata([f["id"]])
            err = self._previews(f)
            if err:
                errors[f["id"]] = err
            else:
                todo.append(f)

        def store(got):
            for fid, a in got.items():
                f = self.run.files[fid]
                f["analysis"] = a
                self._decide(f, "analysis", a["reason"], **{k: v for k, v in a.items() if k != "reason"})
            self.run.save()

        for f in analyze_files(self.llm, todo, store):
            errors[f["id"]] = "시각 모델이 분석하지 못함"
        done = [f for f in todo if f["id"] not in errors]
        an = [f["analysis"] for f in done]
        return {"analyzed": len(done), "themes": dict(Counter(f"{a['theme']}/{a['subtopic']}" for a in an)),
                "fine_class": dict(Counter(a["fine_class"] for a in an)),
                "date_basis": dict(Counter(a["date_basis"] for a in an)),
                "low_confidence": {f["id"]: f["analysis"]["reason"] for f in done
                                   if f["analysis"]["confidence"] == "low"},
                "date_unknown": [f["id"] for f in done if not f["analysis"]["date"]], "errors": errors}

    def list_files(self, files, offset=0):
        fs = self.pick(files)
        rows = []
        for f in fs[offset:offset + 100]:
            a = f.get("analysis") or {}
            row = {"id": f["id"], "name": f["name"], "status": f["status"], "exif": _meta(f, "exif_date"),
                   "reliability": _meta(f, "date_reliability"), "name_date": _meta(f, "filename_date"),
                   "city": _meta(f, "city"), "review": f.get("review_reason")}
            if a:
                row.update({"class": f"{a['theme']}/{a['subtopic']}/{a['fine_class']}",
                            "date": f"{a['date']} ({a['date_basis']}, {a['date_confidence']})", "place": a["place"],
                            "travel": a["is_travel"], "confidence": a["confidence"], "seen": a.get("seen"), "why": a["reason"]})
            rows.append({k: v for k, v in row.items() if v is not None})
        end = offset + len(rows)
        return {"total": len(fs), "files": rows, "next_offset": end if end < len(fs) else None}

    def update_classification(self, changes):
        checked = []
        for c in changes:  # 하나라도 잘못되면 아무것도 바꾸지 않는다
            new, fs = dict(c["set"]), self.pick(c["files"])
            bad = set(new) - set(CHANGE)
            bad |= {f"{k}={v}" for k, v in new.items() if k in CHANGE and "enum" in CHANGE[k] and v not in CHANGE[k]["enum"]}
            if new.get("date") and not DATE_RE.match(new["date"]):
                bad.add(f"date={new['date']}")
            if bad:
                raise ToolError(f"바꿀 수 없는 값입니다: {sorted(bad)}")
            lacking = [f["id"] for f in fs if not f.get("analysis")]
            if lacking:
                raise ToolError(f"아직 분석하지 않은 파일입니다: {lacking[:10]}")
            if "date" in new and not new["date"]:
                new.update(date=None, date_basis="none", date_confidence="low")
            checked.append((fs, new, c["why"]))
        for fs, new, why in checked:
            for f in fs:
                before = {k: f["analysis"].get(k) for k in new}
                f["analysis"].update(new)
                self._decide(f, "update", why, before=before, after=new)
        return {"updated": sum(len(fs) for fs, _, _ in checked)}

    def _set_aside(self, f, status, category, why):
        f.update(status=status, review_category=category, review_reason=why)
        self._decide(f, status, why, category=category)

    def mark_duplicates(self, groups):
        for g in groups:
            unknown = [x for x in [g["keep"], *g["duplicates"]] if x not in self.run.files]
            if unknown:
                raise ToolError(f"없는 파일 id입니다: {unknown}")
        dropped = {x for g in groups for x in g["duplicates"]}
        dropped |= {f["id"] for f in self.run.files.values() if f["status"] == "duplicate"}
        clash = [g["keep"] for g in groups if g["keep"] in dropped]
        if clash:  # 남길 파일이 다른 묶음에서 중복으로 빠지면 둘 다 사라진다
            raise ToolError(f"남길 파일이 중복으로도 지정되었습니다: {clash}")
        for g in groups:
            for x in g["duplicates"]:
                self._set_aside(self.run.files[x], "duplicate", "중복",
                                f"{self.run.files[g['keep']]['name']}의 중복: {g['why']}")
        self.run.data["dup_decisions"] += groups
        return {"total_marked": len(dropped)}

    def send_to_review(self, items):
        checked = [(self.pick(i["files"]), i) for i in items]
        sent = 0
        for fs, i in checked:
            for f in fs:
                if f["status"] != "duplicate":
                    self._set_aside(f, "review", i["category"], i["why"])
                    sent += 1
        return {"sent": sent}

    # ------------------------------------------------ 결과 만들기
    def organize_files(self, **options):
        self.pick(["all"])
        opts = {k: options.get(k, self.run.config[k]) for k in OPTIONS}
        if opts["date_depth"] not in OPTIONS["date_depth"]["enum"]:
            raise ToolError("date_depth는 year, month, day 중 하나입니다")
        todo, skipped, unplaced = organize.plan(self.run.files, opts)
        if unplaced:
            raise ToolError(f"아직 분석도 검토 표시도 안 된 파일이 {len(unplaced)}개 있습니다: {unplaced[:20]}")
        out, dry = Path(self.run.data["output_dir"]), self.run.data["dry_run"]
        if out.resolve().is_relative_to(resolve(self.run.data["input"]).resolve()):
            raise ToolError("결과 폴더가 입력 폴더 안에 있어 중단합니다")
        if not dry:
            organize.copy_all(todo, self.run.files, out)
        dests = dict(todo)
        for f in self.run.files.values():
            f["dest"] = dests.get(f["id"])
        for fid in skipped:
            self._decide(self.run.files[fid], "skipped", "travel_only: 여행 사진이 아님")
        self.run.data["organized"] = True
        text = organize.tree(dests.values())
        self.run.log("organized", options=opts, dry_run=dry, tree=text)
        result = {"dry_run": dry, "placed": len(todo), "skipped_not_travel": len(skipped), "tree": text}
        kept = [f["id"] for f in self.run.files.values() if f["status"] == "pending" and SELECTORS["poor_quality"](f)]
        if kept:
            result["poor_quality_kept"] = kept
            result["poor_quality_warning"] = "화질 기준을 넘었는데 review로 보내지 않은 파일이 있다. 직접 보고 의도된 사진이라 확인한 것이 아니면 review로 보내고 다시 정리한다."
        home = self.run.config["home_city"]
        odd = {}
        for f in self.run.files.values():
            city = _meta(f, "city")
            if f["status"] == "pending" and f.get("analysis") and city and f["analysis"]["is_travel"] != (city != home):
                odd.setdefault(city, []).append(f["id"])
        if odd:
            result["travel_mismatch"] = odd
            result["travel_warning"] = (f"GPS 도시(키)와 여행 판단이 어긋난 파일들이다. 집은 {home}이다. "
                                        "GPS가 틀렸다고 볼 이유가 없으면 고치고 다시 정리한다.")
        return result

    def make_upload_package(self):
        if not self.run.data["organized"]:
            raise ToolError("먼저 organize_files를 호출하세요")
        if self.run.data["dry_run"]:
            return {"dry_run": True, "note": "시험 실행이라 패키지를 만들지 않음"}
        return {"categories": organize.make_package(self.run.files, Path(self.run.data["output_dir"]))}


def as_content(result):
    """도구 결과를 tool_result 내용으로 바꾼다. 이미지 목록은 그대로 둔다."""
    return result if isinstance(result, list) else json.dumps(result, ensure_ascii=False)
