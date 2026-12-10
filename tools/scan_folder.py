from collections import Counter

from .common import filename_date, list_media, media_type, schema, show

SCHEMA = schema(
    "scan_folder",
    "폴더(하위 폴더 포함)의 사진·동영상 목록과 기본 정보(크기, 확장자, 파일명 속 날짜)를 조회한다. "
    "작업을 시작할 때 가장 먼저 호출한다. 파일이 많으면 나눠서 돌려주며, next_offset이 있으면 "
    "그 값을 offset으로 넣어 이어서 호출한다. summary는 항상 폴더 전체 기준이다.",
    {"folder": {"type": "string", "description": "조회할 폴더 경로. 예: samples"},
     "offset": {"type": "integer", "minimum": 0, "description": "건너뛸 파일 수. 기본 0"},
     "limit": {"type": "integer", "minimum": 1, "maximum": 1000, "description": "한 번에 받을 파일 수. 기본 100"}},
    ["folder"])


def scan_folder(folder, offset=0, limit=100):
    paths = list_media(folder)
    sizes = {p: p.stat().st_size for p in paths}
    files = [{"path": show(p), "media_type": media_type(p), "ext": p.suffix.lower(), "size_bytes": sizes[p],
              "filename_date": filename_date(p.name)} for p in paths[offset:offset + limit]]
    end = offset + len(files)
    return {"summary": {"total": len(paths), "total_bytes": sum(sizes.values()),
                        "by_type": dict(Counter(media_type(p) for p in paths)),
                        "by_ext": dict(Counter(p.suffix.lower() for p in paths)),
                        "with_filename_date": sum(filename_date(p.name) is not None for p in paths)},
            "files": files, "next_offset": end if files and end < len(paths) else None}
