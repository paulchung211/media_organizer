"""에이전트가 tool use로 부르는 도구 모음.

- SCHEMAS: Claude API의 tools 인자에 그대로 넣는 이름·설명·입력 스키마 목록
- run_tool(name, args): 모델이 요청한 도구를 실행하고 결과(dict)를 돌려준다
"""
from . import assess_quality as _quality
from . import find_duplicates as _duplicates
from . import make_thumbnail as _thumbnail
from . import read_metadata as _metadata
from . import scan_folder as _scan
from . import video_keyframes as _keyframes

_MODULES = [_scan, _metadata, _duplicates, _quality, _thumbnail, _keyframes]
SCHEMAS = [m.SCHEMA for m in _MODULES]
_FUNCTIONS = {m.SCHEMA["name"]: getattr(m, m.SCHEMA["name"]) for m in _MODULES}
_ALLOWED = {m.SCHEMA["name"]: m.SCHEMA["input_schema"] for m in _MODULES}


def run_tool(name, args):
    """실패해도 예외 대신 {"error": ...}를 돌려줘 에이전트가 스스로 대처하게 한다."""
    if name not in _FUNCTIONS:
        return {"error": f"없는 도구입니다: {name}"}
    spec = _ALLOWED[name]
    # 스키마에 없는 인자(예: 저장 위치 out_dir)를 모델이 넣지 못하게 막는다.
    extra, missing = set(args) - set(spec["properties"]), set(spec["required"]) - set(args)
    if extra or missing:
        return {"error": f"잘못된 입력: 알 수 없는 항목 {sorted(extra)}, 빠진 항목 {sorted(missing)}"}
    try:
        return _FUNCTIONS[name](**args)
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}
