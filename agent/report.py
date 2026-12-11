"""사람이 읽는 요약 report.md."""
import json
from collections import Counter

from .organize import tree
from .state import redact

STATUS = {"done": "완료", "budget": "예산 한도로 멈춤", "interrupted": "중단됨", "max_turns": "최대 횟수에서 멈춤",
          "refused": "모델이 거절함", "running": "진행 중"}


def cell(text):
    return str("" if text is None else text).replace("|", "/").replace("\n", " ")


def table(header, rows):
    if not rows:
        return "(없음)"
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(cell(c) for c in r) + " |" for r in rows])


def write_report(run):
    d, files = run.data, list(run.files.values())
    aside = [f for f in files if f["status"] in ("review", "duplicate")]
    done = [f for f in files if f.get("analysis")]
    conflicts = [f for f in done if f["analysis"].get("conflict")]
    guessed = [f for f in done if f["analysis"]["date_basis"] not in ("exif", "none")]
    log = run.dir / "agent_log.jsonl"
    events = [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []
    calls = [e for e in events if e["event"] == "tool_call"]
    basis = Counter(f["analysis"]["date_basis"] for f in done)
    parts = [
        f"# 실행 보고서 {d['run_id']}", "",
        *(["> **데모 재생**: 저장된 실행의 Claude 판단을 재생했다. 이번에 쓴 API 비용은 $0이며, "
           "아래 토큰과 비용은 원래 실행의 값이다.", ""] if d.get("demo") else []), f"- 목표: {d['goal']}",
        f"- 상태: {STATUS.get(d['status'], d['status'])}" + (" (시험 실행)" if d["dry_run"] else ""),
        f"- 파일 {len(files)}개, 분석 {len(done)}개, 검토로 보낸 파일 {len(aside)}개, "
        f"GPS와 내용이 어긋난 파일(conflict) {len(conflicts)}개",
        f"- 비용 ${d['cost_usd']:.4f} / 한도 ${run.config['max_cost_usd']:.2f}",
        f"- 결과 폴더: {d['output_dir'] if d['organized'] and not d['dry_run'] else '없음'}", "",
        "## 에이전트의 요약", "", d["final_text"] or "(없음)", "",
        "## 결과 폴더", "", "```", tree([f["dest"] for f in files if f.get("dest")]) or "(없음)", "```", "",
        "## 검토로 보낸 파일", "",
        table(["파일", "구분", "이유"], [(f["name"], f["review_category"], f["review_reason"]) for f in aside]), "",
        "## GPS와 내용이 어긋난 파일 (conflict)", "",
        "장소는 GPS를 우선했다. 이 표시 때문에 review로 보내지는 않는다.", "",
        table(["파일", "GPS 도시", "이유"], [(f["name"], (f.get("meta") or {}).get("city"), f["analysis"]["conflict"])
                                       for f in conflicts]), "",
        "## 날짜를 추정한 파일", "",
        table(["파일", "날짜", "근거", "신뢰도", "설명"],
              [(f["name"], f["analysis"]["date"], f["analysis"]["date_basis"], f["analysis"]["date_confidence"],
                f["analysis"]["reason"]) for f in guessed]), "",
        "날짜 근거: " + ", ".join(f"{k} {v}개" for k, v in basis.items()), "",
        "## 에이전트가 고른 행동", "",
        table(["#", "도구", "이유"], [(i, e["tool"], e["reason"]) for i, e in enumerate(calls, 1)]), "",
        "## 토큰과 비용", "",
        table(["모델", "호출", "입력", "캐시 쓰기", "캐시 읽기", "출력", "비용($)"],
              [(m, u["calls"], u["input_tokens"], u["cache_write_tokens"], u["cache_read_tokens"], u["output_tokens"],
                f"{u['cost_usd']:.4f}") for m, u in d["usage"].items()]), ""]
    (run.dir / "report.md").write_text(redact("\n".join(parts)), encoding="utf-8")
