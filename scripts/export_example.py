"""실행 기록을 저장소에 올릴 예시로 내보낸다: python scripts/export_example.py <실행ID>

examples/run_01/에 기록·보고서·폴더 트리·정확도 표·미리보기 HTML을 넣는다. 원본 사진은 넣지 않으며,
미리보기는 작은 썸네일만 쓰고 클릭하면 저장소의 samples/ 원본으로 이어진다.
"""
import html
import json
import shutil
import sys
from pathlib import Path
from urllib.parse import quote

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.organize import STYLE  # noqa: E402
from agent.replay import EXAMPLE  # noqa: E402
from agent.state import RUNS, Run, redact  # noqa: E402
from scripts.evaluate import render  # noqa: E402
from tools.common import ROOT, open_rgb, resolve, save_preview  # noqa: E402


def portable(text):
    """내 컴퓨터의 절대 경로를 지우고 API 키를 가린다."""
    root = str(ROOT)
    for form in (root.replace("\\", "\\\\") + "\\\\", root + "\\", root.replace("\\", "/") + "/"):
        text = text.replace(form, "")
    return redact(text)


def export(run, dest=EXAMPLE):
    if run.data["status"] != "done":
        sys.exit(f"끝나지 않은 실행입니다: {run.data['status']}")
    if dest.exists():
        shutil.rmtree(dest)
    (dest / "upload_preview" / "thumbs").mkdir(parents=True)

    state = json.loads(json.dumps(run.data))
    for m in state["messages"]:  # 모델의 비공개 사고 블록(암호화된 서명)은 재생에 필요 없고 크기만 크다
        if isinstance(m["content"], list):
            m["content"] = [b for b in m["content"] if b.get("type") not in ("thinking", "redacted_thinking")]
    out_dir = Path(state["output_dir"])
    (dest / "state.json").write_text(portable(json.dumps(state, ensure_ascii=False, indent=1)), encoding="utf-8")
    for name in ("agent_log.jsonl", "report.md"):
        (dest / name).write_text(portable((run.dir / name).read_text(encoding="utf-8")), encoding="utf-8")
    files = sorted(p.relative_to(out_dir).as_posix() for p in out_dir.rglob("*")
                   if p.is_file() and "upload_package" not in p.parts)
    lines, shown = [], set()
    for f in files:
        parts = f.split("/")
        for i in range(1, len(parts)):
            folder = "/".join(parts[:i])
            if folder not in shown:
                shown.add(folder)
                lines.append("  " * (i - 1) + parts[i - 1] + "/")
        lines.append("  " * (len(parts) - 1) + parts[-1])
    (dest / "tree.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (dest / "accuracy.md").write_text("# 정답표 대비 정확도\n\n" + render(run) + "\n", encoding="utf-8")

    for m in sorted((out_dir / "upload_package").glob("*/upload_manifest.json")):
        to = dest / "upload_manifest" / m.parent.name / m.name
        to.parent.mkdir(parents=True)
        to.write_text(m.read_text(encoding="utf-8"), encoding="utf-8")

    themes = {}
    for f in run.files.values():
        if f.get("dest"):
            themes.setdefault(f["dest"].split("/")[0], []).append(f)
    sections = []
    for theme, items in sorted(themes.items(), key=lambda x: (x[0] == "_review", x[0])):
        cards = []
        for f in items:
            thumb = f"thumbs/{f['id']}.jpg"
            save_preview(open_rgb(resolve(f["previews"][0])), dest / "upload_preview" / thumb, 160, quality=60)
            a = f["analysis"]
            caption = " · ".join(x for x in (a["subtopic"], a["date"] or "날짜미상", a["place"]) if x)
            if theme == "_review":
                caption = f"{f['review_category']}: {f['review_reason']}"
            cards.append(f'<a href="../../../{quote(f["path"])}"><figure>'
                         + ('<b class="v">▶</b>' if f["media_type"] == "video" else "")
                         + f'<img loading="lazy" src="{thumb}" alt="{html.escape(f["name"])}">'
                         f'<figcaption>{html.escape(caption)}</figcaption></figure></a>')
        title = "검토 폴더(업로드 안 함)" if theme == "_review" else theme
        sections.append(f"<h2>{html.escape(title)} <small>{len(items)}</small></h2><div class='g'>{''.join(cards)}</div>")
    (dest / "upload_preview" / "index.html").write_text(
        "<!DOCTYPE html><html lang='ko'><meta charset='utf-8'><meta name='viewport' content='width=device-width'>"
        f"<title>업로드 미리보기</title><style>{STYLE}</style><h1>업로드 미리보기</h1>"
        f"<p>목표: {html.escape(run.data['goal'])}</p>{''.join(sections)}</html>", encoding="utf-8")
    return dest


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    where = export(Run.load(RUNS / sys.argv[1]) if len(sys.argv) > 1 else Run.latest())
    size = sum(p.stat().st_size for p in where.rglob("*") if p.is_file())
    print(f"{where} ({size / 1e6:.1f}MB)")
