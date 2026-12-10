"""데모 모드: API 키도 인터넷도 없는 새 PowerShell에서 저장된 실행이 그대로 재현되는지 확인한다."""
import json
import os
import shutil
import subprocess
import sys

import pytest

from agent.replay import EXAMPLE, ReplayError, ReplayLLM
from tools.common import ROOT

POWERSHELL = shutil.which("powershell") or shutil.which("pwsh")


def dests(state):
    return {f["path"]: (f["dest"], f["status"]) for f in state["files"].values()}


@pytest.mark.skipif(not POWERSHELL, reason="PowerShell이 없는 환경")
def test_demo_in_fresh_powershell_without_key(tmp_path):
    # .env, runs/, output/이 없는 새 폴더(저장소를 막 받은 상태)
    for name in ("agent", "tools", "scripts", "examples", "samples"):
        shutil.copytree(ROOT / name, tmp_path / name, ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("main.py", "config.yaml"):
        shutil.copy2(ROOT / name, tmp_path)
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(("ANTHROPIC", "CLAUDE", "PYTHON"))}
    env.update(HTTPS_PROXY="http://127.0.0.1:9", HTTP_PROXY="http://127.0.0.1:9")  # 혹시 API를 부르면 실패한다
    r = subprocess.run([POWERSHELL, "-NoProfile", "-NonInteractive", "-Command",
                        f"& '{sys.executable}' main.py --demo; exit $LASTEXITCODE"],
                       cwd=tmp_path, env=env, capture_output=True, timeout=900)
    log = (r.stdout + r.stderr).decode("utf-8", "replace")
    assert r.returncode == 0, log

    old = json.loads((EXAMPLE / "state.json").read_text(encoding="utf-8"))
    run_dir, = (tmp_path / "runs").iterdir()
    new = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
    assert new["status"] == "done" and dests(new) == dests(old)
    assert "데모 재생" in (run_dir / "report.md").read_text(encoding="utf-8")
    out, = (tmp_path / "output").iterdir()
    made = {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file() and "upload_package" not in p.parts}
    assert made == {f["dest"] for f in old["files"].values() if f["dest"]}
    assert (out / "upload_package" / "index.html").exists()
    want = {p.parent.name: json.loads(p.read_text(encoding="utf-8"))
            for p in (EXAMPLE / "upload_manifest").glob("*/*.json")}
    got = {p.parent.name: json.loads(p.read_text(encoding="utf-8"))
           for p in (out / "upload_package").glob("*/upload_manifest.json")}
    assert want and got == want
    events = [json.loads(x) for x in (run_dir / "agent_log.jsonl").read_text(encoding="utf-8").splitlines()]
    assert not [e for e in events if e["event"] == "api_call"]


def test_demo_refuses_changed_samples():
    class FakeRun:
        files = {"f001": {"path": "samples/photos/다른파일.jpg"}}
    with pytest.raises(ReplayError, match="samples"):
        ReplayLLM(FakeRun()).orchestrate("", [], [])


def test_example_is_safe_to_publish():
    """예시에 API 키·내 컴퓨터 경로가 없고, 원본 사진도 없다."""
    for p in EXAMPLE.rglob("*"):
        if p.suffix in (".json", ".jsonl", ".md", ".txt", ".html"):
            text = p.read_text(encoding="utf-8")
            assert "sk-ant" not in text and str(ROOT) not in text and str(ROOT).replace("\\", "\\\\") not in text, p
        elif p.is_file():
            assert p.suffix == ".jpg" and p.parent.name == "thumbs" and p.stat().st_size < 40_000, p
    assert sum(p.stat().st_size for p in EXAMPLE.rglob("*") if p.is_file()) < 12_000_000
