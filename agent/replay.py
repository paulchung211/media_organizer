"""데모 모드: API를 부르지 않고, 저장된 실행에서 Claude가 한 판단을 그대로 재생한다.

지휘 모델과 시각 모델의 응답만 기록에서 가져오고, 도구 실행과 파일 복사는 실제와 같은 코드가 한다.
"""
import json
from collections import defaultdict, deque
from pathlib import Path

from tools.common import ROOT

EXAMPLE = ROOT / "examples" / "run_01"


class ReplayError(Exception):
    pass


class ReplayLLM:
    def __init__(self, run, example=EXAMPLE):
        self.run, example = run, Path(example)
        self.state = json.loads((example / "state.json").read_text(encoding="utf-8"))
        events = [json.loads(x) for x in (example / "agent_log.jsonl").read_text(encoding="utf-8").splitlines()]
        stops = [e["stop_reason"] for e in events if e["event"] == "api_call" and e["purpose"] == "orchestrate"]
        replies = [m["content"] for m in self.state["messages"] if m["role"] == "assistant"]
        if len(stops) != len(replies):
            raise ReplayError("기록이 온전하지 않습니다: 응답 수가 다릅니다")
        self.turns = deque(zip(replies, stops))
        self.answers = defaultdict(deque)
        skip = {"time", "event", "file", "name", "kind", "why"}
        for e in events:
            if e["event"] == "decision" and e["kind"] == "analysis":
                self.answers[e["file"]].append({**{k: v for k, v in e.items() if k not in skip}, "reason": e["why"]})

    def orchestrate(self, system, tools, messages):
        if self.run.files:
            self._check_same_files()
        if not self.turns:
            raise ReplayError("기록된 판단을 모두 재생했는데 실행이 끝나지 않았습니다")
        return self.turns.popleft()

    def _check_same_files(self):
        now = {k: f["path"] for k, f in self.run.files.items()}
        if now != {k: f["path"] for k, f in self.state["files"].items()}:
            raise ReplayError("samples 폴더가 기록할 때와 다릅니다. git checkout samples 로 되돌린 뒤 다시 실행하세요")

    def analyze(self, system, content, schema):
        out = {}
        for fid in schema["required"]:
            queue = self.answers.get(fid)
            if queue:  # 다시 분석한 파일은 순서대로, 마지막 답은 남겨 둔다
                out[fid] = dict(queue.popleft() if len(queue) > 1 else queue[0])
        return out
