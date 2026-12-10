"""실행 하나(runs/<시각>/)의 상태와 로그."""
import json
import os
import re
import threading
from datetime import datetime
from pathlib import Path

from tools.common import OUTPUT, ROOT

RUNS = ROOT / "runs"
_KEY = re.compile(r"sk-ant-[A-Za-z0-9_\-]+")


def redact(text):
    """API 키가 어떤 경로로든 파일이나 화면에 남지 않게 가린다."""
    key = os.environ.get("ANTHROPIC_API_KEY")
    if key:
        text = text.replace(key, "[REDACTED]")
    return _KEY.sub("[REDACTED]", text)


class Run:
    def __init__(self, folder, data):
        self.dir = Path(folder)
        self.data = data
        self._lock = threading.RLock()

    @classmethod
    def create(cls, goal, input_folder, config, dry_run=False, sample=None, seed=None, runs_dir=RUNS, output_dir=OUTPUT,
               only=None):
        name = base = datetime.now().strftime("%Y%m%d_%H%M%S")
        n = 1
        while (runs_dir / name).exists():
            n += 1
            name = f"{base}_{n}"
        (runs_dir / name).mkdir(parents=True)
        run = cls(runs_dir / name, {
            "run_id": name, "goal": goal, "input": str(input_folder), "output_dir": str(output_dir / name),
            "config": config, "dry_run": dry_run, "sample": sample, "seed": seed, "only": only, "status": "running", "turns": 0,
            "last_stop_reason": None, "cost_usd": 0.0, "usage": {}, "files": {}, "dup_candidates": [],
            "dup_decisions": [], "organized": False, "final_text": "", "messages": []})
        run.save()
        return run

    @classmethod
    def load(cls, folder):
        return cls(folder, json.loads((Path(folder) / "state.json").read_text(encoding="utf-8")))

    @classmethod
    def latest(cls, runs_dir=RUNS):
        found = sorted(p.parent for p in runs_dir.glob("*/state.json"))
        if not found:
            raise FileNotFoundError("이어서 할 실행이 없습니다")
        return cls.load(found[-1])

    @property
    def files(self):
        return self.data["files"]

    @property
    def config(self):
        return self.data["config"]

    def save(self):
        """임시 파일에 쓴 뒤 바꿔치기해, 저장 중에 꺼져도 이전 상태가 남는다."""
        with self._lock:
            tmp = self.dir / "state.json.tmp"
            tmp.write_text(redact(json.dumps(self.data, ensure_ascii=False, indent=1)), encoding="utf-8")
            os.replace(tmp, self.dir / "state.json")

    def log(self, event, **fields):
        with self._lock:
            line = json.dumps({"time": datetime.now().isoformat(timespec="seconds"), "event": event, **fields},
                              ensure_ascii=False, default=str)
            with (self.dir / "agent_log.jsonl").open("a", encoding="utf-8") as f:
                f.write(redact(line) + "\n")

    def add_usage(self, model, usage, cost):
        with self._lock:
            total = self.data["usage"].setdefault(model, {"calls": 0, "cost_usd": 0.0})
            total["calls"] += 1
            total["cost_usd"] += cost
            for k, v in usage.items():
                total[k] = total.get(k, 0) + v
            self.data["cost_usd"] += cost
