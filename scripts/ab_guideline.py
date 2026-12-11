"""review 최소화 지침 A/B 실험.

python scripts/ab_guideline.py run 계획.csv [동시 실행 수]   # 계획.csv 열: set,review_minimize (한 줄이 실행 하나)
"""
import csv
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.common import ROOT  # noqa: E402

OUT = ROOT / "experiments" / "guideline_ab"
GOAL = "사진과 동영상을 주제별로 정리하고 업로드 패키지까지 만들어줘"
GOAL_FULL = ("samples 폴더의 사진과 동영상을 주제별로 정리하고, 중복과 저화질은 걸러내고, "
             "홈페이지에 올릴 업로드 패키지를 만들어줘")
SETS = {"conflict30": [GOAL, "--input", "experiments/gps_conflict_set/photos"],
        "base40": [GOAL, "--sample", "40", "--seed", "42"],
        "full705": [GOAL_FULL]}
COST_CAP = {"conflict30": 1, "base40": 1, "full705": 3}


def config_for(value):
    """기본 설정에서 review_minimize만 바꾼 설정 파일."""
    path = OUT / f"config_{value}.yaml"
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    cfg["review_minimize"] = "on" if value.startswith("conflict") else value  # conflict, conflict2는 표시 기능을 넣은 뒤의 기본 설정
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    return path


def one(job):
    time.sleep(job["delay"])
    args = [sys.executable, "-X", "utf8", "main.py", *SETS[job["set"]], "--config", str(job["config"]),
            "--max-cost", str(COST_CAP[job["set"]])]
    p = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", stdin=subprocess.DEVNULL)
    m = re.search(r"실행 (\d{8}_\d{6}\S*)", p.stdout)
    print(job["set"], job["review_minimize"], m and m[1], "rc", p.returncode, p.stdout.strip().splitlines()[-2:], p.stderr[-300:], flush=True)
    return {"set": job["set"], "review_minimize": job["review_minimize"], "run_id": m[1] if m else "", "exit": p.returncode}


def main():
    plan, workers = Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 4
    OUT.mkdir(parents=True, exist_ok=True)
    with plan.open(encoding="utf-8", newline="") as f:
        jobs = list(csv.DictReader(f))
    for i, j in enumerate(jobs):
        j["config"], j["delay"] = config_for(j["review_minimize"]), 3 * i if i < workers else 3 * (i % workers)
    log = OUT / "runs.csv"
    new = not log.exists()
    with log.open("a", encoding="utf-8", newline="") as f, ThreadPoolExecutor(workers) as pool:
        w = csv.DictWriter(f, ["set", "review_minimize", "run_id", "exit"])
        if new:
            w.writeheader()
        for r in pool.map(one, jobs):
            w.writerow(r)
            f.flush()


if __name__ == "__main__":
    main()
