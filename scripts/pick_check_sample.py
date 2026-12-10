"""점검용 층화 표본을 뽑는다: python scripts/pick_check_sample.py 100 7 > 목록.txt

정답표는 표본을 고르는 데만 쓰고 에이전트에게는 보여주지 않는다.
"""
import csv
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def pick(rows, total, seed, each=5):
    rng = random.Random(seed)
    strata = [lambda r: r["quality"] == "blur", lambda r: r["quality"] == "dark", lambda r: r["kind"] == "document",
              lambda r: r["kind"] == "receipt", lambda r: r["kind"] == "screenshot", lambda r: r["media_type"] == "video"]
    chosen = []
    for match in strata:
        chosen += rng.sample([r["filename"] for r in rows if match(r)], each)
    for kind, n in (("copy", 2), ("resize", 2), ("crop", 1)):  # 중복은 원본과 짝으로
        for r in rng.sample([r for r in rows if r["duplicate_type"] == kind], n):
            chosen += [r["filename"], r["duplicate_of"]]
    chosen = list(dict.fromkeys(chosen))
    rest = [r["filename"] for r in rows if r["filename"] not in set(chosen)]
    return sorted(chosen + rng.sample(rest, total - len(chosen)))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    with (ROOT / "samples" / "ground_truth.csv").open(encoding="utf-8-sig", newline="") as f:
        table = list(csv.DictReader(f))
    print("\n".join("samples/" + x for x in pick(table, int(sys.argv[1]), int(sys.argv[2]))))
