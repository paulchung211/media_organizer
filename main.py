"""사진·동영상 정리 에이전트.

python main.py "여행 사진 위주로 정리해줘" [--input 폴더] [--dry-run]
python main.py --resume            # 가장 최근 실행을 이어서
python main.py --demo              # API 키 없이 저장된 실행(examples/run_01)을 재생
"""
import argparse
import sys

import anthropic
from dotenv import load_dotenv

from agent.config import load_config
from agent.llm import LLM, BudgetExceeded
from agent.loop import run_agent
from agent.replay import ReplayError, ReplayLLM
from agent.state import RUNS, Run, redact
from tools.common import ROOT, resolve


def parse(argv):
    p = argparse.ArgumentParser(description="사진·동영상 정리 에이전트")
    p.add_argument("goal", nargs="?", help="목표 문장")
    p.add_argument("--input", default="samples", help="정리할 폴더 (기본 samples)")
    p.add_argument("--resume", nargs="?", const="latest", metavar="실행ID", help="중단된 실행 이어서 하기")
    p.add_argument("--demo", action="store_true", help="API 키 없이 examples/run_01의 판단 기록을 재생")
    p.add_argument("--dry-run", action="store_true", help="분석은 하되 파일을 복사하지 않음(API 비용은 듦)")
    p.add_argument("--sample", type=int, help="무작위로 이 개수만 골라 실행")
    p.add_argument("--files", help="처리할 파일 경로를 한 줄에 하나씩 적은 목록 파일")
    p.add_argument("--seed", type=int, default=0, help="--sample의 난수 시드")
    p.add_argument("--max-cost", type=float, help="예산 한도(달러). config보다 우선")
    p.add_argument("--config", default=str(ROOT / "config.yaml"))
    args = p.parse_args(argv)
    if not args.goal and not args.resume and not args.demo:
        p.error("목표 문장이 필요합니다 (또는 --resume, --demo)")
    for name in ("sample", "max_cost"):
        value = getattr(args, name)
        if value is not None and value <= 0:
            p.error(f"--{name.replace('_', '-')}는 0보다 커야 합니다")
    return args


def say(text):
    print(redact(str(text)), flush=True)


def ask_more_budget(error):
    """사용자에게 묻는 유일한 경우. 새 한도를 받거나, 멈추면 None."""
    say(f"\n{error}")
    if not sys.stdin.isatty():
        return None
    answer = input("새 한도(달러)를 입력하면 계속하고, 그냥 Enter를 누르면 멈춥니다: ").strip()
    try:
        return float(answer) if answer else None
    except ValueError:
        return None


def demo():
    """저장된 판단을 재생해 실제와 같은 output/과 report.md를 만든다."""
    try:
        llm = ReplayLLM(None)
        old = llm.state
        run = llm.run = Run.create(old["goal"], old["input"], old["config"])
        run.data.update(demo=True, usage=old["usage"], cost_usd=old["cost_usd"])
        say(f"데모 {run.data['run_id']} - 저장된 실행 {old['run_id']}의 Claude 판단을 재생합니다 (API 호출 없음)")
        run_agent(run, llm, say)
    except FileNotFoundError:
        say("examples/run_01 기록을 찾지 못했습니다.")
        return 1
    except ReplayError as e:
        say(f"재생할 수 없습니다: {e}")
        return 1
    say(f"\n데모 완료 (이번 API 비용 $0)\n결과: {run.data['output_dir']}\n보고서: {run.dir / 'report.md'}")
    return 0


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = parse(argv)
    if args.demo:
        return demo()
    load_dotenv(ROOT / ".env", override=True)
    if args.resume:
        try:
            run = Run.latest() if args.resume == "latest" else Run.load(RUNS / args.resume)
        except FileNotFoundError:
            say("이어서 할 실행을 찾지 못했습니다.")
            return 1
        if run.data["status"] == "done":
            say(f"이미 끝난 실행입니다: {run.dir / 'report.md'}")
            return 0
    else:
        if not resolve(args.input).is_dir():
            say(f"입력 폴더가 없습니다: {args.input}")
            return 1
        only = None
        if args.files:
            only = [x.strip() for x in open(args.files, encoding="utf-8") if x.strip()]
        run = Run.create(args.goal, args.input, load_config(args.config), args.dry_run, args.sample, args.seed, only=only)
    if args.max_cost:
        run.config["max_cost_usd"] = args.max_cost
    say(f"실행 {run.data['run_id']} - 목표: {run.data['goal']} (한도 ${run.config['max_cost_usd']:.2f})")
    again = f"이어서 하려면: python main.py --resume {run.data['run_id']}"
    try:
        llm = LLM(run)
        while True:
            try:
                run_agent(run, llm, say)
                break
            except BudgetExceeded as e:
                limit = ask_more_budget(e)
                if not limit or limit <= run.config["max_cost_usd"]:
                    say(again + " --max-cost 새한도")
                    return 2
                run.config["max_cost_usd"] = limit
    except KeyboardInterrupt:
        say(f"\n중단했습니다. {again}")
        return 130
    except anthropic.AuthenticationError:
        say(f"API 키가 올바르지 않습니다. .env를 확인하세요. {again}")
        return 1
    except anthropic.APIStatusError as e:
        say(f"API 오류({e.status_code}): {e.message}\n{again}")
        return 1
    except anthropic.APIConnectionError:
        say(f"네트워크 오류입니다. {again}")
        return 1
    say(f"\n상태 {run.data['status']}, 비용 ${run.data['cost_usd']:.4f}\n보고서: {run.dir / 'report.md'}")
    return 0 if run.data["status"] == "done" else 1


if __name__ == "__main__":
    sys.exit(main())
