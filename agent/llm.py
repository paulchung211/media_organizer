"""Claude API 호출, 비용 계산, 예산 한도."""
import base64
import copy
import json

import anthropic

from tools.common import resolve

# 100만 토큰당 달러: 입력, 출력, 캐시 쓰기(5분), 캐시 읽기. Haiku는 입력 10만 토큰 이하 요금.
PRICES = {"claude-sonnet-5-5": (2.0, 10.0, 2.5, 0.10), "claude-haiku-5-5": (0.10, 0.50, 0.125, 0.01)}
# 다음 호출 한 번에 쓸 수 있는 비용의 넉넉한 어림값. 한도를 넘기기 전에 멈추기 위한 여유다.
RESERVE = {"claude-sonnet-5-5": 0.10, "claude-haiku-5-5": 0.01}


class BudgetExceeded(Exception):
    pass


class LLMError(Exception):
    """거절·잘린 응답처럼 결과를 쓸 수 없는 경우."""


def cost_of(model, u):
    i, o, w, r = PRICES[model]
    prompt = u["input_tokens"] + u["cache_write_tokens"] + u["cache_read_tokens"]
    factor = 5 if model == "claude-haiku-5-5" and prompt > 100_000 else 1
    return factor * (u["input_tokens"] * i + u["output_tokens"] * o + u["cache_write_tokens"] * w
                     + u["cache_read_tokens"] * r) / 1e6


def image_block(path):
    data = base64.standard_b64encode(resolve(path).read_bytes()).decode("ascii")
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}}


def inflate(messages):
    """state.json에는 이미지를 경로로만 저장하고, 보낼 때 실제 이미지로 바꾼다."""
    out = copy.deepcopy(messages)
    for m in out:
        for block in m["content"] if isinstance(m["content"], list) else []:
            if block.get("type") == "tool_result" and isinstance(block.get("content"), list):
                block["content"] = [image_block(b["path"]) if b["type"] == "image_ref" else b
                                    for b in block["content"]]
    return out


class LLM:
    def __init__(self, run, client=None):
        for key in ("orchestrator_model", "vision_model"):
            if run.config[key] not in PRICES:
                raise ValueError(f"요금을 모르는 모델이라 예산을 지킬 수 없습니다: {run.config[key]}")
        self.run = run
        self.client = client or anthropic.Anthropic(max_retries=4)

    def check_budget(self, model):
        spent, limit = self.run.data["cost_usd"], self.run.config["max_cost_usd"]
        if spent + RESERVE[model] > limit:
            raise BudgetExceeded(f"예산 한도 ${limit:.2f}에 도달했습니다(지금까지 ${spent:.4f}).")

    def _create(self, purpose, **params):
        model = params["model"]
        self.check_budget(model)
        resp = self.client.messages.create(**params)
        u = resp.usage
        usage = {"input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
                 "cache_write_tokens": u.cache_creation_input_tokens or 0,
                 "cache_read_tokens": u.cache_read_input_tokens or 0}
        cost = cost_of(model, usage)
        self.run.add_usage(model, usage, cost)
        self.run.log("api_call", purpose=purpose, model=model, stop_reason=resp.stop_reason,
                     cost_usd=round(cost, 6), **usage)
        return resp

    def orchestrate(self, system, tools, messages):
        """지휘 모델에게 다음 행동을 묻는다."""
        c = self.run.config
        resp = self._create("orchestrate", model=c["orchestrator_model"], max_tokens=16000, system=system,
                            tools=tools, messages=inflate(messages), cache_control={"type": "ephemeral"},
                            output_config={"effort": c["orchestrator_effort"]})
        return resp.to_dict()["content"], resp.stop_reason

    def analyze(self, system, content, schema):
        """이미지 분석 모델에게 정해진 JSON 형식으로 답을 받는다."""
        c = self.run.config
        resp = self._create("analyze", model=c["vision_model"], max_tokens=16000, system=system,
                            messages=[{"role": "user", "content": content}],
                            output_config={"effort": c["vision_effort"],
                                           "format": {"type": "json_schema", "schema": schema}})
        if resp.stop_reason != "end_turn":
            raise LLMError(f"분석 응답을 쓸 수 없음: {resp.stop_reason}")
        return json.loads("".join(b.text for b in resp.content if b.type == "text"))
