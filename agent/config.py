from pathlib import Path

import yaml

DEFAULTS = {
    "date_depth": "month", "fine_class": True, "travel_only": False, "home_city": "서울", "max_cost_usd": 3.0,
    "orchestrator_model": "claude-sonnet-5-5", "orchestrator_effort": "medium",
    "vision_model": "claude-haiku-5-5", "vision_effort": "medium", "vision_batch_size": 8, "max_turns": 60,
    "review_minimize": True,
}


def switch(value):
    """on/off, true/false를 모두 받는다."""
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("on", "true", "yes"):
        return True
    if text in ("off", "false", "no"):
        return False
    raise ValueError(f"on 또는 off여야 합니다: {value}")


def validate(cfg):
    unknown = set(cfg) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"config에 모르는 항목이 있습니다: {sorted(unknown)}")
    cfg = {**DEFAULTS, **cfg}
    if cfg["date_depth"] not in ("year", "month", "day"):
        raise ValueError(f"date_depth는 year, month, day 중 하나여야 합니다: {cfg['date_depth']}")
    if cfg["review_minimize"] != "gps":
        cfg["review_minimize"] = switch(cfg["review_minimize"])
    cfg["fine_class"], cfg["travel_only"] = switch(cfg["fine_class"]), switch(cfg["travel_only"])
    cfg["max_cost_usd"] = float(cfg["max_cost_usd"])
    if cfg["max_cost_usd"] <= 0 or int(cfg["vision_batch_size"]) < 1:
        raise ValueError("max_cost_usd와 vision_batch_size는 0보다 커야 합니다")
    return cfg


def load_config(path):
    return validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})
