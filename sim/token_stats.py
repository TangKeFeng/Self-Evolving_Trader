"""Persistent token usage & cost statistics for Self-Evolving Trader.

Every model call increments a persistent ledger (web/.token_usage.json) with
prompt / completion tokens, cache hit/miss split (when the API reports it) and
estimated CNY cost using DeepSeek deepseek-flash official pricing.

Historical episodes finalized before this ledger existed are seeded once from
episodes_live/*.json + active checkpoints (.active_*.json.gz).
"""
from __future__ import annotations

import gzip
import json
import os
import threading
import time
from datetime import datetime, time as dtime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent
EP_DIR = ROOT / "episodes_live"
STATS_FILE = ROOT / "web" / ".token_usage.json"
_BJ = ZoneInfo("Asia/Shanghai")

# DeepSeek official pricing (CNY per 1M tokens), deepseek-flash, 2026-12.
MODEL_PRICING: dict[str, dict[str, dict[str, float]]] = {
    "deepseek-flash": {
        "cache_hit": {"peak": 0.04, "offpeak": 0.02},
        "cache_miss": {"peak": 2.0, "offpeak": 1.0},
        "output": {"peak": 8.0, "offpeak": 4.0},
    },
}
DEFAULT_MODEL = "deepseek-flash"

_LOCK = threading.RLock()
_STATE: dict[str, Any] | None = None

_EMPTY_BUCKET = {
    "calls": 0,
    "prompt": 0,
    "completion": 0,
    "cache_hit": 0,
    "cache_miss": 0,
    "cost_cny": 0.0,
}


def _new_bucket() -> dict[str, Any]:
    return dict(_EMPTY_BUCKET)


def is_peak_time(dt: datetime | None = None) -> bool:
    """Beijing time Mon-Fri 09:00-12:00 / 14:00-18:00 is peak; else off-peak."""
    dt = (dt or datetime.now(_BJ)).astimezone(_BJ)
    if dt.weekday() >= 5:
        return False
    t = dt.time()
    return (dtime(9, 0) <= t < dtime(12, 0)) or (dtime(14, 0) <= t < dtime(18, 0))


def calc_cost_cny(
    cache_hit: int,
    cache_miss: int,
    completion: int,
    *,
    model: str = DEFAULT_MODEL,
    peak: bool | None = None,
    dt: datetime | None = None,
) -> float:
    rates = MODEL_PRICING.get(model, MODEL_PRICING[DEFAULT_MODEL])
    key = "peak" if (is_peak_time(dt) if peak is None else peak) else "offpeak"
    return (
        max(0, int(cache_hit)) / 1_000_000 * rates["cache_hit"][key]
        + max(0, int(cache_miss)) / 1_000_000 * rates["cache_miss"][key]
        + max(0, int(completion)) / 1_000_000 * rates["output"][key]
    )


def _save_state(state: dict[str, Any]) -> None:
    STATS_FILE.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(state, ensure_ascii=False, indent=1)
    tmp = STATS_FILE.with_suffix(".json.tmp")
    tmp.write_text(payload, encoding="utf-8")
    for attempt in range(5):
        try:
            os.replace(tmp, STATS_FILE)
            return
        except PermissionError:
            if attempt == 4:
                break
            time.sleep(0.05)
    STATS_FILE.write_text(payload, encoding="utf-8")
    try:
        tmp.unlink()
    except OSError:
        pass


def _seed_state() -> dict[str, Any]:
    """Seed totals from already existing archived + active episodes (one-time)."""
    calls = prompt = completion = 0
    archived_files = sorted(EP_DIR.glob("*.json")) if EP_DIR.exists() else []
    for path in archived_files:
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        if not isinstance(d, dict):
            continue
        meta = d.get("meta") or {}
        calls += int(meta.get("calls") or 0)
        prompt += int(meta.get("prompt_tokens") or 0)
        completion += int(meta.get("completion_tokens") or 0)
    active_files = sorted(EP_DIR.glob(".active_*.json.gz")) if EP_DIR.exists() else []
    for path in active_files:
        try:
            with gzip.open(path, "rt", encoding="utf-8") as fh:
                d = json.load(fh)
        except Exception:  # noqa: BLE001
            continue
        if not isinstance(d, dict):
            continue
        usage = ((d.get("ai") or {}).get("usage") or {}) if isinstance(d.get("ai"), dict) else {}
        calls += int(usage.get("calls") or 0)
        prompt += int(usage.get("prompt") or 0)
        completion += int(usage.get("completion") or 0)
    # Historical records have no cache hit/miss split: estimate at off-peak rate
    # with all prompt tokens treated as cache-miss (upper bound on input cost).
    rates = MODEL_PRICING[DEFAULT_MODEL]
    legacy_cost = (
        prompt / 1_000_000 * rates["cache_miss"]["offpeak"]
        + completion / 1_000_000 * rates["output"]["offpeak"]
    )
    now = datetime.now(_BJ).isoformat(timespec="seconds")
    totals = _new_bucket()
    totals.update({"calls": calls, "prompt": prompt, "completion": completion,
                   "cost_cny": round(legacy_cost, 4)})
    return {
        "version": 1,
        "since": now,
        "legacy": {
            "calls": calls,
            "prompt": prompt,
            "completion": completion,
            "cost_cny": round(legacy_cost, 4),
            "note": "历史局（本统计上线前）无缓存命中明细，成本按闲时价且输入全按未命中估算",
        },
        "totals": totals,
        "by_day": {},
    }


def _load() -> dict[str, Any]:
    global _STATE
    if _STATE is not None:
        return _STATE
    if STATS_FILE.exists():
        try:
            data = json.loads(STATS_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("totals"), dict):
                data.setdefault("by_day", {})
                data.setdefault("legacy", {})
                _STATE = data
                return _STATE
        except Exception:  # noqa: BLE001
            pass
    _STATE = _seed_state()
    _save_state(_STATE)
    return _STATE


def _add_to(bucket: dict[str, Any], calls: int, prompt: int, completion: int,
            cache_hit: int, cache_miss: int, cost: float) -> None:
    bucket["calls"] = int(bucket.get("calls", 0)) + calls
    bucket["prompt"] = int(bucket.get("prompt", 0)) + prompt
    bucket["completion"] = int(bucket.get("completion", 0)) + completion
    bucket["cache_hit"] = int(bucket.get("cache_hit", 0)) + cache_hit
    bucket["cache_miss"] = int(bucket.get("cache_miss", 0)) + cache_miss
    bucket["cost_cny"] = round(float(bucket.get("cost_cny", 0.0)) + cost, 6)


def record_call(
    prompt_tokens: int,
    completion_tokens: int,
    *,
    cache_hit: int = 0,
    cache_miss: int | None = None,
    model: str = DEFAULT_MODEL,
    dt: datetime | None = None,
) -> None:
    """Record one model call's token usage and estimated cost."""
    prompt = max(0, int(prompt_tokens or 0))
    completion = max(0, int(completion_tokens or 0))
    hit = max(0, min(int(cache_hit or 0), prompt)) if prompt else 0
    if cache_miss is None:
        miss = max(prompt - hit, 0)
    else:
        miss = max(0, int(cache_miss))
    if hit + miss == 0 and prompt > 0:
        miss = prompt
    cost = calc_cost_cny(hit, miss, completion, model=model, dt=dt)
    day = (dt or datetime.now(_BJ)).astimezone(_BJ).strftime("%Y-%m-%d")
    with _LOCK:
        state = _load()
        _add_to(state["totals"], 1, prompt, completion, hit, miss, cost)
        bucket = state.setdefault("by_day", {}).setdefault(day, _new_bucket())
        _add_to(bucket, 1, prompt, completion, hit, miss, cost)
        _save_state(state)


def get_report() -> dict[str, Any]:
    """Return totals / per-day stats / legacy seed info / pricing table."""
    with _LOCK:
        state = _load()
        report = json.loads(json.dumps(state, ensure_ascii=False))
    report["pricing"] = {
        "currency": "CNY",
        "unit": "per_million_tokens",
        "model": DEFAULT_MODEL,
        "table": MODEL_PRICING[DEFAULT_MODEL],
        "peak": "北京时间 周一至周五 09:00-12:00 / 14:00-18:00（法定节假日全天闲时）",
    }
    report["note"] = (
        "新调用按响应 usage 中的缓存命中/未命中分词与实际时段单价实时累计；"
        "legacy 为统计上线前历史局的一次性种子，按闲时价+输入全未命中估算"
    )
    return report


def format_report(report: dict[str, Any] | None = None) -> str:
    r = report or get_report()
    t = r.get("totals") or {}
    lg = r.get("legacy") or {}
    lines = [
        "=== Self-Evolving Trader Token 统计 ===",
        f"累计调用 {int(t.get('calls', 0))} 次 | 输入 {int(t.get('prompt', 0)):,} | "
        f"输出 {int(t.get('completion', 0)):,} | 合计 {int(t.get('prompt', 0)) + int(t.get('completion', 0)):,} tokens",
        f"估算费用: ¥{float(t.get('cost_cny', 0.0)):.4f}（其中新增调用缓存命中 "
        f"{int(t.get('cache_hit', 0)):,} / 未命中 {int(t.get('cache_miss', 0)):,}）",
        f"历史种子: {int(lg.get('calls', 0))} 次, 输入 {int(lg.get('prompt', 0)):,}, "
        f"输出 {int(lg.get('completion', 0)):,}, 估算 ¥{float(lg.get('cost_cny', 0.0)):.4f}",
    ]
    by_day = r.get("by_day") or {}
    if by_day:
        lines.append("--- 按日 ---")
        for day in sorted(by_day):
            b = by_day[day]
            lines.append(
                f"  {day}: {int(b.get('calls', 0))} 次 | 输入 {int(b.get('prompt', 0)):,} | "
                f"输出 {int(b.get('completion', 0)):,} | ¥{float(b.get('cost_cny', 0.0)):.4f}"
            )
    return "\n".join(lines)


if __name__ == "__main__":
    print(format_report())
