"""下单死规则（稳健高卡玛版）：每单必须有 sl、tp1、tp2。

新规则（C.SL_ATR_ENFORCE=True，默认开启）：
1. 止损必须落在 [min_sl_atr * atr, MAX_SL_ATR * atr] 区间：
   - 过窄 (< min_sl_atr * atr) -> 自动放宽止损至 min_sl_atr * atr，避免被噪音扫损与高手续费侵蚀；
   - 过宽 (> MAX_SL_ATR * atr) -> 抛出 RuleError 拒单。
2. 取消旧版“rr1 > 1.5 时反向拉宽止损”的失真逻辑，完整保留结构止损。
3. TP1 盈亏比不得低于 TP1_RR_MIN（默认 1.0R）：若低于（或放宽止损后不足），外推 TP1 至 TP1_DEFAULT_RR（默认 1.5R），
   且确保 TP2 至少不近于 TP1（若被覆盖则外推至推荐 TP2 倍数）。
"""
from __future__ import annotations

import math
from . import config as C

RR_MIN = 1.0
RR_MAX = 1.5


class RuleError(ValueError):
    pass


def enforce(side: str, entry: float, sl: float, tp1: float, tp2: float, *,
            atr: float = 0.0, cycle: str = ""):
    """校验并修正一单。返回修正后的 (sl, tp1, tp2)。非法方向/缺价/止损超限会抛 RuleError。"""
    if side not in ("buy", "sell"):
        raise RuleError(f"side 必须 buy/sell，收到 {side!r}")
    if not (tp1 and tp2 and entry and sl):
        raise RuleError("entry/sl/tp1/tp2 都必须给")
    if any(not math.isfinite(x) for x in (entry, sl, tp1, tp2)):
        raise RuleError("entry/sl/tp1/tp2 必须为有限数值")

    buy = side == "buy"
    # 方向一致性：买单 tp 在上、sl 在下；卖单相反
    if buy:
        if not (tp1 > entry and sl < entry):
            raise RuleError("买单要求 tp1>entry 且 sl<entry")
        if tp2 < tp1:
            tp2 = tp1
    else:
        if not (tp1 < entry and sl > entry):
            raise RuleError("卖单要求 tp1<entry 且 sl>entry")
        if tp2 > tp1:
            tp2 = tp1

    risk = abs(entry - sl)
    if risk <= 0:
        raise RuleError("止损风险为 0")

    if C.SL_ATR_ENFORCE:
        if atr and math.isfinite(atr) and atr > 0:
            min_risk = C.min_sl_atr_for() * atr
            max_risk = C.MAX_SL_ATR * atr
            if risk > max_risk + 1e-9:
                raise RuleError(f"止损距离 {risk:.4g} 超过上限 {C.MAX_SL_ATR:g} ATR ({max_risk:.4g})")
            if risk < min_risk:
                risk = min_risk
                sl = entry - risk if buy else entry + risk

        reward1 = abs(tp1 - entry)
        rr1 = reward1 / risk
        if rr1 < C.TP1_RR_MIN - 1e-9:
            # 绝不拉窄止损，而是把过近的 TP1 外推到默认目标倍（1.5R）
            tp1 = entry + C.TP1_DEFAULT_RR * risk if buy else entry - C.TP1_DEFAULT_RR * risk
            tp2_rr = C.TP2_RANGE_RR if cycle == "震荡区间" else C.TP2_DEFAULT_RR
            min_tp2 = entry + tp2_rr * risk if buy else entry - tp2_rr * risk
            if (buy and tp2 < tp1) or (not buy and tp2 > tp1):
                tp2 = min_tp2
        elif (buy and tp2 < tp1) or (not buy and tp2 > tp1):
            tp2 = tp1
        return sl, tp1, tp2

    # 兼容旧模式（C.SL_ATR_ENFORCE = False）
    reward = abs(tp1 - entry)
    rr1 = reward / risk
    if rr1 < RR_MIN or rr1 > RR_MAX:
        target = RR_MIN if rr1 < RR_MIN else RR_MAX
        new_risk = reward / target
        sl = entry - new_risk if buy else entry + new_risk
    return sl, tp1, tp2


def rr1_of(side: str, entry: float, sl: float, tp1: float) -> float:
    risk = abs(entry - sl)
    if risk <= 0:
        return 0.0
    return abs(tp1 - entry) / risk
