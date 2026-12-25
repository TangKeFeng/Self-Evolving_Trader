"""确定性市场客观结构事实计算与入场硬拦截。

所有指标均仅使用已收盘 K 线（无未来信息），同时用于：
1. 在提示词中向模型提供客观、零幻觉的大/小周期结构事实；
2. 在 AI 输出开仓决策后执行程序级硬拦截，彻底消除“左右脑互搏”和历史大亏模式。
"""
from __future__ import annotations

import math
import pandas as pd

from . import config as C


def _finite(val) -> float | None:
    try:
        x = float(val)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _compute_ema20(closes: list[float]) -> list[float]:
    if not closes:
        return []
    alpha = 2.0 / 21.0
    out = [closes[0]]
    for c in closes[1:]:
        out.append(alpha * c + (1.0 - alpha) * out[-1])
    return out


def compute_market_facts(ctx: pd.DataFrame, htf: pd.DataFrame | None = None) -> dict:
    """从已收盘主图 ctx 与已收盘大周期 htf 计算纯客观结构指标。"""
    facts: dict = {
        "valid": False,
        "close": 0.0,
        "ema20": 0.0,
        "atr": 0.0,
        "htf_available": False,
        "htf_dir": "flat",         # bull / bear / flat
        "htf_close": 0.0,
        "htf_ema20": 0.0,
        "htf_dist_atr": 0.0,
        "htf_slope_atr": 0.0,
        "ema_cross_20": 0,
        "overlap_5": 0.0,
        "ltf_ema_dist_atr_buy": 0.0,
        "ltf_ema_dist_atr_sell": 0.0,
        "high_20": 0.0,
        "low_20": 0.0,
        "pos_20_buy": 0.5,
        "pos_20_sell": 0.5,
        "sig_bar_range_atr": 0.0,
        "vol_expand_ratio": 1.0,
        "is_barbwire": False,
    }
    if ctx is None or len(ctx) == 0:
        return facts

    highs = [_finite(v) for v in ctx["high"].tolist()] if "high" in ctx.columns else []
    lows = [_finite(v) for v in ctx["low"].tolist()] if "low" in ctx.columns else []
    closes = [_finite(v) for v in ctx["close"].tolist()] if "close" in ctx.columns else []
    if not closes or closes[-1] is None or highs[-1] is None or lows[-1] is None:
        return facts

    n = len(ctx)
    close = closes[-1]
    atr = None
    if "atr" in ctx.columns:
        atr = _finite(ctx["atr"].iloc[-1])
    if atr is None or atr <= 0:
        rngs = [h - l for h, l in zip(highs[-14:], lows[-14:]) if h is not None and l is not None and h >= l]
        atr = (sum(rngs) / len(rngs)) if rngs else 0.0

    ema_vals: list[float | None] = []
    if "ema20" in ctx.columns:
        ema_vals = [_finite(v) for v in ctx["ema20"].tolist()]
    if not ema_vals or ema_vals[-1] is None:
        clean_c = [c for c in closes if c is not None]
        if len(clean_c) == n:
            ema_vals = _compute_ema20(clean_c)
        else:
            ema_vals = [None] * n
    ema20 = ema_vals[-1] if ema_vals and ema_vals[-1] is not None else close

    # 近 20 根收盘相对 EMA20 穿越次数
    win_start = max(0, n - 20)
    signs = []
    for i in range(win_start, n):
        c_i, e_i = closes[i], ema_vals[i]
        if c_i is not None and e_i is not None:
            diff = c_i - e_i
            if diff > 0:
                signs.append(1)
            elif diff < 0:
                signs.append(-1)
    ema_cross_20 = sum(1 for i in range(1, len(signs)) if signs[i] != signs[i - 1])

    # 近 5 根相邻 K 线重叠度
    ov_start = max(0, n - 5)
    overlaps = []
    for i in range(ov_start + 1, n):
        h1, l1, h2, l2 = highs[i - 1], lows[i - 1], highs[i], lows[i]
        if None in (h1, l1, h2, l2):
            continue
        inter = max(0.0, min(h1, h2) - max(l1, l2))
        union = max(h1, h2) - min(l1, l2)
        if union > 0:
            overlaps.append(inter / union)
    overlap_5 = (sum(overlaps) / len(overlaps)) if overlaps else 0.0

    # 近 20 根区间位置（买入视角 & 卖出视角）
    h20_vals = [h for h in highs[win_start:n] if h is not None]
    l20_vals = [l for l in lows[win_start:n] if l is not None]
    high_20 = max(h20_vals) if h20_vals else highs[-1]
    low_20 = min(l20_vals) if l20_vals else lows[-1]
    span_20 = high_20 - low_20
    if span_20 > 0:
        pos_20_buy = (close - low_20) / span_20
        pos_20_sell = (high_20 - close) / span_20
    else:
        pos_20_buy = pos_20_sell = 0.5

    # 当前信号棒振幅 & 短期波动扩张比
    sig_range = max(0.0, highs[-1] - lows[-1])
    sig_bar_range_atr = (sig_range / atr) if atr > 0 else 0.0
    rng20 = [max(0.0, h - l) for h, l in zip(highs[win_start:n], lows[win_start:n])
             if h is not None and l is not None]
    rng5 = rng20[-5:]
    mean20 = (sum(rng20) / len(rng20)) if rng20 else 0.0
    mean5 = (sum(rng5) / len(rng5)) if rng5 else 0.0
    vol_expand_ratio = (mean5 / mean20) if mean20 > 0 else 1.0

    ltf_dist_buy = ((close - ema20) / atr) if atr > 0 else 0.0
    ltf_dist_sell = -ltf_dist_buy

    facts.update({
        "valid": True,
        "close": close,
        "ema20": ema20,
        "atr": atr,
        "ema_cross_20": ema_cross_20,
        "overlap_5": overlap_5,
        "ltf_ema_dist_atr_buy": ltf_dist_buy,
        "ltf_ema_dist_atr_sell": ltf_dist_sell,
        "high_20": high_20,
        "low_20": low_20,
        "pos_20_buy": pos_20_buy,
        "pos_20_sell": pos_20_sell,
        "sig_bar_range_atr": sig_bar_range_atr,
        "vol_expand_ratio": vol_expand_ratio,
        "is_barbwire": ema_cross_20 > C.GUARD_MAX_EMA_CROSS_20,
    })

    # 大周期已收盘结构事实
    if htf is not None and len(htf) >= 2 and "close" in htf.columns:
        hc_list = [_finite(v) for v in htf["close"].tolist()]
        if hc_list[-1] is not None:
            he_list = [_finite(v) for v in htf["ema20"].tolist()] if "ema20" in htf.columns else []
            if not he_list or he_list[-1] is None:
                clean_hc = [c for c in hc_list if c is not None]
                he_list = _compute_ema20(clean_hc) if len(clean_hc) == len(htf) else []
            if he_list and he_list[-1] is not None:
                hc = hc_list[-1]
                he = he_list[-1]
                h_atr = _finite(htf["atr"].iloc[-1]) if "atr" in htf.columns else None
                if h_atr is None or h_atr <= 0:
                    if "high" in htf.columns and "low" in htf.columns:
                        hr = [
                            max(0.0, hh - ll)
                            for hh, ll in zip(htf["high"].tail(14), htf["low"].tail(14))
                            if _finite(hh) is not None and _finite(ll) is not None
                        ]
                        h_atr = (sum(hr) / len(hr)) if hr else 0.0
                    else:
                        h_atr = 0.0
                h_dist = ((hc - he) / h_atr) if (h_atr and h_atr > 0) else 0.0
                k_back = min(5, len(he_list) - 1)
                he_prev = he_list[-1 - k_back]
                h_slope = ((he - he_prev) / h_atr) if (he_prev is not None and h_atr and h_atr > 0) else 0.0
                if hc > he:
                    h_dir = "bull"
                elif hc < he:
                    h_dir = "bear"
                else:
                    h_dir = "flat"
                facts.update({
                    "htf_available": True,
                    "htf_dir": h_dir,
                    "htf_close": hc,
                    "htf_ema20": he,
                    "htf_dist_atr": h_dist,
                    "htf_slope_atr": h_slope,
                })
    return facts


def format_facts_block(facts: dict, base_label: str, high_label: str) -> str:
    """将客观结构事实格式化为简洁、防幻觉的提示词段落。"""
    if not facts or not facts.get("valid"):
        return ""
    lines = ["【程序客观结构事实（硬计算，非主观猜测，严禁与以下数据相悖）】"]
    if facts.get("htf_available"):
        hdir = facts["htf_dir"]
        if hdir == "bull":
            dir_cn = "多头（仅允许做多 buy，逆势做空会被硬拦截）"
        elif hdir == "bear":
            dir_cn = "空头（仅允许做空 sell，逆势做多会被硬拦截）"
        else:
            dir_cn = "中性贴线"
        lines.append(
            f"- 大周期 {high_label} 已收盘：收 {facts['htf_close']:.2f} vs EMA20 {facts['htf_ema20']:.2f}"
            f"（偏离 {facts['htf_dist_atr']:+.2f} ATR，近5棒斜率 {facts['htf_slope_atr']:+.2f} ATR）→ 方向：{dir_cn}"
        )
    else:
        lines.append(f"- 大周期 {high_label}：暂无已收盘数据，谨慎控制仓位与方向。")

    min_sl = C.min_sl_atr_for(base_label)
    atr = facts["atr"]
    barb_tag = "【铁丝网警戒：开单将被硬拦截】" if facts["is_barbwire"] else "正常"
    lines.append(
        f"- 当前周期 {base_label}：收盘 {facts['close']:.2f}，EMA20 {facts['ema20']:.2f}，"
        f"ATR≈{atr:.2f}（止损须在 {min_sl:g}~{C.MAX_SL_ATR:g} ATR 即 {min_sl * atr:.2f}~{C.MAX_SL_ATR * atr:.2f} 点）"
    )
    lines.append(
        f"- 均线与震荡度：近20棒穿越EMA20={facts['ema_cross_20']}次（上限{C.GUARD_MAX_EMA_CROSS_20}，{barb_tag}），"
        f"近5棒重叠度={facts['overlap_5']:.2f}"
    )
    lines.append(
        f"- 相对位置：距EMA20(多{facts['ltf_ema_dist_atr_buy']:+.2f}/空{facts['ltf_ema_dist_atr_sell']:+.2f} ATR)，"
        f"近20棒高低 [{facts['low_20']:.2f}, {facts['high_20']:.2f}]"
        f"（做多位置={facts['pos_20_buy']:.2f}，做空位置={facts['pos_20_sell']:.2f}；健康区间 [{C.GUARD_MIN_POS_20BAR:.2f}, {C.GUARD_MAX_POS_20BAR:.2f}]）"
    )
    lines.append(
        f"- 波动脉冲：当前信号棒振幅={facts['sig_bar_range_atr']:.2f} ATR（上限{C.GUARD_MAX_SIG_BAR_ATR:g}），"
        f"近5/20波动扩张比={facts['vol_expand_ratio']:.2f}（上限{C.GUARD_MAX_VOL_EXPAND:g}）"
    )
    return "\n".join(lines)


def check_entry_guardrails(
    action: str,
    side: str,
    entry: float,
    sl: float,
    cycle: str,
    facts: dict,
    *,
    prev_cycle: str = "",
    cycle_streak: int = 1,
    prev_was_range: bool = False,
    cost_bps_roundtrip: float = 0.0,
) -> list[str]:
    """对空仓开新单执行程序级硬拦截，返回违规原因列表（空列表表示放行）。"""
    if not C.HARD_ENTRY_GUARDRAILS:
        return []
    if action not in ("place_stop", "place_limit") or side not in ("buy", "sell"):
        return []
    if not facts or not facts.get("valid"):
        return []

    violations: list[str] = []

    # 1. 震荡区间严禁追突破单
    if C.GUARD_BLOCK_RANGE_STOP and action == "place_stop" and cycle == "震荡区间":
        violations.append("震荡区间禁止挂突破单(place_stop)")

    # 2. 周期翻转滞后确认（防上一棒刚判震荡、下一棒切趋势立刻追突破）
    if (C.GUARD_CYCLE_CONFIRM_BARS > 1 and action == "place_stop"
            and cycle != "震荡区间" and prev_was_range and cycle_streak < C.GUARD_CYCLE_CONFIRM_BARS):
        violations.append(
            f"刚由震荡区间切换为{cycle}仅连续{cycle_streak}棒(<{C.GUARD_CYCLE_CONFIRM_BARS}棒确认)，禁止追突破单"
        )

    # 3. 大周期 EMA20 同向铁律
    if C.GUARD_REQUIRE_HTF_EMA and facts.get("htf_available"):
        hdir = facts.get("htf_dir", "flat")
        if hdir == "bull" and side != "buy":
            violations.append(
                f"逆大周期开空(大周期收{facts['htf_close']:.2f}>EMA20 {facts['htf_ema20']:.2f})"
            )
        elif hdir == "bear" and side != "sell":
            violations.append(
                f"逆大周期开多(大周期收{facts['htf_close']:.2f}<EMA20 {facts['htf_ema20']:.2f})"
            )

    # 4. 铁丝网缠绕拦截
    if facts["ema_cross_20"] > C.GUARD_MAX_EMA_CROSS_20:
        violations.append(
            f"近20棒穿越EMA20达{facts['ema_cross_20']}次(>{C.GUARD_MAX_EMA_CROSS_20}，铁丝网行情)"
        )

    # 5. 逆均线深跌/深涨接飞刀拦截
    ltf_dist = facts["ltf_ema_dist_atr_buy"] if side == "buy" else facts["ltf_ema_dist_atr_sell"]
    if ltf_dist < C.GUARD_MIN_LTF_EMA_DIST_ATR:
        violations.append(
            f"收盘顺向偏离EMA20为{ltf_dist:+.2f} ATR(<{C.GUARD_MIN_LTF_EMA_DIST_ATR:+.2f}，防逆势接飞刀)"
        )

    # 6. 近 20 根区间位置拦截（防极端追高/追低与极端接飞刀）
    span_20 = facts["high_20"] - facts["low_20"]
    pos_close = facts["pos_20_buy"] if side == "buy" else facts["pos_20_sell"]
    if span_20 > 0 and entry > 0:
        pos_entry = ((entry - facts["low_20"]) / span_20) if side == "buy" else ((facts["high_20"] - entry) / span_20)
    else:
        pos_entry = pos_close

    if pos_close < C.GUARD_MIN_POS_20BAR:
        violations.append(
            f"收盘位于近20棒极弱区({pos_close:.2f}<{C.GUARD_MIN_POS_20BAR:.2f}，防接飞刀)"
        )
    if action == "place_stop":
        # 突破单同时卡收盘位与挂单入场位，避免贴着20棒极值追突破
        if max(pos_close, pos_entry) > C.GUARD_MAX_POS_20BAR:
            violations.append(
                f"突破单处于近20棒极端位(收盘{pos_close:.2f}/入场{pos_entry:.2f}>{C.GUARD_MAX_POS_20BAR:.2f}，防追高追低)"
            )
    elif pos_close > C.GUARD_MAX_POS_20BAR and pos_entry > C.GUARD_MAX_POS_20BAR:
        violations.append(
            f"限价单入场仍处于近20棒极端位({pos_entry:.2f}>{C.GUARD_MAX_POS_20BAR:.2f})"
        )

    # 7. 高潮长棒与波动异常扩张拦截
    if facts["sig_bar_range_atr"] > C.GUARD_MAX_SIG_BAR_ATR:
        violations.append(
            f"当前信号棒振幅{facts['sig_bar_range_atr']:.2f} ATR(>{C.GUARD_MAX_SIG_BAR_ATR:g}，高潮棒禁追单)"
        )
    if facts["vol_expand_ratio"] > C.GUARD_MAX_VOL_EXPAND:
        violations.append(
            f"短期波动扩张比{facts['vol_expand_ratio']:.2f}(>{C.GUARD_MAX_VOL_EXPAND:g}，波动失控期)"
        )

    # 8. 成本占比硬拦截（当配置了交易成本时防止超窄止损被手续费榨干）
    if cost_bps_roundtrip > 0 and entry > 0 and sl > 0:
        atr = facts["atr"]
        raw_risk = abs(entry - sl)
        eff_risk = max(raw_risk, C.min_sl_atr_for() * atr) if (C.SL_ATR_ENFORCE and atr > 0) else raw_risk
        if eff_risk > 0:
            est_cost_r = (cost_bps_roundtrip / 10000.0) * entry / eff_risk
            if est_cost_r > C.GUARD_MAX_EST_COST_R:
                violations.append(
                    f"预估双边交易成本达{est_cost_r:.2f}R(>{C.GUARD_MAX_EST_COST_R:.2f}R，风险空间过窄)"
                )

    return violations
