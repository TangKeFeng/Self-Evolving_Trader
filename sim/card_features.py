"""经验卡的可比特征：只使用决策时可见、无价格单位的量；不使用动作或结果。

2.0 升级：除了订单流/盘口/期权特征外，新增纯 K 线价格行为结构指纹（pa.*），
确保 MT5、国内期货、历史回测等无订单流场景也能按相似行情结构精准召回历史案例。
"""
from __future__ import annotations
import math


def features(context: dict | None, pa_facts: dict | None = None) -> dict:
    ctx = context or {}
    result = {}

    def take(prefix, data, names):
        for name in names.split():
            value = data.get(name)
            if isinstance(value, str) and value:
                result[f'{prefix}.{name}'] = value[:60]
            elif isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
                result[f'{prefix}.{name}'] = float(value)

    flow = ctx.get('flow') or {}
    if flow.get('available', True):
        take('flow', flow, 'imbalance divergence delta_zscore cvd_direction')
        for key in ('delta', 'cvd_slope'):
            value = flow.get(key)
            if isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value):
                result[f'flow.{key}_sign'] = 'positive' if value > 0 else 'negative' if value < 0 else 'flat'
    take('profile', ctx.get('profile') or {},
         'location poc_migration value_area_shift event distance_poc_atr distance_vah_atr distance_val_atr')
    book = ctx.get('book') or {}
    if book.get('quality', 'live') == 'live':
        take('book', book, 'obi spread_bps')
        ofi = book.get('ofi_1m')
        if isinstance(ofi, (float, int)) and not isinstance(ofi, bool) and math.isfinite(ofi):
            result['book.ofi_sign'] = 'positive' if ofi > 0 else 'negative' if ofi < 0 else 'flat'
    snapshot = ctx.get('options') or {}
    options = snapshot.get('options') or snapshot
    expiries = options.get('expiries') or []
    take('options', expiries[0] if expiries else options, 'atm_iv rr25 hours_to_expiry pcr_oi')
    take('futures', ctx.get('futures') or snapshot.get('futures') or {}, 'oi_change_pct taker_ratio account_ratio')
    for event in (ctx.get('events') or [])[:8]:
        if isinstance(event, dict):
            event = event.get('event') or event.get('type')
        if isinstance(event, str) and event:
            result['event.' + event[:60]] = True

    # 价格行为无量纲结构指纹（仅使用 ATR 归一化与比率特征，无绝对价格，可跨品种比较）
    pa = pa_facts if pa_facts is not None else ctx.get('pa_facts')
    if isinstance(pa, dict) and pa.get('valid'):
        if pa.get('htf_available'):
            take('pa', pa, 'htf_dir htf_dist_atr htf_slope_atr')
        take('pa', pa, 'ema_cross_20 overlap_5 ltf_ema_dist_atr_buy pos_20_buy sig_bar_range_atr vol_expand_ratio')

    return result


# 差值达到此尺度按完全不相似计；各数据源先单独平均，避免字段较多的模块支配检索。
_SCALES = {
    'atm_iv': .25, 'rr25': .1, 'hours_to_expiry': 168, 'spread_bps': 10,
    'delta_zscore': 3, 'oi_change_pct': 5,
    # PA 结构指纹尺度
    'htf_dist_atr': 2.5, 'htf_slope_atr': 1.2, 'ema_cross_20': 4.0,
    'overlap_5': 0.45, 'ltf_ema_dist_atr_buy': 1.5, 'pos_20_buy': 0.45,
    'sig_bar_range_atr': 1.5, 'vol_expand_ratio': 0.6,
}


def similarity(query: dict, candidate: dict) -> float:
    groups = {}
    for key, target in query.items():
        section, name = key.split('.', 1)
        other = candidate.get(key)
        if other is None:
            score = 0.0
        elif isinstance(target, (int, float)) and isinstance(other, (int, float)) and not isinstance(target, bool) and not isinstance(other, bool):
            score = max(0., 1.0 - abs(target - other) / _SCALES.get(name, 1.0))
        else:
            score = float(target == other)
        groups.setdefault(section, []).append(score)
    return sum(sum(v) / len(v) for v in groups.values()) / len(groups) if groups else 0.
