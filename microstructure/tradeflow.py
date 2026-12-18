"""收盘 K 线级主动成交特征。只统计实际可观测窗口，不插值生成更小周期。"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd


_PERIODS = {'1m': 60, '3m': 180, '5m': 300, '15m': 900, '30m': 1800,
            '1h': 3600, '2h': 7200, '4h': 14400, '6h': 21600, '8h': 28800,
            '12h': 43200, '1d': 86400}
_REQUIRED = ['time', 'open', 'close', 'tick_volume', 'taker_buy_volume']


def features(df: pd.DataFrame, interval: str) -> dict:
    """输入按开盘 UTC 秒升序排列的已收盘 K 线。CVD 从最后连续有效段起算。

    efficiency 是有方向的价格变化 / |净主动成交量|，非回归冲击系数；
    cvd_slope 是窗口内每分钟平均净主动成交量。背离只比较最近 20 根收盘。
    """
    missing = {'available': False, 'interval': interval, 'windows': {}, 'text': ''}
    step = _PERIODS.get(interval)
    if not step:
        return dict(missing, reason='unsupported_interval')
    if df is None or df.empty or not set(_REQUIRED).issubset(df.columns):
        return dict(missing, reason='missing_trade_data')
    t, op, close, volume, buy = (pd.to_numeric(df[k], errors='coerce').to_numpy(
        dtype=float, na_value=np.nan) for k in _REQUIRED)
    if not np.isfinite(t).all() or (t != np.floor(t)).any() or (np.diff(t) <= 0).any():
        return dict(missing, reason='invalid_time_order')
    valid = (np.isfinite(op) & np.isfinite(close) & np.isfinite(volume) & np.isfinite(buy)
             & (op > 0) & (close > 0) & (buy >= 0) & (buy <= volume))
    if not valid[-1]:
        return dict(missing, reason='invalid_latest_bar')
    breaks = np.flatnonzero((np.diff(t) != step) | ~valid[:-1])
    start = int(breaks[-1] + 1) if breaks.size else 0
    delta = 2 * buy[start:] - volume[start:]
    cvd = delta.cumsum()
    divergence = None
    div_note = ''
    if len(cvd) >= 20:
        if close[-1] > close[-20:-1].max() and cvd[-1] <= cvd[-20:-1].max():
            divergence = 'bearish'
            div_note = '近20根收盘价创新高，CVD未同步创新高（看跌顶背离候选）'
        elif close[-1] < close[-20:-1].min() and cvd[-1] >= cvd[-20:-1].min():
            divergence = 'bullish'
            div_note = '近20根收盘价创新低，CVD未同步创新低（看涨底背离候选）'
        elif 'high' in df.columns and 'low' in df.columns:
            hi = pd.to_numeric(df['high'], errors='coerce').to_numpy(dtype=float, na_value=np.nan)[start:]
            lo = pd.to_numeric(df['low'], errors='coerce').to_numpy(dtype=float, na_value=np.nan)[start:]
            lookback = min(len(cvd), 40)
            if lookback >= 10 and np.isfinite(hi[-lookback:]).all() and np.isfinite(lo[-lookback:]).all():
                rec_n = 3
                base = len(cvd) - lookback
                prior_end = len(cvd) - rec_n
                p_lo = base + int(np.argmin(lo[base:prior_end]))
                r_lo = prior_end + int(np.argmin(lo[prior_end:]))
                p_hi = base + int(np.argmax(hi[base:prior_end]))
                r_hi = prior_end + int(np.argmax(hi[prior_end:]))
                if lo[r_lo] < lo[p_lo] and cvd[r_lo] > cvd[p_lo] and cvd[-1] >= cvd[r_lo]:
                    divergence = 'bullish'
                    div_note = f'近{lookback}根最低价创新低(含下影)而CVD抬高（看涨底背离候选）'
                elif hi[r_hi] > hi[p_hi] and cvd[r_hi] < cvd[p_hi] and cvd[-1] <= cvd[r_hi]:
                    divergence = 'bearish'
                    div_note = f'近{lookback}根最高价创新高(含上影)而CVD回落（看跌顶背离候选）'
    counts = None
    if 'trade_count' in df:
        counts = pd.to_numeric(df['trade_count'], errors='coerce').to_numpy(dtype=float, na_value=np.nan)
    windows = {}
    for label in dict.fromkeys((interval, '1m', '5m', '15m', '1h', '4h', '1d')):
        seconds = _PERIODS[label]
        n, remainder = divmod(seconds, step)
        if remainder or n > len(delta):
            continue
        total = float(volume[-n:].sum())
        net = float(delta[-n:].sum())
        move = float(close[-1] - op[-n])
        count = None
        if counts is not None:
            c = counts[-n:]
            if np.isfinite(c).all() and (c >= 0).all() and (c == np.floor(c)).all():
                count = int(c.sum())
        windows[label] = {
            'delta': net, 'volume': total, 'trade_count': count,
            'imbalance': net / total if total else None,
            'price_change': move, 'cvd_slope': net / (seconds / 60),
            'efficiency': None if math.isclose(net, 0, abs_tol=1e-12 * total) else move / abs(net),
        }
    summaries = []
    for name, w in windows.items():
        imbalance = f"{w['imbalance']:+.1%}" if w['imbalance'] is not None else '无成交'
        summaries.append(f"{name} Δ{w['delta']:+.5g}({imbalance}) 价变{w['price_change']:+.5g}")
        if w['efficiency'] is not None:
            summaries[-1] += f" 价变/|Δ|={w['efficiency']:+.3g}"
        if w['trade_count'] is not None:
            summaries[-1] += f" {w['trade_count']}笔"
    text = f'已收盘主动成交(Δ=主动买−主动卖)，连续{len(delta)}根{interval} CVD {cvd[-1]:+.5g}；'
    text += '；'.join(summaries)
    if divergence:
        text += '；' + div_note
    return {'available': True, 'interval': interval, 'as_of': int(t[-1]) + step, 'text': text,
            'cvd_start': int(t[start]), 'cvd': float(cvd[-1]), 'delta': float(delta[-1]),
            'imbalance': windows[interval]['imbalance'], 'divergence': divergence,
            'windows': windows}
