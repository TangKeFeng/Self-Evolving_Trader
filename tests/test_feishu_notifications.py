import dataclasses
import unittest
from unittest.mock import patch

import pandas as pd

from sim import engine as E
from web import live


class SyncThread:
    def __init__(self, target=None, args=(), kwargs=None, **_):
        self._target, self._args, self._kwargs = target, args, kwargs or {}

    def start(self):
        self._target(*self._args, **self._kwargs)


class ScriptedDecider:
    def __init__(self, decisions):
        self.decisions = list(decisions)
        self.i = 0

    def plan(self, warmup):
        return E.ZonePlan("上涨通道", 105.0, 95.0, "test")

    def decide(self, ctx, state):
        if self.i < len(self.decisions):
            dec = self.decisions[self.i]
            self.i += 1
            return dec
        return E.BarDecision("hold")


def make_df(ohlc_list):
    rows = []
    t0 = 1_700_000_000
    for k in range(30):
        rows.append({"time": t0 + k * 900, "open": 99.0, "high": 100.0, "low": 98.0,
                     "close": 99.0, "atr": 2.0, "ema20": 99.0, "tick_volume": 10.0})
    for idx, (o, h, l, c) in enumerate(ohlc_list):
        rows.append({"time": t0 + (30 + idx) * 900, "open": float(o), "high": float(h),
                     "low": float(l), "close": float(c), "atr": 2.0, "ema20": 99.0, "tick_volume": 10.0})
    return pd.DataFrame(rows)


class FeishuNotificationTests(unittest.TestCase):
    def _run_bar_and_notify(self, eng, df, j, sent):
        prev_order = dataclasses.replace(eng.runner.state.pending) if eng.runner.state.pending else None
        prev_pos = dataclasses.replace(eng.runner.state.position) if eng.runner.state.position else None
        prev_done = eng.runner.done
        prev_half = bool(prev_pos and prev_pos.half_closed)
        eng.runner.feed(df, j)
        eng._notify_step_events(prev_order, prev_pos, prev_done, prev_half, float(df["close"].iloc[j]))

    def test_order_update_fill_modify_and_exit_feishu_flow(self):
        sent = []
        hook = "https://open.feishu.cn/open-apis/bot/v2/hook/test-token"
        decider = ScriptedDecider([
            # bar 30: 首次挂单
            E.BarDecision("place_stop", "buy", 100.0, 95.0, 105.0, 110.0, reason="突破前高"),
            # bar 31: 未成交，更新挂单（调整入场/止损/止盈）
            E.BarDecision("place_stop", "buy", 100.5, 95.5, 105.5, 112.0, reason="上移挂单"),
            # bar 32: 挂单成交（成交当根不调 decide）
            # bar 33: 持仓后修改止盈（延伸 TP1 与 TP2）
            E.BarDecision("modify", "buy", tp1=107.0, tp2=116.0, upper=105.5, lower=95.0,
                          reason="趋势强劲延伸止盈"),  # 新阻力带从 104 开始，下一根首次触及
            # bar 34: 无效修改（试图拉近 TP2，被规则拦截 → 不应发飞书）
            E.BarDecision("modify", "buy", tp2=110.0, reason="无效收缩"),
        ])
        df = make_df([
            (99, 99.5, 95.0, 98.5),   # 30: 触及下区间，挂单 100
            (98.5, 99.8, 98.0, 99.0), # 31: 未触 100，改挂 100.5
            (99.0, 102.0, 98.8, 101.5), # 32: 成交 @ 100.5
            (101.5, 103.5, 101.0, 103.0), # 33: 修改止盈 105.5->107.0, 112.0->116.0
            (103.0, 104.0, 102.5, 103.5), # 34: 无效修改，不推送
            (103.5, 108.0, 103.0, 107.5), # 35: 命中 TP1 半仓止盈
            (107.5, 117.0, 107.0, 116.5), # 36: 命中 TP2 全部止盈
        ])
        eng = live.LiveEngine(symbol="XAUTUSDT", interval="15m", settings_path=None, heat_cache=None)
        eng.feishu_webhook_url = hook
        eng.runner = E.EpisodeRunner(decider, "ep_feishu_test", use_ticks=False)
        eng.runner.begin(df, 29)

        with patch.object(E.C, "ALLOW_MODIFY", True), \
             patch.object(live, "_send_feishu_text", side_effect=lambda u, t: (sent.append((u, t)), {"ok": True})[1]), \
             patch.object(live.threading, "Thread", SyncThread):
            # bar 30: 首次挂单
            self._run_bar_and_notify(eng, df, 30, sent)
            self.assertEqual(len(sent), 1)
            self.assertIn("【模拟挂单信号】", sent[-1][1])
            self.assertIn("入场：100.0 | 止损：95.0", sent[-1][1])

            # bar 31: 更新挂单
            self._run_bar_and_notify(eng, df, 31, sent)
            self.assertEqual(len(sent), 2)
            self.assertIn("【模拟挂单更新】", sent[-1][1])
            self.assertIn("变更：", sent[-1][1])
            self.assertIn("止盈 2 110.0 → 112.0", sent[-1][1])

            # bar 32: 挂单成交
            self._run_bar_and_notify(eng, df, 32, sent)
            self.assertEqual(len(sent), 3)
            self.assertIn("【模拟挂单成交】", sent[-1][1])
            self.assertIn("多单（突破单）", sent[-1][1])
            self.assertIn("成交入场：100.5 | 止损：95.5", sent[-1][1])
            self.assertIn("止盈 1：105.5 | 止盈 2：112.0", sent[-1][1])

            # bar 33: 修改止盈
            self._run_bar_and_notify(eng, df, 33, sent)
            self.assertEqual(len(sent), 4)
            self.assertIn("【模拟修改止盈止损】", sent[-1][1])
            self.assertIn("止盈 1 105.5 → 107.0", sent[-1][1])
            self.assertIn("止盈 2 112.0 → 116.0", sent[-1][1])
            self.assertIn("理由：", sent[-1][1])

            # bar 34: 无效修改不推送
            self._run_bar_and_notify(eng, df, 34, sent)
            self.assertEqual(decider.i, 4)
            self.assertEqual(len(sent), 4)

            # bar 35: TP1 半仓止盈
            self._run_bar_and_notify(eng, df, 35, sent)
            self.assertEqual(len(sent), 5)
            self.assertIn("【模拟半仓止盈提醒】", sent[-1][1])
            self.assertIn("TP1 平半仓：107.0", sent[-1][1])

            # bar 36: TP2 全平止盈
            self._run_bar_and_notify(eng, df, 36, sent)
            self.assertEqual(len(sent), 6)
            self.assertIn("【模拟平仓提醒】", sent[-1][1])
            self.assertIn("止盈", sent[-1][1])

    def test_same_bar_fill_and_half_exit_preserves_chronological_order(self):
        sent = []
        hook = "https://open.feishu.cn/open-apis/bot/v2/hook/test-token"
        decider = ScriptedDecider([
            E.BarDecision("place_stop", "buy", 100.0, 95.0, 105.0, 110.0, reason="突破"),
        ])
        df = make_df([
            (99, 99.5, 95.0, 98.5),     # 30: 挂单 100
            (99.0, 106.0, 98.8, 105.5), # 31: 同根成交 @ 100 且直接触达 TP1 105
        ])
        eng = live.LiveEngine(symbol="XAUTUSDT", interval="15m", settings_path=None, heat_cache=None)
        eng.feishu_webhook_url = hook
        eng.runner = E.EpisodeRunner(decider, "ep_same_bar", use_ticks=False)
        eng.runner.begin(df, 29)

        with patch.object(E.C, "ALLOW_MODIFY", True), \
             patch.object(live, "_send_feishu_text", side_effect=lambda u, t: (sent.append((u, t)), {"ok": True})[1]), \
             patch.object(live.threading, "Thread", SyncThread):
            self._run_bar_and_notify(eng, df, 30, sent)
            self.assertEqual(len(sent), 1)
            self._run_bar_and_notify(eng, df, 31, sent)
            self.assertEqual(len(sent), 3)
            self.assertIn("【模拟挂单成交】", sent[1][1])
            self.assertIn("【模拟半仓止盈提醒】", sent[2][1])


if __name__ == "__main__":
    unittest.main()
