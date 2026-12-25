from unittest.mock import Mock, patch

import pandas as pd
import pytest

from sim import config as C, cards
from sim.engine import BarDecision, ZonePlan
from web import live


class SyncThread:
    def __init__(self, target=None, args=(), kwargs=None, **_):
        self._target, self._args, self._kwargs = target, args, kwargs or {}

    def start(self):
        self._target(*self._args, **self._kwargs)


def make_bar(t, o=99.0, h=100.0, l=98.0, c=99.0):
    return dict(time=int(t), open=float(o), high=float(h), low=float(l),
                close=float(c), tick_volume=10.0)


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(live, 'LIVE_EP_DIR', tmp_path / 'episodes')
    monkeypatch.setattr(live, 'LIVE_CARDS_DIR', tmp_path / 'live_cards')
    monkeypatch.setattr(C, 'CARDS_DIR', tmp_path / 'cards')
    monkeypatch.setattr(live.D, 'h1_closed_before', lambda *args: pd.DataFrame())

    rows = [make_bar(i * 900) for i in range(C.WARMUP_BARS + 5)]
    state = {'forming': None}

    def klines(*args):
        return pd.DataFrame(rows[-600:]), state['forming']

    monkeypatch.setattr(live.SPOT, 'klines', klines)
    monkeypatch.setattr(live.AIDecider, 'plan', Mock(return_value=ZonePlan('上涨通道', 105.0, 95.0)))
    decide = Mock(return_value=BarDecision('place_stop', 'buy', 100.0, 95.0, 105.0, 110.0, reason='突破'))
    monkeypatch.setattr(live.AIDecider, 'decide', decide)

    def boot(hook: str = ''):
        e = live.LiveEngine('BTCUSDT', source='binance_spot',
                            settings_path=tmp_path / 'settings.json', heat_cache=None)
        e._heat_feeds.clear()
        e.feishu_webhook_url = hook
        e._bootstrap()
        return e

    e = boot()
    e._worker_step()               # 开局 plan
    e._decision_requested = True
    e._worker_step()               # 手动触发挂买突破单 @ 100, SL=95, TP1=105, TP2=110
    assert e.runner.state.pending is not None
    return e, boot, rows, state, decide


def _close_bar(e, rows, o, h, l, c):
    t = int(rows[-1]['time']) + 900
    rows.append(make_bar(t, o, h, l, c))
    base = e.m15.drop(columns=['atr', 'ema20', 'close_time'], errors='ignore')
    e.m15 = live.F.add_indicators(pd.concat([base, pd.DataFrame([rows[-1]])], ignore_index=True), '15m')
    e.queue.append(len(e.m15) - 1)
    return t


def _open_position(e, rows, decide):
    """正常收盘成交持有多单：entry=100, sl=95, tp1=105, tp2=110。"""
    decide.return_value = BarDecision('hold')
    _close_bar(e, rows, 99.0, 101.0, 98.8, 100.8)
    e._worker_step()
    assert e.runner.state.position is not None and not e.runner.done


def test_position_reviews_only_new_zone_contacts_across_restart(env, monkeypatch):
    monkeypatch.setattr(C, 'SKIP_IN_POSITION_AI', False)
    e, boot, rows, _, decide = env
    _open_position(e, rows, decide)
    decide.reset_mock()

    def close(high, low, calls):
        _close_bar(e, rows, 100, high, low, 100)
        e._worker_step()
        assert decide.call_count == calls

    for _ in range(6):
        close(102, 98, 0)  # 不能按固定间隔调用
    assert e.state()['last_decision']['action'] == 'filled'
    assert e.runner.step == 7
    close(103.5, 99, 1)  # 影线刚好触及阻力带下沿
    e = boot()
    close(104, 99, 1)    # 重启后不在同一带重复分析
    close(104, 96, 2)    # 仍碰阻力，同时新碰支撑，只调用一次
    close(104, 96, 2)
    close(102, 96, 2)    # 离开阻力但仍碰支撑
    close(104, 96, 3)
    close(102, 98, 3)
    close(102, 96.5, 4)  # 支撑带上沿
    close(104, 94, 4)    # 新碰阻力但触发止损，优先结算
    assert e.runner.done and e.runner.ep.outcome == '止损'


def test_local_monitoring_still_settles_targets_and_timeout(env, monkeypatch):
    monkeypatch.setattr(C, 'TP1_BREAKEVEN', False)
    e, _, rows, _, decide = env
    _open_position(e, rows, decide)
    decide.reset_mock()
    e.runner.upper_band = (115, 118)  # TP1 位于两带之间
    monkeypatch.setattr(C, 'MAX_BARS', e.runner.step + 2)
    _close_bar(e, rows, 100, 106, 99, 105)
    e._worker_step()
    assert e.runner.state.position.half_closed
    assert e.state()['last_decision']['action'] == 'tp1_partial'
    _close_bar(e, rows, 105, 106, 100, 102)
    e._worker_step()
    assert e.runner.done and e.runner.ep.outcome == '超时平仓'
    assert e.runner.ep.result_R == pytest.approx(.7)
    decide.assert_not_called()


def test_intrabar_sl_settles_before_bar_close_and_finalizes(env):
    e, boot, rows, state, decide = env
    sent = []
    with patch.object(live, '_send_feishu_text', side_effect=lambda u, t: (sent.append(t), {'ok': True})[1]), \
         patch.object(live.threading, 'Thread', SyncThread):
        e.feishu_webhook_url = 'https://open.feishu.cn/open-apis/bot/v2/hook/test-intrabar'
        _open_position(e, rows, decide)
        sent.clear()
        eid = e.runner.episode_id

        # 下一根仍在走（未收盘，queue 为空），价格打到止损 95
        fm_t = int(e.m15['time'].iloc[-1]) + 900
        e.forming = make_bar(fm_t, 100.8, 101.0, 94.5, 94.8)
        e.price = 94.8
        assert not e.queue

        delay = e._worker_step()
        assert delay == 0
        assert e.runner.done
        assert e.runner.ep.outcome == '止损'
        assert e.runner.ep.result_R == pytest.approx(-1.0)
        assert e.runner.ep.steps[-1]['extra'].get('intrabar') is True
        assert any('【模拟平仓提醒】' in m and '止损' in m for m in sent)

        # 下一步立刻收尾落盘、写经验卡并开新局（不报 IndexError）
        e._worker_step()
        assert len(e.history) == 1 and e.history[0]['episode_id'] == eid
        assert e.history[0]['outcome'] == '止损'
        assert e.runner is not None and e.runner.episode_id != eid
        saved = cards.load_cards('上涨通道')
        assert any(c['meta']['episode'] == eid for c in saved)


def test_intrabar_tp1_half_close_then_bar_close_no_duplicate_then_tp2(env, monkeypatch):
    monkeypatch.setattr(C, 'SKIP_IN_POSITION_AI', False)
    e, boot, rows, state, decide = env
    sent = []
    with patch.object(live, '_send_feishu_text', side_effect=lambda u, t: (sent.append(t), {'ok': True})[1]), \
         patch.object(live.threading, 'Thread', SyncThread):
        e.feishu_webhook_url = 'https://open.feishu.cn/open-apis/bot/v2/hook/test-intrabar'
        _open_position(e, rows, decide)
        sent.clear()

        fm_t = int(e.m15['time'].iloc[-1]) + 900
        # 1) 盘中触及 TP1=105 -> 立刻半仓止盈并发一次飞书，同时时间线立刻出现 tp1_partial
        e.forming = make_bar(fm_t, 100.8, 105.5, 100.5, 105.2)
        e.price = 105.2
        assert e._worker_step() == 0
        assert not e.runner.done
        assert e.runner.state.position.half_closed is True
        assert e.runner.state.position.realized_R == pytest.approx(0.5)
        assert e.runner.state.position.tp1_t == fm_t
        assert e.runner.state.position.tp1_settled_at is not None
        assert len(sent) == 1 and '【模拟半仓止盈提醒】' in sent[0]
        tl_now = e.state()['timeline']
        tp1_items = [x for x in tl_now if x.get('action') == 'tp1_partial']
        assert len(tp1_items) == 1
        assert tp1_items[0]['t'] == fm_t
        assert tp1_items[0]['exit'] == pytest.approx(105.0)
        assert tp1_items[0]['realized_R'] == pytest.approx(0.5)
        assert tp1_items[0]['settled_at'] == e.runner.state.position.tp1_settled_at

        # 2) 同根后续轮询未触 SL/TP2 -> 不重复结算、不重复推送
        e.forming = make_bar(fm_t, 100.8, 105.8, 100.5, 103.5)
        e.price = 103.5
        assert e._worker_step() == 0.5
        assert len(sent) == 1

        # 3) 该根正常收盘（仍未到 TP2/SL）-> 保持半仓且不重复加 realized_R、不重发 TP1 飞书、时间线仍只有 1 条 tp1_partial
        _close_bar(e, rows, 100.8, 105.8, 100.5, 104.0)
        e.forming = None
        e._worker_step()
        assert not e.runner.done
        assert e.runner.state.position.half_closed is True
        assert e.runner.state.position.realized_R == pytest.approx(0.5)
        assert len(sent) == 1
        assert decide.call_count == 2  # 开仓后第一次收盘正常调用 AI decide
        tl_after = e.state()['timeline']
        tp1_after = [x for x in tl_after if x.get('action') == 'tp1_partial']
        assert len(tp1_after) == 1
        assert tp1_after[0]['t'] == fm_t

        # 4) 下一根盘中触及 TP2=110 -> 立刻全平止盈 (+1.5R)，结局后历史记录也保留唯一一条 tp1_partial
        fm_t2 = int(e.m15['time'].iloc[-1]) + 900
        e.forming = make_bar(fm_t2, 104.0, 110.5, 103.8, 110.2)
        e.price = 110.2
        assert e._worker_step() == 0
        assert e.runner.done
        assert e.runner.ep.outcome == '止盈'
        assert e.runner.ep.result_R == pytest.approx(1.5)
        assert len(sent) == 2 and '【模拟平仓提醒】' in sent[1] and '含 TP1 已平半仓' in sent[1]
        e._worker_step()
        hist_tp1 = [x for x in e.history[-1]['steps'] if x.get('action') == 'tp1_partial']
        assert len(hist_tp1) == 1
        assert hist_tp1[0]['t'] == fm_t and hist_tp1[0]['exit'] == pytest.approx(105.0)


def test_intrabar_tp1_then_sl_same_forming_bar_preserves_order(env, monkeypatch):
    monkeypatch.setattr(C, 'TP1_BREAKEVEN', False)
    e, boot, rows, state, decide = env
    sent = []
    with patch.object(live, '_send_feishu_text', side_effect=lambda u, t: (sent.append(t), {'ok': True})[1]), \
         patch.object(live.threading, 'Thread', SyncThread):
        e.feishu_webhook_url = 'https://open.feishu.cn/open-apis/bot/v2/hook/test-intrabar'
        _open_position(e, rows, decide)
        sent.clear()

        fm_t = int(e.m15['time'].iloc[-1]) + 900
        # 同一根先涨到 TP1=105
        e.forming = make_bar(fm_t, 100.8, 105.5, 100.5, 105.2)
        e.price = 105.2
        assert e._worker_step() == 0
        assert e.runner.state.position.half_closed and not e.runner.done

        # 同一根稍后又跌破 SL=95 -> 剩余半仓止损，总盈亏应为 0.0R（而非 -1.0R）
        e.forming = make_bar(fm_t, 100.8, 105.5, 94.5, 94.8)
        e.price = 94.8
        assert e._worker_step() == 0
        assert e.runner.done
        assert e.runner.ep.outcome == '止损'
        assert e.runner.ep.result_R == pytest.approx(0.0)
        assert len(sent) == 2
        assert '【模拟半仓止盈提醒】' in sent[0]
        assert '【模拟平仓提醒】' in sent[1]


def test_intrabar_reverse_exit_settles_immediately(env, monkeypatch):
    monkeypatch.setattr(C, 'ALLOW_REVERSE_EXIT', True)
    e, boot, rows, state, decide = env
    sent = []
    with patch.object(live, '_send_feishu_text', side_effect=lambda u, t: (sent.append(t), {'ok': True})[1]), \
         patch.object(live.threading, 'Thread', SyncThread):
        e.feishu_webhook_url = 'https://open.feishu.cn/open-apis/bot/v2/hook/test-intrabar'
        _open_position(e, rows, decide)
        # 先在区间之间等待，触及阻力带才挂反向突破平仓单 @ 98
        decide.return_value = BarDecision('place_stop', 'sell', 98.0, 0.0, 0.0, 0.0, reason='跌破结构离场')
        _close_bar(e, rows, 100.8, 102.0, 99.5, 100.0)
        e._worker_step()
        assert e.runner.state.pending is None
        _close_bar(e, rows, 100.0, 104.0, 99.5, 100.0)
        e._worker_step()
        assert e.runner.state.pending is not None and e.runner.state.pending.entry == 98.0
        sent.clear()

        # 盘中触及 98 -> 立刻触发反向平仓，不等收盘
        fm_t = int(e.m15['time'].iloc[-1]) + 900
        e.forming = make_bar(fm_t, 100.0, 100.2, 97.6, 97.8)
        e.price = 97.8
        assert e._worker_step() == 0
        assert e.runner.done
        assert e.runner.ep.outcome == '反向平仓'
        assert e.runner.ep.result_R == pytest.approx(-0.4)
        assert e.runner.state.pending is None
        assert len(sent) == 1 and '反向平仓' in sent[0]


def test_intrabar_fill_no_false_prefill_sl_and_clean_close_handoff(env):
    e, boot, rows, state, decide = env
    sent = []
    with patch.object(live, '_send_feishu_text', side_effect=lambda u, t: (sent.append(t), {'ok': True})[1]), \
         patch.object(live.threading, 'Thread', SyncThread):
        e.feishu_webhook_url = 'https://open.feishu.cn/open-apis/bot/v2/hook/test-intrabar'
        # 清除手动挂单窗口，模拟正常收盘后已存在的开仓挂单（buy stop @ 100, sl=95, tp1=105, tp2=110）
        e._order_window = None
        decide.side_effect = AssertionError('entry bar must not call decide')
        fm_t = int(e.m15['time'].iloc[-1]) + 900

        # 1) 盘中先跌到 94（成交前），随后拉起突破 100 触发买单 -> 立即成交，但绝不能被成交前的 94 误止损
        e.forming = make_bar(fm_t, 99.0, 100.5, 94.0, 100.2)
        e.price = 100.2
        assert e._worker_step() == 0
        assert e.runner.state.position is not None and not e.runner.done
        assert e.runner.state.pending is None
        assert len(sent) == 1 and '【模拟挂单成交】' in sent[0]

        # 2) 同根继续拉到 TP1=105.5 -> 立刻半仓止盈，且仍不被成交前 94 误止损
        e.forming = make_bar(fm_t, 99.0, 105.5, 94.0, 105.2)
        e.price = 105.2
        assert e._worker_step() == 0
        assert not e.runner.done and e.runner.state.position.half_closed
        assert len(sent) == 2 and '【模拟半仓止盈提醒】' in sent[1]

        # 3) 重启恢复后该根收盘 -> 正常同步 bar_index，不重复成交/不误止损/不调 decide
        e = boot('https://open.feishu.cn/open-apis/bot/v2/hook/test-intrabar')
        assert e._intrabar_fill is not None and e._intrabar_fill['time'] == fm_t
        _close_bar(e, rows, 99.0, 105.5, 94.0, 104.0)
        e.forming = None
        e._worker_step()
        assert not e.runner.done
        assert e.runner.state.position.half_closed
        assert e._intrabar_fill is None
        filled_step = [s for s in e.runner.ep.steps if (s.get('decision') or {}).get('action') == 'filled'][-1]
        assert filled_step['bar_index'] == len(e.m15) - 1
        assert len(sent) == 2


def test_intrabar_fill_then_postfill_sl_triggers_immediately(env):
    e, boot, rows, state, decide = env
    sent = []
    with patch.object(live, '_send_feishu_text', side_effect=lambda u, t: (sent.append(t), {'ok': True})[1]), \
         patch.object(live.threading, 'Thread', SyncThread):
        e.feishu_webhook_url = 'https://open.feishu.cn/open-apis/bot/v2/hook/test-intrabar'
        e._order_window = None
        fm_t = int(e.m15['time'].iloc[-1]) + 900

        # 成交前曾到 94，随后上穿 100 成交
        e.forming = make_bar(fm_t, 99.0, 100.5, 94.0, 100.2)
        e.price = 100.2
        assert e._worker_step() == 0
        assert e.runner.state.position is not None and not e.runner.done

        # 成交后现价真的回落到 94.5 <= SL 95 -> 立刻盘中止损
        e.forming = make_bar(fm_t, 99.0, 100.5, 94.0, 94.5)
        e.price = 94.5
        assert e._worker_step() == 0
        assert e.runner.done
        assert e.runner.ep.outcome == '止损'
        assert e.runner.ep.result_R == pytest.approx(-1.0)
        assert len(sent) == 2 and '【模拟平仓提醒】' in sent[1]
