import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from web import live, mt5_feed


def _make_engine(tmp_path, *, source="binance_spot", symbol="BTCUSDT", interval="15m", instance_id="m1"):
    e = live.LiveEngine(
        symbol,
        interval,
        source=source,
        instance_id=instance_id,
        heat_cache=tmp_path / "cache.jsonl",
        settings_path=None,
    )
    e.m15 = pd.DataFrame(
        dict(
            time=[i * e.tf_sec for i in range(10)],
            open=100.0,
            high=101.0,
            low=99.0,
            close=100.0,
            atr=2.0,
            tick_volume=1.0,
        )
    )
    e.h1 = pd.DataFrame(dict(time=[0], close=[100.0]))
    e.price = 100.0
    e.orderflow_on = e.heat_ai_on = False
    return e


def test_mt5_clock_offset_calibration_and_stale_symbol_guard(monkeypatch):
    monkeypatch.setattr(mt5_feed, "_server_offset", None)
    monkeypatch.setattr(mt5_feed, "_last_tick_times", {})

    utc_now = 1_700_000_300.0  # :05:00
    broker_offset = 7200  # UTC+2
    bar_open = int(utc_now + broker_offset) - 300  # 15m bar opened 5 min ago in broker time

    fake_mt5 = SimpleNamespace(
        symbol_info_tick=lambda sym: SimpleNamespace(
            time=int(utc_now + broker_offset) - 3 if sym == "EURUSD" else int(utc_now + broker_offset) - 2400
        )
    )

    with patch.object(mt5_feed.time, "time", return_value=utc_now):
        # First live symbol calibrates offset to +7200
        mt5_feed._update_clock_offset(fake_mt5, "EURUSD", {"time": bar_open}, 900)
        assert mt5_feed._server_offset == 7200
        assert mt5_feed.server_now() == utc_now + 7200

        # A second symbol in a break (stale tick, no tick advance) must not corrupt the offset
        stale_open = int(utc_now + broker_offset) - 2700
        mt5_feed._update_clock_offset(fake_mt5, "XAUUSD", {"time": stale_open}, 900)
        assert mt5_feed._server_offset == 7200
        mt5_feed._update_clock_offset(fake_mt5, "XAUUSD", {"time": stale_open}, 900)
        assert mt5_feed._server_offset == 7200


def test_state_countdown_uses_mt5_server_now_and_clamps(tmp_path, monkeypatch):
    monkeypatch.setattr(mt5_feed, "_server_offset", 7200)
    e = _make_engine(tmp_path, source="mt5", symbol="XAUUSD", interval="15m")

    utc_now = 1_700_000_300.0
    broker_now = utc_now + 7200
    e.forming = {"time": int(broker_now) - 300, "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0}

    with patch.object(mt5_feed.time, "time", return_value=utc_now):
        st = e.state()
    assert st["countdown"] == 600
    assert st["tf_sec"] == 900

    # Slight negative clock skew (forming bar slightly ahead of local clock) clamps to tf_sec
    e2 = _make_engine(tmp_path, source="binance_spot", symbol="BTCUSDT", interval="4h")
    e2.forming = {"time": int(utc_now) + 5, "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0}
    with patch.object(live.time, "time", return_value=utc_now):
        st2 = e2.state()
    assert st2["countdown"] == 14400
    assert st2["tf_sec"] == 14400


def test_pending_switch_reports_booting_and_applies_without_context_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(live, "LIVE_EP_DIR", tmp_path / "episodes")
    monkeypatch.setattr(live, "LIVE_CARDS_DIR", tmp_path / "cards")
    e = _make_engine(tmp_path, source="binance_spot", symbol="BTCUSDT", interval="15m", instance_id="m2")
    e.forming = {"time": int(time.time()) - 100, "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0}

    res = e.request_switch("BTCUSDT", "4h", "binance_spot", save_on_change=False)
    assert res["ok"]

    # Before _apply_switch runs, state() already reports booting with target interval instead of old countdown
    st = e.state()
    assert st["booting"] is True
    assert st["interval"] == "4h"
    assert "countdown" not in st

    # Hold class-level _context_lock on another thread (simulating another market calling LLM)
    held = threading.Event()
    release = threading.Event()

    def hold_context():
        with live.LiveEngine._context_lock:
            held.set()
            release.wait(5)

    t = threading.Thread(target=hold_context)
    t.start()
    try:
        assert held.wait(2)
        # Since e has no active episode, _apply_switch should succeed immediately without blocking on _context_lock
        e._apply_switch()
        assert e.interval == "4h"
        assert e.high_interval == "1d"
        assert e.tf_sec == 14400
        assert e.switch_req is None
    finally:
        release.set()
        t.join(timeout=2)
