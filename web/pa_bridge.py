"""Bridge: Self-Evolving Trader AI order signals -> PA Agent real Binance auto-trading.

Reuses PA Agent's config/settings.json (DPAPI-encrypted API keys, risk settings,
confirm mode) and its execution pipeline (validation, sizing, brackets, daily-loss
breaker, fill monitor).  Active only when PA Agent's ``binance_trading.enabled``
is true and API keys are configured.

Event mapping (from web.live.LiveEngine._notify_step_events):
    new pending order  -> place real 限价单/突破单 entry + bracket
    pending canceled   -> cancel real pending entry order
    position modified  -> replace real TP1/TP2 orders with new targets
    episode finished   -> cancel protection orders + flatten remaining position
"""
from __future__ import annotations

import json
import time
import logging
import queue
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

_LOG = logging.getLogger("pa_bridge")

PA_AGENT_ROOT = Path(
    __import__("os").environ.get("PA_AGENT_ROOT")
    or (Path(__file__).resolve().parents[2] / "PA_Agent")
)
STATE_FILE = Path(__file__).resolve().parent / ".pa_bridge_state.json"
LOG_FILE = Path(__file__).resolve().parent / ".pa_bridge.jsonl"

_PA_PATH_READY = False
_lock = threading.RLock()
_state: dict[str, dict[str, Any]] = {}
_expected: dict[str, str] = {}
_task_queue: "queue.Queue[tuple[str, dict[str, Any]]]" = queue.Queue()
_worker: threading.Thread | None = None
_resume_done = False
_active_cache: tuple[float, bool] = (0.0, False)
_EMAIL_BATCH_DELAY_S = 2.5
_email_events: list[dict[str, Any]] = []
_email_timer: threading.Timer | None = None


def log_event(event: str, **data: Any) -> None:
    try:
        rec: dict[str, Any] = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "event": event}
        rec.update(data)
        with LOG_FILE.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        print(
            "[PA_BRIDGE] " + event + " " + json.dumps(data, ensure_ascii=False, default=str)[:500],
            flush=True,
        )
    except Exception:  # noqa: BLE001
        pass


def _ensure_pa_path() -> None:
    global _PA_PATH_READY
    if _PA_PATH_READY:
        return
    root = str(PA_AGENT_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    _PA_PATH_READY = True


def _load_pa_cfg() -> Any:
    """Load PA Agent binance_trading settings (fresh from settings.json)."""
    _ensure_pa_path()
    from pa_agent.config.paths import SETTINGS_JSON_PATH
    from pa_agent.config.settings import load_settings

    settings = load_settings(SETTINGS_JSON_PATH)
    return getattr(settings, "binance_trading", None)


def _bridge_active() -> bool:
    global _active_cache
    now = time.monotonic()
    if now - _active_cache[0] < 2.0:
        return _active_cache[1]
    active = False
    try:
        cfg = _load_pa_cfg()
        if cfg is not None and getattr(cfg, "enabled", False):
            if getattr(cfg, "paper_mode", False):
                active = True
            else:
                active = bool(
                    (cfg.testnet_api_key_enc and cfg.testnet_api_secret_enc)
                    or (cfg.api_key_enc and cfg.api_secret_enc)
                )
    except Exception:  # noqa: BLE001
        active = False
    _active_cache = (now, active)
    return active


def _load_state() -> None:
    global _state
    try:
        data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        _state = data if isinstance(data, dict) else {}
    except Exception:  # noqa: BLE001
        _state = {}


def _save_state() -> None:
    try:
        STATE_FILE.write_text(
            json.dumps(_state, ensure_ascii=False, indent=1, default=str), encoding="utf-8"
        )
    except Exception:  # noqa: BLE001
        pass


def _record(inst: str, **fields: Any) -> None:
    with _lock:
        cur = dict(_state.get(inst) or {})
        cur.update(fields)
        cur["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        _state[inst] = cur
        _save_state()


def _get_tracked_trade_id(inst: str) -> str | None:
    with _lock:
        tid = (_state.get(inst) or {}).get("trade_id")
    return str(tid) if tid else None


def _fingerprint(order: Any) -> str:
    return (
        f"{order.kind}|{order.side}|{float(order.entry):g}|{float(order.sl):g}"
        f"|{float(order.tp1):g}|{float(order.tp2):g}"
    )


# ── worker plumbing ───────────────────────────────────────────────────────────


def _enqueue(action: str, payload: dict[str, Any]) -> None:
    _ensure_worker()
    _task_queue.put((action, payload))


def start() -> None:
    """Start bridge worker at server boot so pending PA monitors are resumed after restart."""
    if _bridge_active():
        _ensure_worker()


def _ensure_worker() -> None:
    global _worker, _resume_done
    with _lock:
        if _worker is not None and _worker.is_alive():
            return
        _load_state()
        _worker = threading.Thread(target=_worker_loop, name="pa-bridge-worker", daemon=True)
        _worker.start()


def _worker_loop() -> None:
    global _resume_done
    if not _resume_done:
        _resume_done = True
        try:
            cfg = _load_pa_cfg()
            if cfg is not None and getattr(cfg, "enabled", False):
                from pa_agent.trading.auto_trade import resume_pending_trades

                resume_pending_trades(cfg)
                log_event("bridge_ready", confirm_mode=getattr(cfg, "confirm_mode", "?"),
                          testnet=bool(getattr(cfg, "testnet", False)))
        except Exception as exc:  # noqa: BLE001
            log_event("bridge_init_error", error=str(exc))
    while True:
        action, payload = _task_queue.get()
        try:
            if action == "place":
                _do_place(payload)
            elif action == "cancel":
                _do_cancel(payload)
            elif action == "modify":
                _do_modify(payload)
            elif action == "close":
                _do_close(payload)
        except Exception as exc:  # noqa: BLE001
            log_event("task_error", action=action, error=str(exc))


# ── engine hooks (called from LiveEngine threads) ─────────────────────────────


def handle_step_events(
    engine: Any,
    previous_order: Any,
    previous_position: Any,
    previous_done: bool,
    previous_half_closed: bool,
) -> None:
    """Observe per-bar state transitions and enqueue real-order tasks."""
    if not _bridge_active():
        return
    if not getattr(engine, "trade_enabled", True):
        return
    runner = getattr(engine, "runner", None)
    if runner is None:
        return
    state = getattr(runner, "state", None)
    if state is None:
        return
    inst = str(getattr(engine, "instance_id", "default") or "default")
    symbol = str(getattr(engine, "symbol", "") or "")
    interval = str(getattr(engine, "interval", "") or "")
    episode_id = str(getattr(runner, "episode_id", "") or "")
    cur_order = getattr(state, "pending", None)
    cur_pos = getattr(state, "position", None)
    cur_done = bool(getattr(runner, "done", False))

    is_entry_order = (
        cur_order is not None
        and cur_pos is None
        and float(getattr(cur_order, "sl", 0.0) or 0.0) > 0
        and float(getattr(cur_order, "tp1", 0.0) or 0.0) > 0
        and float(getattr(cur_order, "tp2", 0.0) or 0.0) > 0
    )
    fp = _fingerprint(cur_order) if is_entry_order else ""
    with _lock:
        if is_entry_order:
            _expected[inst] = fp
        elif cur_order is None and previous_order is not None and cur_pos is None:
            # 挂单被撤销（未成交）时清空，让排队中的 place 任务判定过期。
            _expected[inst] = ""
        # pending -> position（盘中瞬间成交）保持 fp 不变，
        # 否则紧接着的 place 任务会被误判为 stale，实盘订单不会发出。

    if cur_order != previous_order:
        if is_entry_order:
            _enqueue(
                "place",
                {
                    "inst": inst,
                    "episode_id": episode_id,
                    "symbol": symbol,
                    "interval": interval,
                    "fp": fp,
                    "order": {
                        "kind": str(cur_order.kind),
                        "side": str(cur_order.side),
                        "entry": float(cur_order.entry),
                        "sl": float(cur_order.sl),
                        "tp1": float(cur_order.tp1),
                        "tp2": float(cur_order.tp2),
                    },
                },
            )
            log_event(
                "signal_detected",
                inst=inst,
                symbol=symbol,
                kind=cur_order.kind,
                side=cur_order.side,
                entry=cur_order.entry,
                sl=cur_order.sl,
                tp1=cur_order.tp1,
                tp2=cur_order.tp2,
            )
        elif cur_order is None and previous_order is not None:
            if cur_pos is not None:
                # pending -> position is an intrabar fill, not a cancel
                log_event(
                    "fill_detected",
                    inst=inst,
                    symbol=symbol,
                    episode_id=episode_id,
                    entry=float(getattr(cur_pos, "entry", 0.0) or 0.0),
                )
            else:
                _enqueue("cancel", {"inst": inst, "symbol": symbol, "reason": "pending_canceled"})
        else:
            log_event(
                "skip_non_entry_order",
                inst=inst,
                symbol=symbol,
                kind=getattr(cur_order, "kind", ""),
                side=getattr(cur_order, "side", ""),
            )

    if previous_position is not None and cur_pos is not None and not cur_done:
        changed = any(
            getattr(previous_position, f, None) != getattr(cur_pos, f, None)
            for f in ("sl", "tp1", "tp2")
        )
        if changed:
            _enqueue(
                "modify",
                {
                    "inst": inst,
                    "episode_id": episode_id,
                    "symbol": symbol,
                    "sl": float(getattr(cur_pos, "sl", 0.0) or 0.0),
                    "tp1": float(getattr(cur_pos, "tp1", 0.0) or 0.0),
                    "tp2": float(getattr(cur_pos, "tp2", 0.0) or 0.0),
                    "half_closed": bool(getattr(cur_pos, "half_closed", False)),
                },
            )

    if cur_done and not previous_done:
        _enqueue(
            "close",
            {
                "inst": inst,
                "episode_id": episode_id,
                "symbol": symbol,
                "reason": "episode_done",
            },
        )


def handle_finalize(engine: Any, runner: Any) -> None:
    """Safety hook: make sure any tracked real position is closed when episode ends."""
    if not _bridge_active():
        return
    if not getattr(engine, "trade_enabled", True):
        return
    inst = str(getattr(engine, "instance_id", "default") or "default")
    tracked = (_state.get(inst) or {})
    tid = tracked.get("trade_id")
    episode_id = str(getattr(runner, "episode_id", "") or "")
    if not tid:
        return
    with _lock:
        _expected[inst] = ""
    _enqueue(
        "close",
        {
            "inst": inst,
            "episode_id": episode_id,
            "symbol": str(tracked.get("symbol") or ""),
            "reason": "finalize",
        },
    )


# ── tasks (single worker thread) ──────────────────────────────────────────────


def _cancel_internal_pending(inst: str, reason: str) -> None:
    """实盘下单被拒/失败时清掉 SE 内部挂单，防止内部成交产生幽灵仓。"""
    try:
        from web import server as se_server

        mgr = getattr(se_server, "manager", None)
        if mgr is not None and hasattr(mgr, "cancel_pending"):
            ok = bool(mgr.cancel_pending(inst, reason))
        else:
            engine = getattr(se_server, "engine", None)
            ok = bool(engine.cancel_pending(reason)) if engine is not None else False
        log_event("internal_pending_cancelled" if ok else "internal_pending_cancel_skipped",
                  inst=inst, reason=reason[:200])
    except Exception as exc:  # noqa: BLE001
        log_event("internal_pending_cancel_error", inst=inst, error=str(exc))


def _do_place(payload: dict[str, Any]) -> None:
    cfg = _load_pa_cfg()
    if cfg is None or not getattr(cfg, "enabled", False):
        log_event("skipped_disabled", symbol=payload.get("symbol"))
        return
    inst = payload["inst"]
    fp = payload["fp"]
    with _lock:
        if _expected.get(inst) != fp:
            log_event("skipped_stale", inst=inst, symbol=payload.get("symbol"))
            return
    from pa_agent.trading.auto_trade import (
        TradeBlocked,
        cancel_pending_trade,
        close_tracked_trade,
        execute_trade,
        get_trade,
        prepare_trade_plan,
    )

    # Clean up previous tracked trade for this instance if still pending/open
    prev_tid = _get_tracked_trade_id(inst)
    if prev_tid:
        prev = get_trade(prev_tid)
        if prev and prev.get("status") in ("entry_pending", "entry_submitting"):
            try:
                log_event("cancel_previous_pending", trade_id=prev_tid)
                msg = cancel_pending_trade(cfg, prev_tid)
                _notify_cancel_email_async(
                    prev.get("plan") or {},
                    reason="superseded_by_new_signal",
                    message=msg,
                    trade_id=prev_tid,
                )
            except Exception as exc:  # noqa: BLE001
                log_event("cancel_previous_error", trade_id=prev_tid, error=str(exc))
        elif prev and prev.get("status") == "open":
            try:
                log_event("close_previous_open", trade_id=prev_tid)
                close_tracked_trade(cfg, prev_tid, reason="superseded_by_new_signal")
            except Exception as exc:  # noqa: BLE001
                log_event("close_previous_error", trade_id=prev_tid, error=str(exc))

    o = payload["order"]
    decision = {
        "order_type": "突破单" if o["kind"] == "stop" else "限价单",
        "order_direction": "做多" if o["side"] == "buy" else "做空",
        "entry_price": float(o["entry"]),
        "stop_loss_price": float(o["sl"]),
        "take_profit_price": float(o["tp1"]),
        "take_profit_price_2": float(o["tp2"]),
        "trade_confidence": 100,
    }
    try:
        plan = prepare_trade_plan(decision, payload["symbol"], payload["interval"], cfg)
    except TradeBlocked as exc:
        log_event("blocked", symbol=payload.get("symbol"), reason=str(exc))
        _record(inst, status="blocked", error=str(exc), symbol=payload.get("symbol"))
        _cancel_internal_pending(inst, str(exc))
        with _lock:
            _expected[inst] = ""
        return
    except Exception as exc:  # noqa: BLE001
        log_event("prepare_error", symbol=payload.get("symbol"), error=str(exc))
        _record(inst, status="failed", error=str(exc), symbol=payload.get("symbol"))
        _cancel_internal_pending(inst, str(exc))
        with _lock:
            _expected[inst] = ""
        return

    if getattr(cfg, "confirm_mode", "confirm") == "confirm":
        if not _spawn_confirm(plan, cfg):
            log_event(
                "confirm_rejected",
                symbol=plan.symbol,
                direction=plan.direction,
                entry=plan.entry_price,
            )
            _record(inst, status="canceled_by_user", symbol=plan.symbol)
            _cancel_internal_pending(inst, "confirm_rejected")
            with _lock:
                _expected[inst] = ""
            return

    with _lock:
        if _expected.get(inst) != fp:
            log_event("skipped_stale_after_confirm", inst=inst, symbol=payload.get("symbol"))
            return

    res = execute_trade(plan, cfg)
    ok = bool(res.get("ok"))
    log_event(
        "order_result",
        symbol=plan.symbol,
        direction=plan.direction,
        order_type=plan.order_type,
        qty=plan.quantity_str,
        entry=plan.entry_price_str,
        sl=plan.stop_loss_str,
        ok=ok,
        message=res.get("message"),
    )
    _record(
        inst,
        trade_id=plan.trade_id,
        episode_id=payload.get("episode_id"),
        symbol=plan.symbol,
        fp=fp,
        status="submitted" if ok else "failed",
        error=None if ok else res.get("message"),
    )
    if ok:
        _notify_order_email_async(plan, payload, decision, res)
    else:
        _cancel_internal_pending(inst, str(res.get("message") or "trade_failed"))
        with _lock:
            _expected[inst] = ""


def _queue_trade_email(event: dict[str, Any]) -> None:
    """同一波下单/撤单静默 2.5 秒后合并成一封邮件再发。"""
    global _email_timer
    with _lock:
        _email_events.append(event)
        if _email_timer is not None:
            _email_timer.cancel()
        timer = threading.Timer(_EMAIL_BATCH_DELAY_S, _flush_trade_emails)
        timer.daemon = True
        _email_timer = timer
        timer.start()


def _flush_trade_emails() -> None:
    global _email_timer
    with _lock:
        events = list(_email_events)
        _email_events.clear()
        _email_timer = None
    if not events:
        return
    try:
        from pa_agent.config.paths import SETTINGS_JSON_PATH
        from pa_agent.config.settings import load_settings
        from pa_agent.notify.email_notifier import email_is_active, send_trade_events

        settings = load_settings(SETTINGS_JSON_PATH)
        if not email_is_active(settings):
            return
        prices: dict[str, float | None] = {}
        client = None
        try:
            from pa_agent.trading.auto_trade import make_client

            cfg = _load_pa_cfg()
            if cfg is not None:
                client = make_client(cfg)
        except Exception as exc:  # noqa: BLE001
            log_event("email_price_client_error", error=str(exc))
        for ev in events:
            sym = str(ev.get("symbol") or "").upper()
            if not sym or client is None:
                continue
            if sym not in prices:
                try:
                    prices[sym] = float(client.get_ticker_price(sym))
                except Exception as exc:  # noqa: BLE001
                    prices[sym] = None
                    log_event("email_price_error", symbol=sym, error=str(exc))
            if prices.get(sym) is not None:
                ev["current_price"] = prices[sym]
        ok = send_trade_events(events, settings=settings)
        log_event(
            "email_trade_digest_result",
            count=len(events),
            symbols=[str(e.get("symbol") or "") for e in events],
            ok=ok,
        )
    except Exception as exc:  # noqa: BLE001
        log_event("email_trade_digest_error", count=len(events), error=str(exc))


def _plan_value(plan: Any, key: str, default: Any = "") -> Any:
    if isinstance(plan, dict):
        return plan.get(key, default)
    return getattr(plan, key, default)


def _trade_event(
    *,
    kind: str,
    plan: Any,
    payload: dict[str, Any] | None = None,
    message: str = "",
    reason: str = "",
    trade_id: str = "",
    current_price: Any = None,
) -> dict[str, Any]:
    return {
        "kind": kind,
        "symbol": str(_plan_value(plan, "symbol") or (payload or {}).get("symbol") or ""),
        "timeframe": str(_plan_value(plan, "timeframe") or (payload or {}).get("interval") or ""),
        "current_price": current_price,
        "direction": str(_plan_value(plan, "direction") or ""),
        "order_type": str(_plan_value(plan, "order_type") or ""),
        "entry": _plan_value(plan, "entry_price_str", _plan_value(plan, "entry_price")),
        "stop_loss": _plan_value(plan, "stop_loss_str", _plan_value(plan, "stop_loss")),
        "tp1": _plan_value(plan, "tp1_price_str", _plan_value(plan, "take_profit_1")),
        "tp2": _plan_value(plan, "tp2_price_str", _plan_value(plan, "take_profit_2")),
        "quantity": _plan_value(plan, "quantity_str", _plan_value(plan, "quantity")),
        "leverage": _plan_value(plan, "leverage"),
        "message": message,
        "reason": reason,
        "trade_id": trade_id or str(_plan_value(plan, "trade_id") or ""),
    }


def _notify_order_email_async(plan: Any, payload: dict[str, Any], decision: dict[str, Any], res: dict[str, Any]) -> None:
    _queue_trade_email(
        _trade_event(
            kind="order",
            plan=plan,
            payload=payload,
            message=str(res.get("message") or "").strip(),
            current_price=res.get("market_price"),
        )
    )


def _notify_cancel_email_async(
    plan: Any,
    *,
    reason: str = "",
    message: str = "",
    trade_id: str = "",
    payload: dict[str, Any] | None = None,
) -> None:
    _queue_trade_email(
        _trade_event(
            kind="cancel",
            plan=plan,
            payload=payload,
            message=message,
            reason=reason,
            trade_id=trade_id,
        )
    )


def _send_exit_email(info: dict[str, Any]) -> None:
    try:
        from pa_agent.config.paths import SETTINGS_JSON_PATH
        from pa_agent.config.settings import load_settings
        from pa_agent.notify.email_notifier import email_is_active, send_exit_signal

        settings = load_settings(SETTINGS_JSON_PATH)
        if not email_is_active(settings):
            return
        ok = send_exit_signal(
            symbol=str(info.get("symbol") or ""),
            timeframe=str(info.get("timeframe") or ""),
            side=str(info.get("side") or ""),
            outcome=str(info.get("outcome") or ""),
            entry=info.get("entry"),
            exit_price=info.get("exit_price"),
            stop_loss=info.get("stop_loss"),
            tp1=info.get("tp1"),
            tp2=info.get("tp2"),
            net_R=info.get("net_R"),
            half_exit=bool(info.get("half_exit")),
            half_closed_before=bool(info.get("half_closed_before")),
            current_price=info.get("current_price"),
            settings=settings,
        )
        log_event(
            "email_exit_result", symbol=info.get("symbol"),
            outcome=info.get("outcome"), half_exit=bool(info.get("half_exit")), ok=ok,
        )
    except Exception as exc:  # noqa: BLE001
        log_event("email_exit_error", symbol=info.get("symbol"), error=str(exc))


def notify_exit_email_from_state(
    engine: Any, previous_done: bool, previous_half_closed: bool, bar_close: float,
) -> None:
    """SE 实盘引擎触发 TP1 半仓止盈或最终出场时，异步发送止盈/止损/平仓邮件。"""
    if not _bridge_active():
        return
    if not getattr(engine, "trade_enabled", True):
        return
    runner = getattr(engine, "runner", None)
    if runner is None:
        return
    state = getattr(runner, "state", None)
    pos = getattr(state, "position", None) if state is not None else None
    if pos is None:
        return
    ep = getattr(runner, "ep", None)
    done = bool(getattr(runner, "done", False))
    half_exit = False
    outcome = ""
    exit_px: Any = None
    net_R: Any = None
    half_closed_before = bool(getattr(pos, "half_closed", False))
    if done and not previous_done and ep is not None and getattr(ep, "result_R", None) is not None:
        outcome = str(getattr(ep, "outcome", "") or "平仓")
        steps = getattr(ep, "steps", None) or []
        last_step = steps[-1] if steps and isinstance(steps[-1], dict) else {}
        last_dec = last_step.get("decision") or {}
        last_ex = last_step.get("extra") or {}
        if last_dec.get("action") == "auto_exit" and last_ex.get("exit") is not None:
            exit_px = last_ex.get("exit")
        else:
            exit_px = bar_close
        nr = getattr(ep, "net_R", None)
        net_R = nr if nr is not None else getattr(ep, "result_R", None)
    elif not done and getattr(pos, "half_closed", False) and not previous_half_closed:
        half_exit = True
        outcome = "TP1半仓止盈"
        exit_px = getattr(pos, "tp1", None)
    else:
        return
    info = {
        "symbol": str(getattr(engine, "symbol", "") or ""),
        "timeframe": str(getattr(engine, "interval", "") or ""),
        "side": str(getattr(pos, "side", "") or ""),
        "outcome": outcome,
        "entry": getattr(pos, "entry", None),
        "exit_price": exit_px,
        "current_price": bar_close if bar_close else exit_px,
        "stop_loss": getattr(pos, "sl", None),
        "tp1": getattr(pos, "tp1", None),
        "tp2": getattr(pos, "tp2", None),
        "net_R": net_R,
        "half_exit": half_exit,
        "half_closed_before": half_closed_before and not half_exit,
    }
    import threading

    threading.Thread(target=_send_exit_email, args=(info,), name="se-exit-email", daemon=True).start()


def _spawn_confirm(plan: Any, cfg: Any) -> bool:
    """Show PA Agent's confirmation dialog in a separate process (returns True if accepted)."""
    pa_python = PA_AGENT_ROOT / ".venv" / "Scripts" / "python.exe"
    if not pa_python.exists():
        log_event("confirm_unavailable", python=str(pa_python))
        return False
    data = json.dumps(
        {
            "plan": plan.to_dict(),
            "testnet": bool(getattr(cfg, "testnet", False)),
            "paper": bool(getattr(cfg, "paper_mode", False)),
            "countdown_s": 30,
        },
        ensure_ascii=False,
    ).encode("utf-8")
    try:
        proc = subprocess.run(
            [str(pa_python), "-m", "pa_agent.trading.confirm_cli"],
            input=data,
            cwd=str(PA_AGENT_ROOT),
            timeout=60,
            capture_output=True,
        )
    except subprocess.TimeoutExpired:
        log_event("confirm_timeout")
        return False
    except Exception as exc:  # noqa: BLE001
        log_event("confirm_error", error=str(exc))
        return False
    log_event("confirm_result", returncode=proc.returncode)
    return proc.returncode == 0


def _do_cancel(payload: dict[str, Any]) -> None:
    cfg = _load_pa_cfg()
    if cfg is None or not getattr(cfg, "enabled", False):
        return
    inst = payload["inst"]
    tid = _get_tracked_trade_id(inst)
    if not tid:
        return
    from pa_agent.trading.auto_trade import cancel_pending_trade, get_trade

    trade = get_trade(tid)
    if not trade or trade.get("status") not in ("entry_pending", "entry_submitting"):
        return
    try:
        msg = cancel_pending_trade(cfg, tid)
        log_event("cancel_result", inst=inst, trade_id=tid, message=msg)
        _record(inst, status="canceled")
        _notify_cancel_email_async(
            trade.get("plan") or {},
            reason=str(payload.get("reason") or "pending_canceled"),
            message=msg,
            trade_id=tid,
            payload=payload,
        )
    except Exception as exc:  # noqa: BLE001
        log_event("cancel_error", inst=inst, trade_id=tid, error=str(exc))


def _do_modify(payload: dict[str, Any]) -> None:
    cfg = _load_pa_cfg()
    if cfg is None or not getattr(cfg, "enabled", False):
        return
    inst = payload["inst"]
    tid = _get_tracked_trade_id(inst)
    if not tid:
        return
    from pa_agent.trading.auto_trade import get_trade, sync_take_profits

    trade = get_trade(tid)
    if not trade or trade.get("status") != "open":
        log_event(
            "modify_skipped",
            inst=inst,
            trade_id=tid,
            status=(trade or {}).get("status"),
            symbol=payload.get("symbol"),
        )
        return
    try:
        sl_raw = payload.get("sl")
        sl_price = float(sl_raw) if sl_raw not in (None, "") and float(sl_raw) > 0 else None
        msg = sync_take_profits(
            cfg,
            tid,
            float(payload["tp1"]),
            float(payload["tp2"]),
            bool(payload.get("half_closed")),
            sl_price=sl_price,
        )
        log_event("modify_result", inst=inst, trade_id=tid, message=msg)
    except Exception as exc:  # noqa: BLE001
        log_event("modify_error", inst=inst, trade_id=tid, error=str(exc))


def _do_close(payload: dict[str, Any]) -> None:
    cfg = _load_pa_cfg()
    if cfg is None or not getattr(cfg, "enabled", False):
        return
    inst = payload["inst"]
    tid = _get_tracked_trade_id(inst)
    if not tid:
        return
    from pa_agent.trading.auto_trade import close_tracked_trade, get_trade

    trade = get_trade(tid)
    if not trade or trade.get("status") not in ("open", "entry_pending", "entry_submitting"):
        return
    try:
        msg = close_tracked_trade(cfg, tid, reason=str(payload.get("reason") or "episode_done"))
        log_event("close_result", inst=inst, trade_id=tid, message=msg)
        _record(inst, status="closed")
    except Exception as exc:  # noqa: BLE001
        log_event("close_error", inst=inst, trade_id=tid, error=str(exc))
