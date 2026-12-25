"""AI 决策器：做 plan 和逐根 decide。

卡片来源通过 card_provider 注入（可为 None）：
  card_provider(cycle, around_time) -> str  返回拼好的经验卡文本。
"""
from __future__ import annotations
import logging
import inspect
import math
import pandas as pd
from . import llm, prompt as P, config as C, data as D, cards as CARDS
from .engine import ZonePlan, BarDecision, EpisodeState
from .market_facts import compute_market_facts, format_facts_block, check_entry_guardrails


_LOG = logging.getLogger(__name__)


class AIDecider:
    def __init__(self, card_provider=None, around_time: int | None = None,
                 max_tokens_plan=None, max_tokens_decide=None, temperature=0.3):
        self.card_provider = card_provider
        self.around_time = around_time
        self.mtp = max_tokens_plan
        self.mtd = max_tokens_decide
        self.temp = temperature
        self.usage = {"prompt": 0, "completion": 0, "calls": 0, "cache_hit": 0, "cache_miss": 0}
        self.last_cycle = "震荡区间"   # 上一根模型报告的周期，用于选 seed/卡
        # 局内工作记忆（防相邻 K 线失忆与左右脑互搏）
        self.plan_cycle = ""
        self.plan_upper = 0.0
        self.plan_lower = 0.0
        self.plan_reason = ""
        self.cycle_streak = 1
        self.prev_was_range = False
        self.prev_action = ""
        self.prev_reason = ""
        self.last_model = ""
        self.models_used: list[str] = []
        # KV-Cache 粘滞锚定状态（经验卡与追加式 K 线窗口同步刷新，避免错峰缓存失效）
        self._card_cache: dict | None = None
        self._ltf_anchor_df: pd.DataFrame | None = None
        self._htf_anchor_df: pd.DataFrame | None = None
        self._anchor_sig: tuple | None = None
        self.last_trace = None          # 最近一次调用的回放数据(prompt/卡/原始输出)
        self.extra_context = None       # 兼容原有文字回调
        self.market_provider = None
        self.market_context = {}
        self.flow_enabled = None        # 可选 callable()->bool，控制 K 线表是否附带 净量/cvd
        self.stream_sink = None         # 兼容旧接口：callable(piece,kind)
        self.stream_open = None         # 实盘：callable(phase)，一根K线决策开始时开一段
        self.stream_factory = None      # 实盘：callable(phase, try_idx)->sink，写入当前段
        self.stream_end = None          # 实盘：callable()，一段结束
        self._turn_try = 0              # 本段内第几次调用模型（0=首次，>0=重试）

    def _chat(self, system, user, max_tokens, phase="decide", *, diagnostics=None):
        options = {"candidate_parser": _parse_plan_json} if phase == "plan" else {}
        if self.stream_factory is not None:
            # 同一根 K 线内的多次调用（空输出重试 / TP1 重挑 / 区间重画）并进一段，
            # 由 _begin_turn/_end_turn 控制段边界；这里只在重试时插一个分隔标记。
            sink = self.stream_factory(phase, self._turn_try)
            self._turn_try += 1
            return llm.chat_stream(system, user, max_tokens=max_tokens,
                                   temperature=self.temp, on_piece=sink,
                                   diagnostics=diagnostics, **options)
        if self.stream_sink is not None:
            return llm.chat_stream(system, user, max_tokens=max_tokens,
                                   temperature=self.temp, on_piece=self.stream_sink,
                                   diagnostics=diagnostics, **options)
        return llm.chat(system, user, max_tokens=max_tokens, temperature=self.temp,
                        diagnostics=diagnostics, **options)

    def _begin_turn(self, phase: str, system: str, user: str, cards_text: str = ""):
        """一根 K 线的决策开始：开一段流（之后的重试都并进这一段）。"""
        self.last_trace = {"phase": phase, "system": system, "user": user, "cards_text": cards_text,
                           "raw_output": "", "reasoning": "", "attempts": [],
                           "market_context": self.market_context}
        self._turn_try = 0
        if self.stream_open is not None:
            self.stream_open(phase)

    def _end_turn(self):
        if self.stream_end is not None:
            self.stream_end()

    def _acc(self, usage):
        if not isinstance(usage, dict):
            return
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        self.usage["prompt"] = self.usage.get("prompt", 0) + prompt_tokens
        self.usage["completion"] = self.usage.get("completion", 0) + completion_tokens
        self.usage["calls"] = self.usage.get("calls", 0) + 1
        hit, miss = _extract_cache_usage(usage)
        self.usage["cache_hit"] = self.usage.get("cache_hit", 0) + hit
        self.usage["cache_miss"] = self.usage.get("cache_miss", 0) + miss
        try:
            from . import token_stats

            token_stats.record_call(
                prompt_tokens,
                completion_tokens,
                cache_hit=hit,
                cache_miss=miss if (hit or miss) else None,
            )
        except Exception:  # noqa: BLE001
            _LOG.debug("token_stats.record_call failed", exc_info=True)

    def _reset_prompt_cache(self):
        self._card_cache = None
        self._ltf_anchor_df = None
        self._htf_anchor_df = None
        self._anchor_sig = None

    def _card_lib_sig(self, cycle: str) -> tuple:
        """轻量检查当前周期（及近亲周期）卡库文件指纹，有新卡落盘或配置变化时自动刷新。"""
        cycles = [cycle]
        sib = CARDS._SIBLING_CYCLE.get(cycle) if getattr(C, "CARD_ALLOW_SIBLING_CYCLE", False) else None
        if sib:
            cycles.append(sib)
        stats = []
        for cy in cycles:
            p = C.CARDS_DIR / f"{CARDS._safe_cycle(cy)}.jsonl"
            try:
                st = p.stat()
                stats.append((cy, st.st_mtime_ns, st.st_size))
            except OSError:
                stats.append((cy, 0, 0))
        return (tuple(stats), C.CARDS_PER_SIDE, C.BASE_TF_LABEL, C.HIGH_TF_LABEL)

    def _fetch_cards(self, cycle: str, mode: str, facts: dict, *, force_refresh: bool = False) -> tuple[str, bool]:
        """获取经验卡文本；同一形态周期与模式下在按周期自适应的根数内粘滞复用以保护 KV-Cache。
        返回 (cards_text, refreshed)。"""
        if self.card_provider is None:
            return "", False
        ttl = C.card_cache_bars_for()
        key = (cycle, mode, self._card_lib_sig(cycle))
        cached = self._card_cache
        if (not force_refresh and ttl > 0 and cached is not None
                and cached["provider"] is self.card_provider
                and cached["key"] == key
                and cached["bars"] < ttl):
            cached["bars"] += 1
            return cached["text"], False
        kwargs = {}
        if self.market_context and _accepts_kw(self.card_provider, "market_context"):
            kwargs["market_context"] = self.market_context
        if _accepts_kw(self.card_provider, "mode"):
            kwargs["mode"] = mode
        if _accepts_kw(self.card_provider, "pa_facts"):
            kwargs["pa_facts"] = facts
        cards_text = self.card_provider(cycle, self.around_time, **kwargs) or ""
        self._card_cache = {"provider": self.card_provider, "key": key, "text": cards_text, "bars": 1}
        return cards_text, True

    def _ltf_needs_reset(self, ctx: pd.DataFrame, sig: tuple) -> bool:
        """预判追加式当前周期窗口是否需要重置，以便与经验卡刷新同步进行、避免错峰失效。"""
        if self._ltf_anchor_df is None or self._anchor_sig != sig:
            return True
        growth = max(0, C.prompt_cache_window_growth_for())
        return _would_reset_anchor(self._ltf_anchor_df, ctx, C.CONTEXT_BARS, growth)

    def _update_prompt_anchors(self, ctx: pd.DataFrame, h1_latest: pd.DataFrame | None,
                               sig: tuple, *, force_reset: bool = False) -> tuple[pd.DataFrame | None, pd.DataFrame]:
        """维护追加式大周期与当前周期锚定缓冲：正常推进时仅末尾追加新收盘行，前段字节完全不变。"""
        growth = max(0, C.prompt_cache_window_growth_for())
        if force_reset or self._anchor_sig != sig:
            self._anchor_sig = sig
            self._ltf_anchor_df = ctx.tail(C.CONTEXT_BARS).reset_index(drop=True)
            self._htf_anchor_df = (h1_latest.tail(C.H1_CONTEXT_BARS).reset_index(drop=True)
                                   if (h1_latest is not None and len(h1_latest)) else h1_latest)
            return self._htf_anchor_df, self._ltf_anchor_df
        self._ltf_anchor_df = _advance_anchor_df(self._ltf_anchor_df, ctx, C.CONTEXT_BARS, growth)
        if h1_latest is not None and len(h1_latest):
            # 大周期同步跟随当前周期的重置节奏，允许在窗口周期内自由追加而不单独错峰重置
            self._htf_anchor_df = _advance_anchor_df(
                self._htf_anchor_df, h1_latest, C.H1_CONTEXT_BARS, max(growth, 32)
            )
        else:
            self._htf_anchor_df = h1_latest
        return self._htf_anchor_df, self._ltf_anchor_df

    def _observe(self, frame):
        from .data import replay_market
        self.market_context = {}
        try:
            if self.market_provider:
                self.market_context = self.market_provider(frame) or {}
            elif (market := replay_market()):
                from microstructure.context import at_close
                cutoff = (int(frame['time'].iloc[-1]) + 900) * 1000
                self.market_context = at_close(*market, '15m', cutoff, 900)
        except Exception:
            _LOG.exception('市场快照不可用，本次仅使用价格行为')

    def _extra(self, phase: str) -> str:
        if self.market_context:
            from microstructure.context import describe
            return describe(self.market_context, phase)
        if self.extra_context is None:
            return ""
        try:
            return self.extra_context(phase) or ""
        except Exception:
            return ""

    def _include_flow(self) -> bool:
        fn = getattr(self, "flow_enabled", None)
        if fn is None:
            return True
        try:
            return bool(fn())
        except Exception:
            return True

    def _facts_for(self, frame: pd.DataFrame, h1: pd.DataFrame | None = None) -> tuple[dict, str]:
        """基于已收盘主图和大周期计算纯客观结构事实（无未来函数）。"""
        if h1 is None:
            try:
                m15_close = int(frame["time"].iloc[-1]) + C.BASE_TF_SEC
                h1 = D.h1_closed_before(m15_close, C.H1_CONTEXT_BARS)
            except Exception:
                h1 = None
        facts = compute_market_facts(frame, h1)
        return facts, format_facts_block(facts, C.BASE_TF_LABEL, C.HIGH_TF_LABEL)

    def _memory_text(self) -> str:
        """构建跨 K 线连续工作记忆段落，消除相邻棒左右脑互搏。"""
        lines = []
        if self.plan_cycle:
            lines.append(
                f"- 本局开局判断：周期={self.plan_cycle}，初始区间=[{self.plan_lower:.2f}, {self.plan_upper:.2f}]"
                + (f"（摘要：{self.plan_reason[:80]}）" if self.plan_reason else "")
            )
        if self.prev_action:
            streak_note = f"连续第{self.cycle_streak}棒"
            if self.prev_was_range and self.last_cycle != "震荡区间" and self.cycle_streak < C.GUARD_CYCLE_CONFIRM_BARS:
                streak_note += f"（刚由震荡切换，未满{C.GUARD_CYCLE_CONFIRM_BARS}棒确认，禁止追突破）"
            lines.append(
                f"- 上一棒决策记忆：周期={self.last_cycle}（{streak_note}），动作={self.prev_action}"
                + (f"，理由摘要={self.prev_reason[:100]}" if self.prev_reason else "")
            )
        if not lines:
            return ""
        return "【局内连续工作记忆（严禁与上一棒无故自相矛盾）】\n" + "\n".join(lines)

    def plan(self, warmup: pd.DataFrame) -> ZonePlan:
        self._reset_prompt_cache()
        self._observe(warmup)
        atr = float(warmup["atr"].iloc[-1])
        min_width = C.MIN_TP1_ATR * atr          # 区间上下价距离至少这么宽（点数）
        _, facts_text = self._facts_for(warmup)
        # 程序先算好"至少间隔多少点"，直接写进提示词，AI 不用自己估 ATR。
        inc_flow = self._include_flow()
        plan_kw = {"min_gap": min_width, "atr": atr, "extra": self._extra("plan")}
        if _accepts_kw(P.build_plan_prompt, "include_flow"):
            plan_kw["include_flow"] = inc_flow
        if _accepts_kw(P.build_plan_prompt, "facts_text"):
            plan_kw["facts_text"] = facts_text
        system, user = P.build_plan_prompt(warmup, **plan_kw)       # 辅助数据放在最新K线之前

        self._begin_turn("plan", system, user)
        d, raw = self._ask_json(system, user, self.mtp, "plan")
        extra_user = user
        self.last_trace["raw_output"] = raw
        if d is None:
            # 兜底：若启用 PLAN_FALLBACK_SKIP，则跳过本段，不再交易盲兜底区间
            upper = float(warmup["high"].tail(50).max())
            lower = float(warmup["low"].tail(50).min())
            self.last_cycle = "震荡区间"
            self.plan_cycle = "震荡区间"
            self.plan_upper, self.plan_lower = upper, lower
            self.plan_reason = "模型两次未返回有效区间"
            self.cycle_streak = 1
            self.prev_was_range = True
            self.prev_action = "plan"
            self.prev_reason = self.plan_reason
            self._end_turn()
            if C.PLAN_FALLBACK_SKIP:
                return ZonePlan("震荡区间", upper, lower,
                                reason="模型两次未返回有效区间，按风控跳过本段", skip=C.SKIP_MIN)
            return ZonePlan("震荡区间", upper, lower, reason="模型两次未返回有效区间，使用近期高低点")

        def _parse(dd):
            cyc = dd.get("cycle", "震荡区间")
            cyc = cyc if cyc in C.CYCLES else "震荡区间"
            up, lo = float(dd.get("upper")), float(dd.get("lower"))
            if up < lo:
                up, lo = lo, up
            return cyc, up, lo, _clip_skip(dd.get("skip", 0))

        cycle, upper, lower, skip = _parse(d)

        # 区间宽度 < TP1 最小 ATR -> 打回让 AI 重画区间（最多 MAX_TP1_RETRY 次）。
        # AI 主动跳过的不校验宽度（它已选择不做）。
        if skip == 0 and atr > 0:
            for _ in range(C.MAX_TP1_RETRY):
                if (upper - lower) >= min_width:
                    break
                width_pts = upper - lower
                extra_user = (extra_user +
                    f"\n\n【重画区间】你上次给的区间只有 {width_pts:.2f} 点宽"
                    f"（阻力 {upper:.2f} - 支撑 {lower:.2f}），太窄。规则要求支撑与阻力的距离"
                    f"至少 {min_width:.2f} 点（={C.MIN_TP1_ATR} 个 ATR，当前 ATR≈{atr:.2f}），"
                    f"否则 TP1 放到对侧也到不了最小盈利。请重新给出更宽的支撑阻力；"
                    f"若这段确实没有足够宽的结构，就判为铁丝网、给 skip 跳过。只输出 JSON。")
                d2, raw2 = self._ask_json(system, extra_user, self.mtp, "plan")
                if d2 is None:
                    break
                d, raw = d2, raw2
                cycle, upper, lower, skip = _parse(d2)
                self.last_trace["user"] = extra_user
                self.last_trace["raw_output"] = raw
                if skip > 0:
                    break
            # 重画后仍太窄且 AI 没主动跳 -> 当铁丝网跳过
            if skip == 0 and (upper - lower) < min_width:
                skip = C.SKIP_MAX
                d = dict(d)
                d["reason"] = (f"区间仅 {upper - lower:.2f} 点宽，"
                               f"不足 {min_width:.2f} 点({C.MIN_TP1_ATR} ATR)，按铁丝网跳过")

        reason_str = str(d.get("reason", ""))
        self.last_cycle = cycle
        self.plan_cycle = cycle
        self.plan_upper, self.plan_lower = upper, lower
        self.plan_reason = reason_str[:160]
        self.cycle_streak = 1
        self.prev_was_range = (cycle == "震荡区间")
        self.prev_action = "plan"
        self.prev_reason = reason_str[:160]
        self._end_turn()
        return ZonePlan(cycle=cycle, upper=upper, lower=lower,
                        reason=reason_str, skip=skip)

    def decide(self, ctx: pd.DataFrame, state: EpisodeState, *, phase: str = "decide") -> BarDecision:
        # 用上一根模型报告的周期选 seed 和卡（第一根用开局 plan 的周期）。
        cycle = self.last_cycle
        self._observe(ctx)
        mode = 'manage' if state.position is not None else 'decide'
        inc_flow = self._include_flow()
        h1_latest = None
        try:
            m15_close = int(ctx["time"].iloc[-1]) + C.BASE_TF_SEC
            h1_latest = D.h1_closed_before(m15_close, C.H1_CONTEXT_BARS)
        except Exception:
            h1_latest = None
        facts, facts_text = self._facts_for(ctx, h1=h1_latest)

        use_anchored = bool(getattr(C, "PROMPT_CACHE_ENABLED", True)) and ("time" in ctx.columns) and len(ctx) > 0
        anchor_sig = (C.BASE_TF_LABEL, C.HIGH_TF_LABEL, inc_flow)
        ltf_reset = use_anchored and self._ltf_needs_reset(ctx, anchor_sig)
        # 经验卡与追加式 K 线窗口同步刷新：任一触发重置时一并刷新，杜绝错峰两次缓存失效。
        cards_text, cards_refreshed = self._fetch_cards(cycle, mode, facts, force_refresh=ltf_reset)
        h1_for_prompt, ltf_for_prompt = (
            self._update_prompt_anchors(ctx, h1_latest, anchor_sig, force_reset=(ltf_reset or cards_refreshed))
            if use_anchored else (h1_latest, None)
        )

        state_text = P.state_to_text(state)
        memory_text = self._memory_text()
        # 当前 ATR，用来量 TP1 够不够 MIN_TP1_ATR
        atr = 0.0
        try:
            atr = float(ctx["atr"].iloc[-1])
        except Exception:
            atr = 0.0
        min_tp1_pts = C.MIN_TP1_ATR * atr        # 程序先算好 TP1 至少离入场多少点
        # 把"至少多少点"直接写进提示词，AI 不用自己估 ATR。
        dec_kw = {"min_tp1_pts": min_tp1_pts, "atr": atr, "extra": self._extra(mode)}
        if _accepts_kw(P.build_decide_prompt, "include_flow"):
            dec_kw["include_flow"] = inc_flow
        if _accepts_kw(P.build_decide_prompt, "facts_text"):
            dec_kw["facts_text"] = facts_text
        if _accepts_kw(P.build_decide_prompt, "memory_text"):
            dec_kw["memory_text"] = memory_text
        if _accepts_kw(P.build_decide_prompt, "h1_df") and h1_for_prompt is not None:
            dec_kw["h1_df"] = h1_for_prompt
        if _accepts_kw(P.build_decide_prompt, "ltf_df") and ltf_for_prompt is not None:
            dec_kw["ltf_df"] = ltf_for_prompt
        if _accepts_kw(P.build_decide_prompt, "anchored"):
            dec_kw["anchored"] = use_anchored
        system, user = P.build_decide_prompt(ctx, state_text, cycle, cards_text, **dec_kw)
        if self.market_context:
            # 追加在最底部（绝不前置到 user 开头），避免破坏整段前缀 KV-Cache。
            user = user + '\n\n请在决策JSON中增加 flow_effect 字符串，简述市场证据如何影响本次动作；没有影响写 none。'
        self._begin_turn(phase, system, user, cards_text)
        d, raw = self._ask_json(system, user, self.mtd, phase)
        # TP1 最小 ATR 校验（仅空仓开新单时校验；持仓反向单仅作平仓触发，不校验 TP1）
        extra_user = user
        if d is not None and atr > 0 and state.position is None:
            for _ in range(C.MAX_TP1_RETRY):
                a = d.get("action")
                if a not in ("place_stop", "place_limit"):
                    break
                entry, tp1 = _f(d.get("entry")), _f(d.get("tp1"))
                if not entry or not tp1:
                    break
                tp1_pts = abs(tp1 - entry)
                if tp1_pts >= min_tp1_pts:
                    break
                extra_user = (extra_user +
                    f"\n\n【重挑 TP1】你上次给的 TP1={tp1}，离入场只有 {tp1_pts:.2f} 点，"
                    f"不够。规则要求 TP1 距入场至少 {min_tp1_pts:.2f} 点"
                    f"（={C.MIN_TP1_ATR} 个 ATR，当前 ATR≈{atr:.2f}）。"
                    f"请把 TP1 放到更远的结构目标重做这次决策，其它字段照常，只输出 JSON。")
                d2, raw2 = self._ask_json(system, extra_user, self.mtd, phase)
                if d2 is None:
                    break
                d, raw = d2, raw2

        self.last_trace.update(user=extra_user, raw_output=raw, market_facts=facts)
        self._end_turn()
        if d is None:
            return BarDecision("hold", reason="模型两次无JSON，保守不动", market_context=self.market_context)
        action = d.get("action", "hold")
        if action not in ("hold", "place_stop", "place_limit", "cancel", "modify"):
            action = "hold"      # close(主动平仓)已禁用：AI 不能主动平，只靠止盈/止损/超时出场
        rep_cycle = d.get("cycle", "") or ""
        norm_cycle = rep_cycle if rep_cycle in C.CYCLES else cycle
        prev_cycle = self.last_cycle
        if norm_cycle == prev_cycle:
            new_streak = self.cycle_streak + 1
            new_prev_was_range = self.prev_was_range
        else:
            new_streak = 1
            new_prev_was_range = (prev_cycle == "震荡区间")

        side = d.get("side", "") or ""
        entry = _f(d.get("entry"))
        sl = _f(d.get("sl"))
        tp1 = _f(d.get("tp1"))
        tp2 = _f(d.get("tp2"))
        reason = str(d.get("reason", ""))

        # 程序级硬拦截：仅对空仓开新单生效，拦截后自动转为 hold 并记录清晰原因
        if state.position is None and action in ("place_stop", "place_limit"):
            rt_cost_bps = 2.0 * (C.SPREAD_BPS / 2.0 + C.SLIPPAGE_BPS + C.COMMISSION_BPS)
            violations = check_entry_guardrails(
                action, side, entry, sl, norm_cycle, facts,
                prev_cycle=prev_cycle,
                cycle_streak=new_streak,
                prev_was_range=new_prev_was_range,
                cost_bps_roundtrip=rt_cost_bps,
            )
            if violations:
                self.last_trace["guardrail_blocked"] = violations
                orig_action = action
                action = "hold"
                side = ""
                entry = sl = tp1 = tp2 = 0.0
                reason = f"[硬拦截({orig_action})] " + "；".join(violations) + "。已转为 hold。" + reason

        self.last_cycle = norm_cycle
        self.cycle_streak = new_streak
        self.prev_was_range = new_prev_was_range
        self.prev_action = action
        self.prev_reason = reason[:160]
        return BarDecision(
            action=action,
            market_context=self.market_context,
            flow_effect=str(d.get('flow_effect') or 'none')[:240] if self.market_context else '',
            side=side,
            entry=entry,
            sl=sl,
            tp1=tp1,
            tp2=tp2,
            cycle=norm_cycle,
            upper=_f(d.get("upper")),
            lower=_f(d.get("lower")),
            reason=reason,
        )

    def _ask_json(self, system, user, max_tokens, phase):
        """调一次模型，取 JSON；偶发空输出重试一次。返回 (dict|None, 原始文本)。"""
        d, raw = None, ""
        attempts = self.last_trace["attempts"]
        for _ in range(2):
            diag = {"attempt": len(attempts) + 1, "finish_reason": None, "reasoning_chars": 0,
                    "content_chars": 0, "termination": "error", "json_parsed": False}
            try:
                txt, usage = self._chat(system, user, max_tokens, phase, diagnostics=diag)
                self._acc(usage)
                m_used = diag.get("model")
                if isinstance(m_used, str) and m_used.strip():
                    self.last_model = m_used.strip()
                    if self.last_model not in self.models_used:
                        self.models_used.append(self.last_model)
                raw = txt
                try:
                    d = _parse_plan_json(txt) if phase == "plan" else llm.extract_json(txt)
                    diag["json_parsed"] = True
                    break
                except ValueError:
                    continue
            except Exception as exc:
                diag["error_type"] = type(exc).__name__
                self._end_turn()
                raise
            finally:
                r_txt = diag.pop("reasoning_text", "")
                if r_txt and isinstance(self.last_trace, dict):
                    self.last_trace["reasoning"] = r_txt
                attempts.append(diag)
                if not diag["json_parsed"] or diag["finish_reason"] == "length":
                    _LOG.warning("AI %s attempt=%d finish_reason=%r termination=%s reasoning_chars=%d "
                                 "content_chars=%d json_parsed=%s error_type=%s", phase, diag["attempt"],
                                 diag["finish_reason"], diag["termination"], diag["reasoning_chars"],
                                 diag["content_chars"], diag["json_parsed"], diag.get("error_type"))
        return d, raw


def _parse_plan_json(text: str) -> dict:
    data = llm.extract_json(text)
    if not isinstance(data, dict):
        raise ValueError("开局区间必须是 JSON 对象")
    for field in ("upper", "lower"):
        value = data.get(field)
        try:
            price = float(value)
        except (TypeError, ValueError, OverflowError):
            raise ValueError("开局区间缺少有效价位") from None
        if isinstance(value, bool) or not math.isfinite(price) or price <= 0:
            raise ValueError("开局区间缺少有效价位")
    return data


def _extract_cache_usage(usage: dict) -> tuple[int, int]:
    """兼容主流接口的用量字段，提取 (cache_hit_tokens, cache_miss_tokens)。"""
    if not isinstance(usage, dict):
        return 0, 0
    prompt = int(usage.get("prompt_tokens") or 0)
    hit = usage.get("prompt_cache_hit_tokens")
    miss = usage.get("prompt_cache_miss_tokens")
    if hit is None:
        details = usage.get("prompt_tokens_details")
        if isinstance(details, dict) and details.get("cached_tokens") is not None:
            hit = details.get("cached_tokens")
    if hit is None and usage.get("cache_read_input_tokens") is not None:
        hit = usage.get("cache_read_input_tokens")
    if hit is None and miss is None:
        return 0, 0
    hit_i = max(0, int(hit or 0))
    if miss is not None:
        miss_i = max(0, int(miss or 0))
    elif prompt > 0:
        miss_i = max(0, prompt - hit_i)
    else:
        miss_i = 0
    return hit_i, miss_i


def _would_reset_anchor(anchor_df: pd.DataFrame | None, latest_df: pd.DataFrame | None,
                        base_n: int, max_growth: int) -> bool:
    if anchor_df is None or latest_df is None or len(anchor_df) == 0 or len(latest_df) == 0:
        return True
    if "time" not in anchor_df.columns or "time" not in latest_df.columns:
        return True
    if list(anchor_df.columns) != list(latest_df.columns):
        return True
    anchor_last_t = int(anchor_df["time"].iloc[-1])
    latest_last_t = int(latest_df["time"].iloc[-1])
    if latest_last_t == anchor_last_t:
        return False
    if latest_last_t < anchor_last_t:
        return True
    if int(latest_df["time"].iloc[0]) > anchor_last_t:
        return True
    new_count = int((latest_df["time"] > anchor_last_t).sum())
    return (len(anchor_df) + new_count) > (base_n + max_growth)


def _advance_anchor_df(anchor_df: pd.DataFrame | None, latest_df: pd.DataFrame,
                       base_n: int, max_growth: int) -> pd.DataFrame:
    if _would_reset_anchor(anchor_df, latest_df, base_n, max_growth):
        return latest_df.tail(base_n).reset_index(drop=True)
    anchor_last_t = int(anchor_df["time"].iloc[-1])
    new_rows = latest_df[latest_df["time"] > anchor_last_t]
    if len(new_rows) == 0:
        return anchor_df
    return pd.concat([anchor_df, new_rows], ignore_index=True)


def _accepts_kw(fn, name: str) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def _clip_skip(v) -> int:
    """AI 给的 skip 根数，夹在 [SKIP_MIN, SKIP_MAX]；0 或非法=不跳。"""
    try:
        sv = int(v or 0)
    except (TypeError, ValueError):
        return 0
    return max(C.SKIP_MIN, min(C.SKIP_MAX, sv)) if sv > 0 else 0


if __name__ == "__main__":
    import random
    from . import data as D
    from .engine import run_episode
    df = D.load_m15()
    rng = random.Random(2026)
    ai = AIDecider()
    ep = run_episode(df, ai, "ep_ai_0001", rng, train_only=True)
    print("周期:", ep.cycle, "上下价:", round(ep.upper, 2), round(ep.lower, 2))
    print("plan理由:", ep.zone_plan_reason)
    print("步数:", len(ep.steps), "结局:", ep.outcome, "R:", ep.result_R)
    print("token用量:", ai.usage)
    # 打印前几步决策看看
    for s in ep.steps[:6]:
        d = s["decision"]
        print(f"  bar{s['bar_index']} {d['action']} {d.get('side','')} "
              f"理由={d['reason'][:40]}")
