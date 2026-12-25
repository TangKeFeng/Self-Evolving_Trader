"""提示词组装：K 线紧凑文本、seed 加载、plan/decide 两阶段提示。

时间一律隐藏：K 线只给相对序号和 OHLC，不给日期。
"""
from __future__ import annotations
import functools
import math
import pandas as pd
from . import config as C
from . import data as D


def fmt_vol(v) -> str:
    """自适应格式化成交量：大数取整省 token，小数保留有效位，避免高单价品种小周期被取整成 0。"""
    if pd.isna(v):
        return "-"
    try:
        x = float(v)
    except (TypeError, ValueError):
        return "-"
    if not math.isfinite(x):
        return "-"
    ax = abs(x)
    if ax == 0:
        return "0"
    if ax >= 10:
        return f"{x:.0f}"
    if ax >= 0.01:
        return f"{x:.2f}".rstrip("0").rstrip(".")
    return f"{x:.2g}"


def fmt_signed_vol(v) -> str:
    """带正负号的紧凑主动成交净量/CVD 格式化。"""
    if pd.isna(v):
        return "-"
    try:
        x = float(v)
    except (TypeError, ValueError):
        return "-"
    if not math.isfinite(x):
        return "-"
    s = fmt_vol(abs(x))
    if s in ("-", "0"):
        return s
    return f"+{s}" if x > 0 else f"-{s}"


def delta_cvd_series(df: pd.DataFrame) -> tuple[list[float], list[float]] | tuple[None, None]:
    """基于窗口内已有 taker_buy_volume / tick_volume 算逐根主动净量 Δ 与窗口归零累计 CVD。
    无主动买量列或全部无效时返回 (None, None)。"""
    if df is None or len(df) == 0:
        return None, None
    if "tick_volume" not in df.columns or "taker_buy_volume" not in df.columns:
        return None, None
    vols = pd.to_numeric(df["tick_volume"], errors="coerce").tolist()
    buys = pd.to_numeric(df["taker_buy_volume"], errors="coerce").tolist()
    deltas: list[float] = []
    cvds: list[float] = []
    acc = 0.0
    any_valid = False
    for v, b in zip(vols, buys):
        if (math.isfinite(v) and math.isfinite(b) and v >= 0 and b >= 0 and b <= v):
            d = 2.0 * b - v
            acc += d
            deltas.append(d)
            cvds.append(acc)
            any_valid = True
        else:
            deltas.append(math.nan)
            cvds.append(math.nan)
    if not any_valid:
        return None, None
    return deltas, cvds


def cvd_pivots_text(df: pd.DataFrame, last_n: int | None = None) -> str:
    """提取当前窗口内近期摆动高低点及其对应 CVD（纯客观数据，不下交易结论），
    帮助模型在读长表时快速核对价格与 CVD 是否背离。"""
    if df is None or len(df) < 10:
        return ""
    seg = df.tail(last_n) if last_n else df
    n = len(seg)
    if n < 10:
        return ""
    deltas, cvds = delta_cvd_series(seg)
    if cvds is None:
        return ""
    h = pd.to_numeric(seg["high"], errors="coerce").astype(float).tolist()
    l = pd.to_numeric(seg["low"], errors="coerce").astype(float).tolist()
    atr = 0.0
    if "atr" in seg.columns and seg["atr"].notna().any():
        atr = float(seg["atr"].dropna().iloc[-1])
    if not (math.isfinite(atr) and atr > 0):
        ranges = [hh - ll for hh, ll in zip(h, l) if math.isfinite(hh) and math.isfinite(ll)]
        atr = (sum(ranges) / len(ranges)) if ranges else 0.0
    if not (math.isfinite(atr) and atr > 0):
        return ""

    thr = 1.0 * atr
    k = 2
    cand = []
    for i in range(k, n - k):
        if h[i] >= max(h[i - k:i + k + 1]):
            cand.append((i, "H", h[i]))
        if l[i] <= min(l[i - k:i + k + 1]):
            cand.append((i, "L", l[i]))
    kept: list[tuple[int, str, float]] = []
    for i, t, p in cand:
        if not kept:
            kept.append((i, t, p))
            continue
        _, lt, lp = kept[-1]
        if t == lt:
            if (t == "H" and p > lp) or (t == "L" and p < lp):
                kept[-1] = (i, t, p)
        elif abs(p - lp) >= thr:
            kept.append((i, t, p))

    # 尾部最近 k 根尚无右侧确认，若创出更低低点或更高高点也纳入锚点，避免刚出背离时漏掉最新极值。
    lows = [(i, p) for i, t, p in kept if t == "L"]
    highs = [(i, p) for i, t, p in kept if t == "H"]
    tail_start = max(0, n - k - 1)
    tail_lo_i = min(range(tail_start, n), key=lambda i: l[i])
    tail_hi_i = max(range(tail_start, n), key=lambda i: h[i])
    if lows:
        last_li, last_lp = lows[-1]
        if tail_lo_i > last_li and (l[tail_lo_i] < last_lp or (tail_lo_i - last_li >= 4 and max(h[last_li:tail_lo_i + 1]) - l[tail_lo_i] >= thr)):
            lows.append((tail_lo_i, l[tail_lo_i]))
    elif n >= 10:
        prev_lo_i = min(range(0, tail_start), key=lambda i: l[i])
        lows = [(prev_lo_i, l[prev_lo_i]), (tail_lo_i, l[tail_lo_i])]
    if highs:
        last_hi, last_hp = highs[-1]
        if tail_hi_i > last_hi and (h[tail_hi_i] > last_hp or (tail_hi_i - last_hi >= 4 and h[tail_hi_i] - min(l[last_hi:tail_hi_i + 1]) >= thr)):
            highs.append((tail_hi_i, h[tail_hi_i]))
    elif n >= 10:
        prev_hi_i = max(range(0, tail_start), key=lambda i: h[i])
        highs = [(prev_hi_i, h[prev_hi_i]), (tail_hi_i, h[tail_hi_i])]

    lows = [(i, p) for i, p in lows if math.isfinite(cvds[i])][-4:]
    highs = [(i, p) for i, p in highs if math.isfinite(cvds[i])][-4:]
    if len(lows) < 2 and len(highs) < 2:
        return ""

    lab = lambda idx: idx - (n - 1)
    lines = []
    if len(lows) >= 2:
        row = " → ".join(f"{lab(i)}低{p:.2f}(cvd {fmt_signed_vol(cvds[i])})" for i, p in lows)
        (i1, p1), (i2, p2) = lows[-2], lows[-1]
        if p2 < p1 and cvds[i2] > cvds[i1]:
            row += "（最近两低：价更低而CVD更高）"
        lines.append("近期波段低点：" + row)
    if len(highs) >= 2:
        row = " → ".join(f"{lab(i)}高{p:.2f}(cvd {fmt_signed_vol(cvds[i])})" for i, p in highs)
        (i1, p1), (i2, p2) = highs[-2], highs[-1]
        if p2 > p1 and cvds[i2] < cvds[i1]:
            row += "（最近两高：价更高而CVD更低）"
        lines.append("近期波段高点：" + row)
    return "\n".join(lines)


@functools.lru_cache(maxsize=16)
def _read_seed(name: str) -> str:
    p = C.SEED_DIR / name
    return p.read_text(encoding="utf-8") if p.exists() else ""


@functools.lru_cache(maxsize=1)
def all_seed() -> str:
    """把 seed 目录下所有资料拼成一段，每次决策都整体给模型。
    顺序：人设 -> 逐棒检查单 -> 五个周期文件。"""
    order = ["00_人设与思维.txt", "01_逐棒检查单.txt", "02_EMA20用法.txt",
             "cycle_极速上涨.txt", "cycle_极速下跌.txt",
             "cycle_上涨通道.txt", "cycle_下跌通道.txt", "cycle_震荡区间.txt"]
    parts = []
    for name in order:
        txt = _read_seed(name)
        if txt:
            parts.append(f"===== {name} =====\n{txt}")
    return "\n\n".join(parts)


def persona_and_checklist() -> str:
    return _read_seed("00_人设与思维.txt") + "\n\n" + _read_seed("01_逐棒检查单.txt")


def cycle_seed(cycle: str) -> str:
    return _read_seed(f"cycle_{cycle}.txt")


_SEED_HEADER = "【价格行为全部参考资料（五个周期都在里面，自己判断当前是哪个；以下资料和例子均只是参考，不是规则）】\n"


def shared_seed_prefix() -> str:
    """plan 与 decide、全品种、全周期 100% 字节级共享的静态知识前缀。
    置于 system 最顶部，使跨阶段/跨周期/跨品种请求全部命中同一份 KV-Cache。"""
    return _SEED_HEADER + all_seed()


def bars_to_text(df: pd.DataFrame, last_n: int | None = None, *,
                 include_flow: bool = True, anchored: bool = False) -> str:
    """K 线转紧凑文本。隐藏时间，只给序号与 OHLC + EMA20 + 量（有主动买量时附净量与窗口 CVD）。
    anchored=True 时采用 1 起递增序号且不丢弃旧行，相邻 K 线仅末尾追加 1 行，最大化前缀缓存命中率。"""
    return _bars_core(df, last_n, include_flow=include_flow, anchored=anchored)


def _bars_core(df: pd.DataFrame, last_n: int | None = None, *,
               include_flow: bool = True, anchored: bool = False) -> str:
    if last_n:
        df = df.tail(last_n)
    has_ema = "ema20" in df.columns
    has_vol = "tick_volume" in df.columns
    deltas, cvds = delta_cvd_series(df) if include_flow else (None, None)
    has_flow = deltas is not None and cvds is not None
    head = ("序号 开 高 低 收"
            + (" ema20" if has_ema else "")
            + (" 量" if has_vol else "")
            + (" 净量 cvd" if has_flow else ""))
    lines = [head]
    base = len(df)
    for k, (_, r) in enumerate(df.iterrows()):
        idx = (k + 1) if anchored else (k - base + 1)  # anchored: 1..N（末行最新）；传统: ...-2,-1,0（0=最新）
        row = f"{idx} {r['open']:.2f} {r['high']:.2f} {r['low']:.2f} {r['close']:.2f}"
        if has_ema and pd.notna(r["ema20"]):
            row += f" {r['ema20']:.2f}"
        elif has_ema:
            row += " -"                      # 前面 K 线不够算 ema20，占位，保证列对齐
        if has_vol:
            row += f" {fmt_vol(r['tick_volume'])}"
        if has_flow:
            row += f" {fmt_signed_vol(deltas[k])} {fmt_signed_vol(cvds[k])}"
        lines.append(row)
    return "\n".join(lines)


def h1_text(m15_close_time: int, *, include_flow: bool = True, anchored: bool = False) -> str:
    """给 AI 看的大周期文本：只含已收盘的大周期（无未来函数），最近 N 根。"""
    h1 = D.h1_closed_before(m15_close_time, C.H1_CONTEXT_BARS)
    if len(h1) == 0:
        return ""
    return _bars_core(h1, include_flow=include_flow, anchored=anchored)


# ---------- 阶段一：开局 plan ----------

PLAN_SYSTEM = """【任务指令：开局结构与周期评估】
你是价格行为交易分析师。下面给你两个周期的 K 线（已隐藏日期和品种；具体周期标签见下方 K 线标题）：
大周期（已收盘，定大方向）和当前周期（找入场）。每根给了：序号 开 高 低 收 ema20 量（若开启订单流且数据源提供，末尾会附 净量 cvd）。
ema20 是20根指数均线（只用该根及之前的收盘价算，无未来信息）。
量 是这根 K 线的成交量，只用来和前后几根比大小（放量/缩量），不同品种单位不同，不要看绝对数。
净量 是主动买量减主动卖量（Δ），cvd 是当前窗口内净量的累计曲线，用于辅助观察主动买卖动能及价量背离。
先看大周期定大方向（多头/空头/震荡），再看当前周期的具体结构。
价格行为里 20EMA 很重要：强趋势里价格常沿 20EMA 走、回调到 20EMA 附近；震荡里价格在 20EMA 两侧反复穿越、均线走平。
你的任务：判断当前周期的市场周期，并给出上下两个关键价格（上方阻力、下方支撑）。
市场周期只能是这五个之一：极速上涨、极速下跌、上涨通道、下跌通道、震荡区间。

重要：上方阻力和下方支撑之间的距离，至少要有 {MIN_TP1_ATR} 个 ATR 宽。
因为入场后 TP1 常放到区间对侧，区间太窄则 TP1 到不了最小盈利。
如果这段行情找不出这么宽的清晰结构，就不要硬画一个窄区间，直接判铁丝网、给 skip 跳过。

如果这段行情没有清晰结构、不值得做（例如铁丝网 barbwire：价格贴着 20EMA 来回缠、全是小实体和十字星、上下边界几乎重叠），
就不要硬给交易区间。此时把 skip 设为你想跳过的 K 线根数（{SKIP_MIN} 到 {SKIP_MAX} 之间，最多 {SKIP_MAX} 根），程序会快进这么多根，再让你重新判断。
有清晰的支撑阻力、值得等机会时，skip 填 0。

上面的资料和例子都只是参考，不是规则。你可以不照做。
如果你看到的行情和资料不一样，按你自己的判断来。

只输出一个 JSON，不要任何别的文字：
{"cycle":"五选一","upper":上方价(数字),"lower":下方价(数字),"skip":0或要跳过的根数,"reason":"为什么，一两句，说清大周期方向、是否跳过及原因"}
"""


def _plan_system_body() -> str:
    return (PLAN_SYSTEM
            .replace("{MIN_TP1_ATR}", f"{C.MIN_TP1_ATR:g}")
            .replace("{SKIP_MIN}", str(C.SKIP_MIN))
            .replace("{SKIP_MAX}", str(C.SKIP_MAX)))


def build_plan_prompt(warmup: pd.DataFrame, min_gap: float = 0.0,
                      atr: float = 0.0, extra: str = "", *,
                      include_flow: bool = True, facts_text: str = "") -> tuple[str, str]:
    base, high = C.BASE_TF_LABEL, C.HIGH_TF_LABEL
    # 静态 seed 置顶，plan 与 decide 及全周期 100% 共享前 ~25k token KV-Cache。
    system = shared_seed_prefix() + "\n\n" + _plan_system_body()
    m15_close = int(warmup["time"].iloc[-1]) + C.BASE_TF_SEC
    h1 = h1_text(m15_close, include_flow=include_flow)
    parts = []
    if h1:
        parts.append(f"【大周期 {high}（已收盘，定大方向；0=最新已收盘的K线）】\n" + h1)
    parts.append(f"【当前周期 {base}（0=最新）】\n" + bars_to_text(warmup, C.CONTEXT_BARS, include_flow=include_flow))
    if min_gap > 0:
        # 程序已算好最小点距，直接告诉 AI，省得它自己估 ATR。
        parts.append(f"【硬性要求】当前周期={base}，大周期={high}；阻力和支撑的距离（阻力 − 支撑）至少 {min_gap:.2f} 点"
                     f"（当前 ATR≈{atr:.2f}，={C.MIN_TP1_ATR:g} 个 ATR）。"
                     f"达不到就别画区间，判铁丝网给 skip 跳过。")
    if facts_text:
        parts.append(facts_text)
    if extra:      # 辅助数据放在动态决策区
        parts.append("【辅助数据（订单流/期权/挂单墙/成交量分布，参考，不是规则）】\n" + extra)
    if include_flow:
        pv_txt = cvd_pivots_text(warmup, C.CONTEXT_BARS)
        if pv_txt:
            parts.append(f"【当前周期 {base} 近期波段与 CVD 对照（0=最新收盘，负数表示向前偏移根数，参考，不是规则）】\n" + pv_txt)
    return system, "\n\n".join(parts)


# ---------- 阶段二：收盘 decide ----------

DECIDE_SYSTEM = """【任务指令：逐根收盘决策】
你是价格行为交易分析师，根据已收盘的 K 线做决策。日期和品种已隐藏。
给你两个周期：大周期（已收盘，定大方向）和当前周期（收盘决策），具体周期标签与参数见下方 K 线标题和【硬性要求】。
每根给了：序号 开 高 低 收 ema20 量（若开启订单流且数据源提供，末尾会附 净量 cvd）。
ema20 是20根指数均线（只用该根及之前的收盘价算，无未来信息）。
量 是这根 K 线的成交量，只用来和前后几根比大小（放量/缩量），不同品种单位不同，不要看绝对数。
净量（Δ=主动买量−主动卖量）和 cvd（当前窗口内净量累计值）用于辅助观察主动买卖动能与 CVD 背离，不同品种绝对单位不同，只看同窗口内高低点相对变化和斜率。
注：为稳定长上下文，下方 K 线表可能使用 1 起递增序号（末行=最新已收盘 K 线），并在最底部提供【最新 3 根速览】（-2/-1/0，0=最新收盘）方便直接核对最新信号棒。
先用大周期看大方向，再在当前周期上顺大方向找入场；结合 20EMA 看（收盘在均线哪一侧、是否回踩均线、均线斜率）。
请针对最新收盘线做一次决策。持仓时仅在新触及支撑或阻力带时分析，连续触及同一带不重复分析。

你能选的动作（action）只有这些：
- hold：这一根不动。
- place_stop：挂突破单（价格突破某价才成交）。
- place_limit：挂限价单（价格回到某价才成交）。
- cancel：撤掉当前挂单。
- modify：仅持仓时可用，只能将尚未触发的止盈目标向盈利方向延伸。

新开仓硬性纪律与订单类型原则（稳健高卡玛版，所有硬规则由程序校验，违规开仓会被硬拦截转为 hold）：
- 顺大周期铁律：必须以【程序客观结构事实】给出的大周期收盘与 EMA20 方向为准（收在 EMA20 上方只做多 buy，下方只做空 sell），严禁逆大周期抄底或摸顶。
- 铁丝网与波动禁忌：近 20 根穿越 EMA20 超过 {MAX_CROSS} 次（铁丝网）、信号棒振幅超过 {MAX_SIG_ATR} ATR（高潮长棒）或波动扩张比超过 {MAX_VOL_EXP} 时，一律 hold 不开新单。
- 趋势周期（极速上涨、极速下跌、上涨通道、下跌通道）：
  1. 顺大周期且非铁丝网时，既可用限价单（place_limit）在健康回调位（EMA20 附近或近 20 根顺向位置 [0.20, 0.85]）接回踩，也可用突破单（place_stop）在回调结束恢复顺势时顺势突破入场。
  2. 严禁追高/追低（近 20 根顺向位置 > 0.95 的极端位追突破会被硬拦截），也严禁逆均线深跌接飞刀（收盘顺向偏离 EMA20 < -0.5 ATR 或 20 根位置 < 0.20 会被硬拦截）。
- 震荡区间与防左右脑互搏：
  1. 震荡区间严禁挂突破单（place_stop 会被程序直接硬拦截）；仅允许在顺大周期一侧的清晰边界用限价单（place_limit）高抛低吸，若边界已被挤压/贴边蓄力宁可 hold。
  2. 周期判断必须保持连续性，不得在相邻 K 线反复横跳；刚从震荡区间切入趋势周期须至少连续确认 {CYCLE_CONFIRM} 根，未满确认棒数禁止追突破单（place_stop）。
- 挂单保鲜：未成交挂单超过【硬性要求】注明的保鲜上限根数将被程序自动撤单，挂单价应贴合近期可达结构，避免挂在遥远价位长期空等。

CVD 背离自主判断参考（仅当下方 K 线提供 净量/cvd 时结合价格行为自主判断，不是死规则）：
- 看涨底背离：价格创阶段新低（含下影线）但对应 cvd 未同步创新低、反而抬高或净量明显转正，往往说明下方卖压衰竭、存在被动买盘承接。此环境下慎继续顺旧跌势挂空或追空；若当前已有未成交空单且出现止跌或反抽迹象，应优先评估 cancel 撤掉空单。
- 看跌顶背离：价格创阶段新高（含上影线）但对应 cvd 未同步创新高、反而回落或净量明显转负，往往说明上方买盘乏力、存在被动抛压吸收。此环境下慎追多或挂多；若当前已有未成交多单且动能转弱，应优先评估 cancel 撤单。
- 极速单边强趋势中的短暂背离也可能继续被趋势碾压，请结合 20EMA、大周期方向与信号棒形态综合判断，并在 reason 里写清 CVD 是否有背离以及是否影响你的决策。

持仓期管理纪律（稳健高卡玛版，默认关闭 AI 持仓干预）：
- 你不能主动市价平仓。持仓后默认完全交给预设止损、TP1（触发自动平仓 {TP1_PCT}% 并将剩余仓位止损移至入场价保本）、TP2 与超时规则自动执行。
- 默认关闭持仓期反向平仓挂单与 modify 改单（程序会拦截此类请求）；持仓期间原则上直接 hold 并更新你对最新支撑阻力 upper/lower 和周期的判断即可。

开仓规则（仅 place_stop / place_limit）：
1. 必须给 entry、sl、tp1、tp2 四个价。
2. 买单：tp1>entry 且 sl<entry；卖单：tp1<entry 且 sl>entry；tp2 不得近于 tp1。
3. 止损宽度硬边界：止损距入场须在【硬性要求】注明的最小 ATR 下限到 {MAX_SL_ATR} ATR 之间；若小于下限程序会自动放宽至下限，超过 {MAX_SL_ATR} ATR 则拒单。程序不再因高盈亏比而反向拉宽你的有效结构止损。
4. TP1 距入场至少 {MIN_TP1_ATR} 个 ATR 且盈亏比不低于 1.0R，优先瞄准 {TP1_DEFAULT_RR}R 结构目标（触发后平部分仓位并移保本）；TP2 在趋势周期优先瞄准 {TP2_DEFAULT_RR}R 附近大结构目标，在震荡区间放在 {TP2_RANGE_RR}R 或区间对侧附近。

止损止盈怎么放（按 K 线结构，不要剥头皮）：
- 止损放在"结构位"：信号棒的另一侧、最近的摆动高/低点之外、或关键支撑阻力之外，让价格有正常波动的空间。
- 不要把止损贴着入场价放很小的止损（那是剥头皮）。止损离入场一般要有像样的空间，参考当前波动（ATR）：太小的止损很容易被正常波动扫掉。
- tp1 放在下一个结构目标：前一个摆动高/低点、测量移动(measured move)目标、或区间对侧。让这一单能吃到一段像样的行情，而不是赚几个点就跑。
  tp1 尽量往远挑，别贴着入场放近目标；在允许的盈亏比范围内优先选更远的结构位（盈亏比靠近上限而不是下限）。
  tp1 距入场至少 {MIN_TP1_ATR} 个 ATR 是硬底线，但能放更远就放更远，拿更多点数。
- tp2 放更远的结构目标，让趋势单能拿得更远。
  特别是明确的趋势周期（上涨通道/下跌通道/极速上涨/极速下跌）：tp2 不要卡在入场附近一两个结构，
  要放到趋势的下一个大目标（更远的摆动高低点、整数关口、通道对边、测量目标），让顺势单吃到一大段。
  tp1 平一半落袋后，剩半仓靠的就是 tp2——tp2 定太近，趋势走出去的利润就拿不到。
  只有震荡区间才把 tp2 收在区间对侧附近。
- 总之：止损和止盈都按你对 K 线结构的判断来定价位，追求吃到结构性的一段行情，不要做只赚几跳的剥头皮单。

每个决策都要写 reason（理由），说清你把止损止盈放在哪个结构位、为什么；
也要说一下你为什么把支撑阻力(upper/lower)放在现在这两个价位。

每次决策都要重新给出当前你看到的上方阻力(upper)和下方支撑(lower)两个价位：
按最新这根 K 线重新判断，不要照搬开局或上次的值。价格跌破原支撑就把 lower 下移到新的结构位，
突破原阻力就把 upper 上移。这两个价位用于显示和触发后续持仓分析，不会直接改变已有的挂单或持仓。
upper 与 lower 的距离至少要 {MIN_TP1_ATR} 个 ATR（太窄的区间不会被采用，会保持原区间）。

上面的资料和过去的例子都只是参考，不是规则。你可以不照做，按你自己对这段行情的判断来。
在 reason 里写清楚：你参考了什么，或者为什么没参考。

只输出一个 JSON，不要任何别的文字：
{"action":"上面五选一","side":"buy或sell(下单才填)","entry":数字,"sl":数字,"tp1":数字,"tp2":数字,"upper":当前阻力价,"lower":当前支撑价,"cycle":"当前你判断的周期","reason":"理由"}
若本次提供了【辅助数据】，请在决策 JSON 中额外增加 "flow_effect" 字符串，简述市场证据如何影响本次动作；没有影响写 "none"。
不下单的动作(hold/cancel)把 entry/sl/tp1/tp2 填 0，但 upper/lower 每次都要给真实价位。
modify 时 entry 和 sl 必须填 0，只填要延伸的 tp1 或 tp2 的新价格，未改动的目标填 0。
"""


def _decide_system_body() -> str:
    return (DECIDE_SYSTEM
            .replace("{MIN_TP1_ATR}", f"{C.MIN_TP1_ATR:g}")
            .replace("{MAX_SL_ATR}", f"{C.MAX_SL_ATR:g}")
            .replace("{TP1_DEFAULT_RR}", f"{C.TP1_DEFAULT_RR:g}")
            .replace("{TP2_DEFAULT_RR}", f"{C.TP2_DEFAULT_RR:g}")
            .replace("{TP2_RANGE_RR}", f"{C.TP2_RANGE_RR:g}")
            .replace("{TP1_PCT}", f"{int(round(C.TP1_CLOSE_RATIO * 100))}")
            .replace("{MAX_CROSS}", f"{C.GUARD_MAX_EMA_CROSS_20}")
            .replace("{MAX_SIG_ATR}", f"{C.GUARD_MAX_SIG_BAR_ATR:g}")
            .replace("{MAX_VOL_EXP}", f"{C.GUARD_MAX_VOL_EXPAND:g}")
            .replace("{CYCLE_CONFIRM}", f"{C.GUARD_CYCLE_CONFIRM_BARS}"))


def build_decide_prompt(ctx: pd.DataFrame, state_text: str, cycle: str,
                        cards_text: str, min_tp1_pts: float = 0.0,
                        atr: float = 0.0, extra: str = "", *,
                        include_flow: bool = True,
                        facts_text: str = "", memory_text: str = "",
                        h1_df: pd.DataFrame | None = None,
                        ltf_df: pd.DataFrame | None = None,
                        anchored: bool = False) -> tuple[str, str]:
    """构建收盘决策提示词（KV-Cache 前缀最大化布局）：
    1) system = 静态全量 seed（跨 plan/decide/全周期 100% 共享） + 跨周期不变的决策纪律；
    2) user 严格按“慢变→快变”排布：经验卡(粘滞固定) → 大周期 K 线(追加式) → 当前周期 K 线(追加式)
       → 动态参数/持仓状态/工作记忆/客观事实/辅助数据/CVD波段/最新3根K线速览（最底部高注意力区）。"""
    base, high = C.BASE_TF_LABEL, C.HIGH_TF_LABEL
    min_sl_atr = C.min_sl_atr_for(base)
    max_pending = C.max_pending_bars_for(base)
    pending_cap = max_pending if max_pending > 0 else C.MAX_BARS
    system = shared_seed_prefix() + "\n\n" + _decide_system_body()

    parts = []
    # ---- 慢变前缀层（缓存命中核心）----
    if cards_text:
        parts.append("【历史案例：按动作相对不动的模拟净差评估，不把整局盈亏归给单步。旧例贡献未知；各步净差不可相加，也不保证重现。】\n" + cards_text)

    if h1_df is not None:
        h1 = _bars_core(h1_df, include_flow=include_flow, anchored=anchored) if len(h1_df) else ""
    else:
        m15_close = int(ctx["time"].iloc[-1]) + C.BASE_TF_SEC
        h1 = h1_text(m15_close, include_flow=include_flow, anchored=anchored)
    if h1:
        h1_note = "序号 1 起递增，末行=最新已收盘 K 线" if anchored else "0=最新已收盘的K线"
        parts.append(f"【大周期 {high}（已收盘，定大方向；{h1_note}）】\n" + h1)

    if anchored and ltf_df is not None and len(ltf_df):
        ltf_str = _bars_core(ltf_df, include_flow=include_flow, anchored=True)
        parts.append(f"【当前周期 {base}（序号 1 起递增，末行=最新已收盘 K 线）】\n" + ltf_str)
    else:
        ltf_note = "序号 1 起递增，末行=最新" if anchored else "0=最新"
        parts.append(f"【当前周期 {base}（{ltf_note}）】\n"
                     + bars_to_text(ctx, C.CONTEXT_BARS, include_flow=include_flow, anchored=anchored))

    # ---- 每根动态决策区（置底，不破坏上方长前缀缓存，同时处于模型最高注意力位置）----
    if min_tp1_pts > 0:
        parts.append(
            f"【硬性要求】当前周期={base}，大周期={high}，挂单保鲜上限 {pending_cap} 根；"
            f"若下单，止损须在 {min_sl_atr:g}~{C.MAX_SL_ATR:g} ATR（{min_sl_atr * atr:.2f}~{C.MAX_SL_ATR * atr:.2f} 点）；"
            f"TP1 距入场至少 {min_tp1_pts:.2f} 点（当前 ATR≈{atr:.2f}，={C.MIN_TP1_ATR:g} 个 ATR），优先瞄准 {C.TP1_DEFAULT_RR:g}R。"
        )
    else:
        parts.append(
            f"【硬性要求】当前周期={base}，大周期={high}，挂单保鲜上限 {pending_cap} 根；"
            f"若下单，止损须在 {min_sl_atr:g}~{C.MAX_SL_ATR:g} ATR，TP1 优先瞄准 {C.TP1_DEFAULT_RR:g}R。"
        )
    parts.append("【当前持仓/挂单状态】\n" + state_text)
    if memory_text:
        parts.append(memory_text)
    if facts_text:
        parts.append(facts_text)
    if extra:
        parts.append("【辅助数据（订单流/期权/挂单墙/成交量分布，参考，不是规则）】\n" + extra)
    if include_flow:
        pv_txt = cvd_pivots_text(ctx, C.CONTEXT_BARS)
        if pv_txt:
            parts.append(f"【当前周期 {base} 近期波段与 CVD 对照（0=最新收盘，负数表示向前偏移根数，参考，不是规则）】\n" + pv_txt)
    recap_n = getattr(C, "PROMPT_RECENT_BARS_RECAP", 3)
    if anchored and recap_n > 0 and len(ctx) > 0:
        k = min(recap_n, len(ctx))
        parts.append(f"【最新 {k} 根 {base} K 线速览（0=最新收盘，对应上方当前周期表末 {k} 行）】\n"
                     + bars_to_text(ctx.tail(k), include_flow=include_flow, anchored=False))
    user = "\n\n".join(parts)
    return system, user


def state_to_text(state) -> str:
    if state.position is not None:
        p = state.position
        if not C.ALLOW_MODIFY and not C.ALLOW_REVERSE_EXIT:
            note = "(TP1已部分止盈，剩仓止损已移至保本，由止盈止损自动执行)" if (p.half_closed and C.TP1_BREAKEVEN) else (
                "(TP1已部分止盈，由止盈止损自动执行)" if p.half_closed else "(持仓由TP1/TP2/SL自动执行，默认不改单、不挂反向平仓单)"
            )
        else:
            if p.half_closed:
                note = "(TP1已平半仓，止损已移保本，只能延伸TP2)" if C.TP1_BREAKEVEN else "(TP1已平半仓，止损锁定，只能延伸TP2)"
            else:
                note = "(止损锁定，只能延伸TP1或TP2)"
        text = (f"持仓: {p.side} 入场{p.entry:.2f} 止损{p.sl:.2f} "
                f"tp1={p.tp1:.2f} tp2={p.tp2:.2f} {note}")
        if state.pending is not None and state.pending.side != p.side:
            o = state.pending
            text += (f"\n已挂反向平仓单: {o.kind} {o.side} 触发价{o.entry:.2f}"
                     "（触及即平仓结束本局，不开新仓；可 cancel 撤销或重下反向单改价）")
        return text
    if state.pending is not None:
        o = state.pending
        return (f"挂单: {o.kind} {o.side} 入场{o.entry:.2f} 止损{o.sl:.2f} "
                f"tp1={o.tp1:.2f} tp2={o.tp2:.2f}")
    return "空仓，无挂单。"
