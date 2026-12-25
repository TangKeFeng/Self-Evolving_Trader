"""全局配置。改默认规则就改这里。"""
import datetime as _dt
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# 默认开放多品种、多周期监控；只启动已配置的市场，每路都可能产生模型费用。
MULTI_MARKET_ENABLED = True

# 数据路径
M15_PATH = Path(r"D:\MT5_K线数据\XAUUSD_M15.parquet")
H1_PATH = Path(r"D:\MT5_K线数据\XAUUSD_H1.parquet")
TICK_DIR = Path(r"D:\MT5_tick数据\tickmonths")
TICK_PRICE_SCALE = 100.0        # tick 里的 bid_p/ask_p 要除以这个数

# 产物路径
SEED_DIR = ROOT / "knowledge" / "seed"
CARDS_DIR = ROOT / "knowledge" / "cards"
EPISODES_DIR = ROOT / "episodes"
EPISODES_CSV = ROOT / "episodes.csv"

# 市场周期（五类）
CYCLES = ["极速上涨", "极速下跌", "上涨通道", "下跌通道", "震荡区间"]

# ---- 周期配置 ----
# 当前周期(主图) 与 大周期(定方向) 的秒数。
# 回测默认 M15 + H1，保持历史行为不变；实盘按所选周期覆盖。
BASE_TF_SEC = 900       # 当前周期每根秒数（M15=900）
HIGH_TF_SEC = 3600      # 大周期每根秒数（H1=3600）
BASE_TF_LABEL = "M15"   # 显示用；品种不告诉 AI，但周期可以
HIGH_TF_LABEL = "H1"

# 当前周期 -> 自动配的大周期（币安 interval 名）
TF_PAIR = {
    "1m": "15m", "5m": "30m", "15m": "1h", "30m": "2h", "1h": "4h", "4h": "1d",
}
TF_SECONDS = {"1m": 60, "5m": 300, "15m": 900, "30m": 1800, "1h": 3600,
              "2h": 7200, "4h": 14400, "1d": 86400}

def set_timeframe(base_interval: str):
    """实盘切周期时调用：设置 BASE/HIGH 的秒数与标签。"""
    global BASE_TF_SEC, HIGH_TF_SEC, BASE_TF_LABEL, HIGH_TF_LABEL
    high_interval = TF_PAIR.get(base_interval, "1h")
    BASE_TF_SEC = TF_SECONDS[base_interval]
    HIGH_TF_SEC = TF_SECONDS[high_interval]
    BASE_TF_LABEL = base_interval
    HIGH_TF_LABEL = high_interval
    return high_interval

# 预设品种（也可手动输入，程序会去币安核对）
PRESET_SYMBOLS = ["XAUUSDT", "XAGUSDT", "BTCUSDT", "ETHUSDT", "SOLUSDT"]

def _load_dates(path):
    """本地 JSON：train_end、sample_start、sample_end，均为 YYYY-MM-DD（UTC）。
    未设置时使用全部历史数据，不划出独立测试期。
    """
    if not path.exists():
        return 2**63 - 1, -(2**63), 2**63 - 1
    dates = json.loads(path.read_text(encoding='utf-8-sig'))
    def timestamp(key):
        day = _dt.date.fromisoformat(dates[key])
        return int(_dt.datetime.combine(day, _dt.time(), _dt.timezone.utc).timestamp())
    start, end = timestamp('sample_start'), timestamp('sample_end')
    if start >= end:
        raise ValueError('sample_start 必须早于 sample_end')
    return timestamp('train_end'), start, end


TRAIN_END, SAMPLE_START, SAMPLE_END = _load_dates(Path(__file__).with_name('local_dates.json'))
TEST_START = TRAIN_END

# 一局参数
WARMUP_BARS = 200               # AI 开局先看多少根（给出上下价和周期）
MAX_BARS = 80                   # 碰到区间后，一局最多走多少根
ATR_PERIOD = 14
ATR_MULT = 0.75                 # 区间宽度 = 上/下价 ± ATR_MULT * ATR（默认各 0.75 ATR，总带宽 1.5 ATR）
MIN_TP1_ATR = 3.0               # TP1 距入场至少这么多个 ATR；不够则打回让 AI 重选（用户定：3 个 ATR）
MAX_TP1_RETRY = 2               # TP1 不够时最多重试几次；仍不够则保持 AI 的决策
ZONE_LEAVE_ATR = 1.0            # 价格离区间超过这么多 ATR 且无单无仓 -> 结束
CONTEXT_BARS = 100              # 每次决策给 AI 看的 M15 K 线根数（也是经验卡里存的根数）
H1_CONTEXT_BARS = 80            # 每次决策给 AI 看多少根"已收盘"的 H1（大周期，防未来函数）

# 换区间：价格走远时让 AI 重新给上下价
REZONE_LEAVE_ATR = 2.0          # 收盘离开当前区间这么多 ATR（且无单无仓）-> 换区间
MAX_REZONE = 3                  # 一局最多换几次区间，超过则结束（未成交）

# 跳过（AI 判铁丝网/没机会，主动快进 N 根再重判）
SKIP_MIN = 1                    # AI 给的跳过根数下限（夹住）
SKIP_MAX = 5                    # 上限（单次跳过铁丝网最多 5 根 K 线）
MAX_SKIP = 5                    # 一局最多跳几次，超过则作废

# 经验卡（2.0：三层周期隔离 + PA结构相似度 + 时效衰减 + 精编瘦身）
CARDS_PER_SIDE = 6             # 发卡：盈利最多6 + 亏损最多6（精编高纯度案例，降本且防上下文稀释）
CARD_WIN_R = 0.0                # R > 这个值 = 赢卡
CARD_LOSS_R = 0.0              # R < 这个值 = 亏卡（R==0 不发）
CARD_MIN_ABS_DELTA_R = 0.15     # 开单发卡时过滤 |delta_R| < 0.15R 的微弱噪音水卡
CARD_RECENCY_HALF_LIFE_DAYS = 30.0  # 时效新鲜度半衰期（天）；<=0 关闭衰减
CARD_RENDER_RAW_BARS = 8        # 喂给 AI 时每张卡展示的最近原始 K 线根数（完整20根照旧存盘）
CARD_RENDER_REASON_CHARS = 240  # 喂给 AI 时理由精编长度（完整理由照旧存盘）
CARD_STRICT_INTERVAL = True     # K 线时间周期硬隔离（如 5m 卡绝不混发给 15m/1h）
CARD_ALLOW_SIBLING_CYCLE = True # 本形态周期不足时允许从同向近亲周期补齐（趋势与震荡绝不混发）
CARD_ALLOW_CROSS_SYMBOL_FALLBACK = True  # 同周期同品种不足时允许同周期跨品种按 PA 结构补齐
COMPRESS_TRIGGER = 45          # 某周期盈利卡或亏损卡攒到这个数 -> 压缩一次
COMPRESS_KEEP = 30            # 压缩后每侧留几张（让 AI 选）
OVERLAP_EXCLUDE_DAYS = 0        # 0 = 关闭时间窗口排除；>0 时排除与当前局前后各 N 天重叠的卡
COMPRESSED_OUT_DIR = CARDS_DIR / "compressed_out"   # 被压缩掉的卡归档到这里（不删）
COMPRESS_LOG = CARDS_DIR / "_compress_log.jsonl"     # 每次压缩记录：留谁删谁+AI理由
# 经验卡里的 K 线（大小周期都一样）：共看 CARD_HIST_BARS 根，
# 最近 CARD_RAW_BARS 根存原始数据(开高低收ema20量)，更早的那几十根只存程序算出的"关键结构"。
# 决策看的实时行情不受影响,仍是 CONTEXT_BARS/H1_CONTEXT_BARS。
CARD_HIST_BARS = 100
CARD_RAW_BARS = 20
CARD_PIVOT_ATR = 1.5            # 摆动高低点：和上一个摆动点至少差这么多个 ATR 才算
CARD_PIVOT_MAX = 6              # 最多列几个摆动点（取最近的）
CARD_VOL_SPIKE = 2.0            # 放量：成交量 >= 均量的这么多倍
CARD_VOL_MAX = 3                # 最多列几根放量的
CARD_AFTER_MAX = 10             # "之后发生了什么"最多列几步

# 参考价成交后的成本估算，单位 bp = 0.01%；默认零兼容旧记录，按交易品种校准。
SPREAD_BPS = 0.0       # 全点差，每边扣一半
SLIPPAGE_BPS = 0.0     # 每边平均执行损耗（所有成交统一估计）
COMMISSION_BPS = 0.0   # 单边成交额费率
# 同一根 K 线里同时碰到止损和止盈时，用 tick 判断谁先到
USE_TICK_FOR_SAME_BAR = True

# ---- 稳健高卡玛版风控、出场与防左右脑互搏硬拦截配置 ----
# 持仓管理开关（基于 9,700+ 笔历史回测与实盘反事实研究：默认关闭持仓期 AI 干预）
ALLOW_REVERSE_EXIT = False      # 默认关闭持仓期 AI 反向平仓挂单
ALLOW_MODIFY = False            # 默认关闭持仓期 AI modify 改单
SKIP_IN_POSITION_AI = True      # 默认开启：当反向平仓与改单均关闭且无挂单时，持仓期完全本地监控不调模型（省费且防打断决定阶段缓存）

# KV-Cache 提示词前缀缓存优化配置（上游缓存未命中单价约为命中的 50 倍）
PROMPT_CACHE_ENABLED = True     # 启用追加式锚定 K 线窗口与慢变置前提示词布局
CARD_CACHE_BARS = 16            # 默认同一形态周期与模式下粘滞复用经验卡的 K 线根数（0=每根重选；周期/模式/卡库变动立即刷新）
CARD_CACHE_BARS_BY_TF = {
    "1m": 24, "5m": 24, "15m": 16, "30m": 12, "1h": 8, "4h": 4,
}
PROMPT_CACHE_WINDOW_GROWTH = 16 # 默认锚定 K 线窗口最多向后追加多少根后同步重置锚点（与 CARD_CACHE_BARS 按周期对齐）
PROMPT_CACHE_WINDOW_GROWTH_BY_TF = {
    "1m": 24, "5m": 24, "15m": 16, "30m": 12, "1h": 8, "4h": 4,
}
PROMPT_RECENT_BARS_RECAP = 3    # 追加式窗口模式下，在提示词最底部附带最近 N 根 K 线速览（0=最新），保证信号棒注意力

# 止损/止盈与保本管理（稳健高卡玛版）
SL_ATR_ENFORCE = True           # 启用 ATR 止损上下限校验，取消旧版 RR_MAX=1.5 拉宽结构止损
MIN_SL_ATR = 2.5                # 默认止损下限（ATR 倍数）
MIN_SL_ATR_BY_TF = {
    "1m": 3.0, "5m": 3.0, "15m": 2.5, "30m": 2.5, "1h": 2.5, "4h": 2.5,
}
MAX_SL_ATR = 10.0               # 止损上限（ATR 倍数，防离谱误填并兼容低波压缩后的结构摆动止损）
TP1_RR_MIN = 1.0                # TP1 盈亏比硬底线（低于则外推，绝不拉窄止损）
TP1_DEFAULT_RR = 1.5            # TP1 默认目标盈亏比（稳健高卡玛版核心锚点）
TP2_DEFAULT_RR = 3.0            # 趋势周期 TP2 推荐盈亏比
TP2_RANGE_RR = 2.5              # 震荡区间 TP2 推荐盈亏比
TP1_CLOSE_RATIO = 0.5           # TP1 触发时平仓比例（默认 0.5 平半仓，可设 0.35~0.50）
TP1_BREAKEVEN = True            # TP1 触发后剩余仓位止损自动移至入场价保本

# 挂单保鲜：超期未成交自动撤单（避免陈旧挂单在结构破坏后被动成交）
MAX_PENDING_BARS = 6            # 默认挂单最大存活 K 线数（0 = 关闭）
MAX_PENDING_BARS_BY_TF = {
    "1m": 10, "5m": 8, "15m": 6, "30m": 6, "1h": 2, "4h": 2,
}

# 入场硬拦截与防左右脑互搏配置
HARD_ENTRY_GUARDRAILS = True    # 硬拦截总开关（违规开仓直接转 hold 并写明原因）
GUARD_REQUIRE_HTF_EMA = True    # 强制顺大周期已收盘 EMA20 方向（逆大周期硬拦截）
GUARD_MAX_EMA_CROSS_20 = 4      # 近 20 根收盘穿越 EMA20 次数上限（超过判铁丝网禁开单）
GUARD_MAX_OVERLAP_5 = 0.65      # 近 5 根相邻 K 线重叠度上限（参考/铁丝网识别）
GUARD_MIN_LTF_EMA_DIST_ATR = -0.5  # 顺向偏离当前周期 EMA20 下限（防逆均线深跌接飞刀）
GUARD_MIN_POS_20BAR = 0.20      # 近 20 根区间顺向位置下限（防极端接飞刀）
GUARD_MAX_POS_20BAR = 0.95      # 近 20 根区间顺向位置上限（防极端追高/追低）
GUARD_MAX_SIG_BAR_ATR = 2.2     # 信号棒总振幅上限（防高潮长棒追单）
GUARD_MAX_VOL_EXPAND = 1.80     # 短期波动扩张比 atr5/atr20 上限（在 Core 455 笔边际校验下 1.80 优于 1.65 达 +7.1R）
GUARD_BLOCK_RANGE_STOP = True   # 严禁在震荡区间下 place_stop 突破单
GUARD_CYCLE_CONFIRM_BARS = 2    # 从震荡区间切入趋势周期须连续确认的棒数（防相邻棒左右脑互搏）
GUARD_MAX_EST_COST_R = 0.15     # 启用成本模型时，单笔预估双边成本占 1R 上限
PLAN_FALLBACK_SKIP = True       # 开局 plan 两次解析失败时返回 skip 跳过，不交易盲兜底区间

_TF_ALIASES = {
    "M1": "1m", "M5": "5m", "M15": "15m", "M30": "30m",
    "H1": "1h", "H2": "2h", "H4": "4h", "D1": "1d",
}


def _norm_tf(tf_label: str | None = None) -> str:
    raw = (tf_label or BASE_TF_LABEL or "15m").strip()
    return _TF_ALIASES.get(raw.upper(), raw.lower())


def min_sl_atr_for(tf_label: str | None = None) -> float:
    tf = _norm_tf(tf_label)
    return float(MIN_SL_ATR_BY_TF.get(tf, MIN_SL_ATR))


def max_pending_bars_for(tf_label: str | None = None) -> int:
    if MAX_PENDING_BARS <= 0:
        return 0
    tf = _norm_tf(tf_label)
    return int(MAX_PENDING_BARS_BY_TF.get(tf, MAX_PENDING_BARS))


def card_cache_bars_for(tf_label: str | None = None) -> int:
    if CARD_CACHE_BARS <= 0:
        return 0
    tf = _norm_tf(tf_label)
    return int(CARD_CACHE_BARS_BY_TF.get(tf, CARD_CACHE_BARS))


def prompt_cache_window_growth_for(tf_label: str | None = None) -> int:
    if PROMPT_CACHE_WINDOW_GROWTH <= 0:
        return 0
    tf = _norm_tf(tf_label)
    return int(PROMPT_CACHE_WINDOW_GROWTH_BY_TF.get(tf, PROMPT_CACHE_WINDOW_GROWTH))
