"""
Bybit scalping bot - PAPER TRADING на фьючерсах USDT-perp (swap, вымышленные деньги).
Рыночные входы по taker 0.055% за сторону; в бэктесте закладываются комиссия
и буфер спреда. Funding каждые 8 часов и ликвидация не моделируются.

Стратегия: интрадей на 5m свечах.
  Вход LONG : EMA_fast > EMA_slow (5m)  +  1h-тренд вверх  +  RSI пересекает 50
              снизу вверх  +  объём выше среднего x1.3
  Вход SHORT: зеркально (1h-тренд вниз, RSI пересекает 50 сверху вниз)
  Выход     : фиксированный Take-Profit 1.8% / Stop-Loss 0.6% (R:R = 3:1).

Управление риском:
  - риск на сделку = 1% от текущего баланса
  - размер позиции считается от расстояния до стопа
  - максимум 3 открытые позиции, максимум 3 убыточные сделки подряд -> пауза
  - дневной лимит убытка 5% -> стоп до следующего дня

Live-цикл и бэктест используют один и тот же PaperEngine,
поэтому правила идентичны.

Запуск:
    pip install ccxt pandas
    python bybit_scalper.py --paper          # бумажная торговля, цикл
    python bybit_scalper.py --once           # одна итерация (тест)
    python bybit_scalper.py --backtest 30    # бэктест на 30 днях истории

Состояние хранится в paper_state.json (баланс, позиции, история сделок).
"""

import argparse
import json
import logging
import os
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone

import ccxt
import pandas as pd

# ============================ НАСТРОЙКИ ====================================

EXCHANGE_ID = "bybit"        # Bybit в ccxt (фьючерсы USDT-perp, swap)
TIMEFRAME = "5m"             # рабочий таймфрейм скальпинга
CANDLE_LIMIT = 200           # сколько свечей тянуть за раз в live-цикле
OHLCV_PAGE_LIMIT = 1000      # максимум свечей за один запрос к Bybit

TOP_SYMBOLS = [
    "BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT", "XRP/USDT:USDT", "DOGE/USDT:USDT",
    "ZEC/USDT:USDT", "UNI/USDT:USDT", "ADA/USDT:USDT", "LINK/USDT:USDT", "AVAX/USDT:USDT",
]

# Индикаторы
EMA_FAST = 9
EMA_SLOW = 21
RSI_PERIOD = 14
RSI_ENTRY_LEVEL = 50         # уровень пересечения RSI для входа
VOL_MULTIPLIER = 1.3

# Риск-менеджмент
START_BALANCE = 300.0          # стартовый баланс, USD
RISK_PER_TRADE = 0.01          # 1% баланса риска на сделку
STOP_LOSS_PCT = 0.006          # стоп 0.6%
TAKE_PROFIT_PCT = 0.018        # тейк 1.8%  (R:R = 3:1)
MAX_POSITIONS = 3
MAX_LOSS_STREAK = 3            # 3 убытка подряд -> пауза
COOLDOWN_AFTER_STREAK = 3600   # сек паузы после серии убытков
DAILY_MAX_LOSS_PCT = 0.05      # дневной стоп 5%
MIN_NOTIONAL = 6.0             # минимальный размер позиции в USDT
FEE_RATE = 0.00055             # taker фьючерсов на сторону (0.055%)
SPREAD_PCT = 0.0005            # fallback спреда round-trip, % от неонала позиции
SPREAD_BY_SYMBOL: dict = {}    # фактические спреды, загружаются при старте

CHECK_INTERVAL = 60            # период цикла, сек
RATE_LIMIT_MS = 1200           # минимальный интервал между запросами к Bybit
RETRY_ATTEMPTS = 4             # повторов запроса при 10006/сетевых ошибках
TREND_1H_CACHE_TTL = 300       # кэш 1h-тренда, сек (5 минут)

STATE_FILE = "paper_state.json"
LOG_FILE = "bybit_scalper.log"

# ============================ ЛОГИРОВАНИЕ ==================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler(LOG_FILE, encoding="utf-8"),
              logging.StreamHandler()],
)
log = logging.getLogger("bybit_scalper")

# ============================ СТРУКТУРЫ ====================================

@dataclass
class Position:
    symbol: str
    side: str          # "long" | "short"
    entry: float
    qty: float
    sl: float
    tp: float
    opened_at: str

@dataclass
class State:
    balance: float = START_BALANCE
    positions: dict = field(default_factory=dict)   # symbol -> Position
    trades: list = field(default_factory=list)
    loss_streak: int = 0
    cooldown_until: float = 0.0
    day: str = ""
    day_start_balance: float = START_BALANCE
    halted_today: bool = False
    handled_bars: dict = field(default_factory=dict)  # symbol -> ts обработанной свечи

    def save(self, path: str = STATE_FILE):
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2, ensure_ascii=False)
        os.replace(tmp, path)   # атомарно, чтобы краш не испортил состояние

    @classmethod
    def load(cls, path: str = STATE_FILE):
        try:
            with open(path, encoding="utf-8") as f:
                d = json.load(f)
            st = cls()
            st.balance = d["balance"]
            st.positions = {s: Position(**p) for s, p in d["positions"].items()}
            st.trades = d["trades"]
            st.loss_streak = d.get("loss_streak", 0)
            st.cooldown_until = d.get("cooldown_until", 0)
            st.day = d.get("day", "")
            st.day_start_balance = d.get("day_start_balance", START_BALANCE)
            st.halted_today = d.get("halted_today", False)
            st.handled_bars = d.get("handled_bars", {})
            return st
        except (FileNotFoundError, json.JSONDecodeError, KeyError, TypeError):
            return cls()

# ============================ ИНДИКАТОРЫ ===================================

def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()

def rsi(close: pd.Series, n: int = RSI_PERIOD) -> pd.Series:
    delta = close.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    down = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / down.replace(0, 1e-10)
    return 100 - 100 / (1 + rs)

def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df["ema_fast"] = ema(df["close"], EMA_FAST)
    df["ema_slow"] = ema(df["close"], EMA_SLOW)
    df["rsi"] = rsi(df["close"])
    df["vol_ma"] = df["vol"].rolling(20).mean()
    return df

def add_1h_trend(df: pd.DataFrame) -> pd.DataFrame:
    """Колонки trend_1h_up/down: направление EMA9/EMA21 на 1h по последней
    ЗАКРЫТОЙ часовой свече (для каждой 5m-свечи, без lookahead)."""
    dt = pd.to_datetime(df["ts"], unit="ms")
    df1 = df.set_index(dt).resample("1h").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "vol": "sum"}).dropna()
    if len(df1) < EMA_SLOW + 1:
        df["trend_1h_up"] = False
        df["trend_1h_down"] = False
        return df
    df1["e9"] = ema(df1["close"], EMA_FAST)
    df1["e21"] = ema(df1["close"], EMA_SLOW)
    hour_ms = (df1.index - pd.Timestamp("1970-01-01")) // pd.Timedelta(milliseconds=1)
    s9 = pd.Series(df1["e9"].values, index=hour_ms)
    s21 = pd.Series(df1["e21"].values, index=hour_ms)
    closed_hour = (df["ts"] // 3600000) * 3600000 - 3600000
    df["e9_1h"] = closed_hour.map(s9)
    df["e21_1h"] = closed_hour.map(s21)
    df["trend_1h_up"] = df["e9_1h"] > df["e21_1h"]
    df["trend_1h_down"] = df["e9_1h"] < df["e21_1h"]
    return df

# ============================ БИРЖА ========================================

def is_rate_limit_error(e: Exception) -> bool:
    msg = str(e)
    return (isinstance(e, ccxt.RateLimitExceeded) or "10006" in msg
            or "too many visits" in msg.lower() or "rate limit" in msg.lower())

def call_with_retry(fn, attempts: int = RETRY_ATTEMPTS, sleep=None):
    """Вызов с повторами и экспоненциальной паузой при 10006 и сетевых ошибках."""
    sleep = sleep or time.sleep
    for attempt in range(attempts):
        try:
            return fn()
        except (ccxt.NetworkError, ccxt.RequestTimeout, ccxt.ExchangeError,
                ccxt.RateLimitExceeded) as e:
            retryable = (isinstance(e, (ccxt.NetworkError, ccxt.RequestTimeout))
                         or is_rate_limit_error(e))
            if not retryable or attempt == attempts - 1:
                raise
            delay = 2 ** attempt
            log.warning(f"Запрос не удался ({e}); повтор {attempt + 2}/{attempts} через {delay}с")
            sleep(delay)

def make_exchange() -> ccxt.Exchange:
    ex = getattr(ccxt, EXCHANGE_ID)({
        "enableRateLimit": True,
        "rateLimit": RATE_LIMIT_MS,
        "timeout": 30000,
        "options": {"defaultType": "swap"},
    })
    # загрузка рынков с повторными попытками (сеть бывает нестабильна)
    for attempt in range(3):
        try:
            ex.load_markets()
            if "BTC/USDT:USDT" in ex.markets:
                break
            log.warning(f"Рынки загрузились без спота "
                        f"({len(ex.markets)} шт.), попытка {attempt + 2}/3...")
        except (ccxt.RequestTimeout, ccxt.NetworkError) as e:
            log.warning(f"load_markets попытка {attempt + 1}/3 не удалась: {e}")
            if attempt == 2:
                raise
        time.sleep(5)
    if "BTC/USDT:USDT" not in ex.markets:
        # диагностика: сырой список символов с биржи
        try:
            resp = ex.public_get_v5_market_instruments_info({"category": "linear", "limit": 10})
            items = (resp.get("result") or {}).get("list") or []
            log.warning(f"Диагностика: Bybit вернул {len(items)} инструментов "
                        f"в пробном запросе; первый: {items[0] if items else 'пусто'}")
        except Exception as e:
            log.warning(f"Диагностика: прямой запрос символов не удался: {e}")
    log.info(f"Загружено рынков: {len(ex.markets)}")
    return ex

def resolve_symbols(ex) -> list[str]:
    """Оставляем только символы, которые реально есть на бирже."""
    ok = [s for s in TOP_SYMBOLS if s in ex.markets]
    if not ok:
        raise RuntimeError(
            f"Ни один из {TOP_SYMBOLS} не найден. Загружено рынков: "
            f"{len(ex.markets)}. Проверьте соединение с Bybit.")
    skipped = [s for s in TOP_SYMBOLS if s not in ex.markets]
    if skipped:
        log.warning(f"Пропущены (нет на бирже): {skipped}")
    return ok

_1H_TREND_CACHE: dict = {}   # symbol -> (timestamp, up, down)


def fetch_1h_trend(ex, symbol: str):
    """(up, down) по последней ЗАКРЫТОЙ 1h-свече; кэш на TREND_1H_CACHE_TTL сек."""
    now = time.time()
    cached = _1H_TREND_CACHE.get(symbol)
    if cached and now - cached[0] < TREND_1H_CACHE_TTL:
        return cached[1], cached[2]
    try:
        raw = call_with_retry(lambda: ex.fetch_ohlcv(symbol, "1h", limit=50))
        if len(raw) < EMA_SLOW + 2:
            return None
        df1 = pd.DataFrame(raw, columns=["ts", "open", "high", "low", "close", "vol"])
        df1["ema_fast"] = ema(df1["close"], EMA_FAST)
        df1["ema_slow"] = ema(df1["close"], EMA_SLOW)
        c = df1.iloc[-2]
        result = (bool(c["ema_fast"] > c["ema_slow"]),
                  bool(c["ema_fast"] < c["ema_slow"]))
        _1H_TREND_CACHE[symbol] = (now, *result)
        return result
    except Exception as e:
        log.warning(f"{symbol}: не удалось получить 1h-свечи: {e}")
        if cached:
            return cached[1], cached[2]
        return None

def fetch_spreads(ex, symbols: list[str]):
    """Фактические спреды (ask-bid)/mid по монетам при старте; на ошибку — fallback."""
    for symbol in symbols:
        try:
            t = call_with_retry(lambda: ex.fetch_ticker(symbol))
            bid, ask = t.get("bid"), t.get("ask")
            if not bid or not ask:
                ob = call_with_retry(lambda: ex.fetch_order_book(symbol, limit=1))
                bid, ask = ob["bids"][0][0], ob["asks"][0][0]
            SPREAD_BY_SYMBOL[symbol] = (ask - bid) / ((ask + bid) / 2)
        except Exception as e:
            log.warning(f"{symbol}: спред недоступен ({e}), используется {SPREAD_PCT}")
            SPREAD_BY_SYMBOL[symbol] = SPREAD_PCT


def fetch_ohlcv_df(ex, symbol: str) -> pd.DataFrame | None:
    """Свечи -> DataFrame с индикаторами и 1h-трендом. None при ошибке."""
    try:
        raw = call_with_retry(lambda: ex.fetch_ohlcv(symbol, TIMEFRAME, limit=CANDLE_LIMIT))
        df = pd.DataFrame(raw, columns=["ts", "open", "high", "low", "close", "vol"])
        df = add_indicators(df)
    except Exception as e:
        log.warning(f"{symbol}: не удалось получить свечи: {e}")
        return None
    trend = fetch_1h_trend(ex, symbol)
    if trend is None:
        return None
    df["trend_1h_up"] = trend[0]
    df["trend_1h_down"] = trend[1]
    return df

def fetch_ohlcv_range(ex, symbol: str, since_ms: int) -> list:
    """ВСЕ свечи с since_ms до сейчас, постранично.

    Bybit отдаёт максимум 1000 свечей за запрос, поэтому без пагинации
    'бэктест на 30 дней' фактически охватывает ~3.5 дня (1000 x 5 минут).
    """
    by_ts = {}
    prev_last = -1
    while True:
        batch = call_with_retry(lambda: ex.fetch_ohlcv(symbol, TIMEFRAME, since=since_ms, limit=OHLCV_PAGE_LIMIT))
        if not batch:
            break
        for candle in batch:
            by_ts[candle[0]] = candle
        last_ts = batch[-1][0]
        if len(batch) < OHLCV_PAGE_LIMIT or last_ts <= prev_last:
            break
        prev_last = last_ts
        since_ms = last_ts + 1
    return [by_ts[ts] for ts in sorted(by_ts)]

def last_price(ex, symbol: str) -> float | None:
    try:
        return call_with_retry(lambda: ex.fetch_ticker(symbol))["last"]
    except Exception as e:
        log.warning(f"{symbol}: нет цены: {e}")
        return None

# ============================ СИГНАЛЫ ======================================

def detect_signal(prev, cur) -> str | None:
    """Сигнал по двум ЗАКРЫТЫМ свечам: prev — N-1, cur — N.

    5m-тренд + 1h-тренд в ту же сторону + пересечение RSI_ENTRY_LEVEL
    в сторону тренда + объём x1.3. Подходят pandas.Series и dict.
    """
    vol_ok = cur["vol"] > VOL_MULTIPLIER * cur["vol_ma"]
    rsi_cross_up = prev["rsi"] < RSI_ENTRY_LEVEL <= cur["rsi"]
    rsi_cross_down = prev["rsi"] > RSI_ENTRY_LEVEL >= cur["rsi"]

    if (cur["ema_fast"] > cur["ema_slow"] and cur["trend_1h_up"]
            and rsi_cross_up and vol_ok):
        return "long"
    if (cur["ema_fast"] < cur["ema_slow"] and cur["trend_1h_down"]
            and rsi_cross_down and vol_ok):
        return "short"
    return None

# ============================ РАЗМЕР ПОЗИЦИИ ===============================

def position_size(balance: float, entry: float, sl: float) -> float:
    """Сколько монет купить, чтобы при срабатывании стопа потерять 1% баланса."""
    risk_usd = balance * RISK_PER_TRADE
    per_unit_loss = abs(entry - sl)
    if per_unit_loss <= 0:
        return 0.0
    qty = risk_usd / per_unit_loss
    # неонал позиции не больше 30% баланса (плечо ~3.3x)
    qty = min(qty, balance * 0.30 / entry)
    if qty * entry < MIN_NOTIONAL:
        return 0.0
    return round(qty, 6)

# ============================ PAPER-ДВИЖОК =================================

class PaperEngine:
    """Вся логика бумажной торговли в одном месте.

    Время инжектируется: time.time в live-цикле, timestamp свечи в бэктесте.
    """

    def __init__(self, state: State, now):
        self.st = state
        self.now = now  # callable -> float (unix sec)

    # --- риск ---

    def daily_risk_check(self):
        st = self.st
        today = datetime.fromtimestamp(self.now(), timezone.utc).strftime("%Y-%m-%d")
        if st.day != today:
            st.day = today
            st.day_start_balance = st.balance
            st.halted_today = False
        if not st.halted_today:
            loss = st.day_start_balance - st.balance
            if loss >= st.day_start_balance * DAILY_MAX_LOSS_PCT:
                st.halted_today = True
                log.warning("Дневной лимит убытка 5%: торговля остановлена до завтра")

    def cooling_down(self) -> bool:
        return self.now() < self.st.cooldown_until

    # --- позиции ---

    def open_position(self, symbol: str, side: str, price: float) -> bool:
        st = self.st
        if side == "long":
            sl = price * (1 - STOP_LOSS_PCT)
            tp = price * (1 + TAKE_PROFIT_PCT)
        else:
            sl = price * (1 + STOP_LOSS_PCT)
            tp = price * (1 - TAKE_PROFIT_PCT)
        qty = position_size(st.balance, price, sl)
        if qty <= 0:
            return False
        pos = Position(symbol, side, price, qty, sl, tp,
                       datetime.fromtimestamp(self.now(), timezone.utc).isoformat())
        st.positions[symbol] = pos
        margin = qty * price
        log.info(f"OPEN {symbol} {side.upper()} @ {price:.5g} | qty={qty} "
                 f"| margin=${margin:.2f} | SL={sl:.5g} TP={tp:.5g}")
        return True

    def open_if_signal(self, symbol: str, side: str, price: float) -> bool:
        """Вход с проверками риск-лимитов. Возвращает True, если позиция открыта."""
        st = self.st
        if st.halted_today or self.cooling_down():
            return False
        if symbol in st.positions or len(st.positions) >= MAX_POSITIONS:
            return False
        return self.open_position(symbol, side, price)

    def close_position(self, symbol: str, exit_price: float, reason: str):
        st = self.st
        p = st.positions.pop(symbol, None)
        if p is None:
            return
        direction = 1 if p.side == "long" else -1
        pnl = (exit_price - p.entry) * direction * p.qty
        pnl -= (p.entry + exit_price) * p.qty * FEE_RATE
        pnl -= SPREAD_BY_SYMBOL.get(symbol, SPREAD_PCT) * p.entry * p.qty
        st.balance += pnl
        st.trades.append({
            "symbol": symbol, "side": p.side, "entry": p.entry,
            "exit": exit_price, "qty": p.qty, "pnl": round(pnl, 4),
            "reason": reason,
            "closed_at": datetime.fromtimestamp(self.now(), timezone.utc).isoformat(),
        })
        st.loss_streak = st.loss_streak + 1 if pnl < 0 else 0
        if st.loss_streak >= MAX_LOSS_STREAK:
            st.cooldown_until = self.now() + COOLDOWN_AFTER_STREAK
            st.loss_streak = 0
            log.warning("Серия убытков: пауза на 1 час")
        emoji = "🟢" if pnl >= 0 else "🔴"
        log.info(f"{emoji} CLOSE {symbol} {p.side.upper()} @ {exit_price:.5g} "
                 f"| PnL={pnl:+.2f}$ | reason={reason} | balance={st.balance:.2f}$")

    def manage_price(self, symbol: str, price: float):
        """Live: проверка SL/TP по текущей цене (тик)."""
        p = self.st.positions.get(symbol)
        if p is None:
            return
        if p.side == "long":
            if price <= p.sl:
                self.close_position(symbol, price, "stop-loss")
            elif price >= p.tp:
                self.close_position(symbol, price, "take-profit")
        else:
            if price >= p.sl:
                self.close_position(symbol, price, "stop-loss")
            elif price <= p.tp:
                self.close_position(symbol, price, "take-profit")

    def manage_bar(self, symbol: str, high: float, low: float):
        """Бэктест: SL/TP внутри свечи по high/low.

        Если за одну свечу задеты оба уровня — консервативно засчитываем Stop-Loss.
        """
        p = self.st.positions.get(symbol)
        if p is None:
            return
        if p.side == "long":
            if low <= p.sl:
                self.close_position(symbol, p.sl, "stop-loss")
            elif high >= p.tp:
                self.close_position(symbol, p.tp, "take-profit")
        else:
            if high >= p.sl:
                self.close_position(symbol, p.sl, "stop-loss")
            elif low <= p.tp:
                self.close_position(symbol, p.tp, "take-profit")

    # --- live: обработка закрытой свечи ---

    def process_live_bar(self, symbol: str, prev, cur, price: float) -> bool:
        """Каждая закрытая свеча обрабатывается ровно ОДИН раз.

        Иначе на каждом цикле (60 сек) один и тот же сигнал мог бы открыть
        позицию повторно — в том числе сразу после выхода по TP/SL.
        """
        st = self.st
        bar_ts = int(cur["ts"])
        if st.handled_bars.get(symbol) == bar_ts:
            return False
        side = detect_signal(prev, cur)
        if side is None or symbol in st.positions:
            st.handled_bars[symbol] = bar_ts
            return True
        if self.open_if_signal(symbol, side, price):
            st.handled_bars[symbol] = bar_ts
            return True
        return False   # лимиты не позволили войти -> бар не помечаем, повторим в следующем цикле

# ============================ LIVE-ЦИКЛ ====================================

def scan_and_trade(ex, engine: PaperEngine, symbols: list[str]):
    for symbol in symbols:
        if engine.st.halted_today or engine.cooling_down():
            return
        df = fetch_ohlcv_df(ex, symbol)
        if df is None or len(df) < EMA_SLOW + 5:
            continue
        price = float(df["close"].iloc[-1])
        engine.process_live_bar(symbol, df.iloc[-3], df.iloc[-2], price)
        time.sleep(ex.rateLimit / 1000)

def run(once: bool = False):
    ex = make_exchange()
    symbols = resolve_symbols(ex)
    fetch_spreads(ex, symbols)
    st = State.load()
    engine = PaperEngine(st, now=time.time)
    log.info(f"Старт. Баланс: {st.balance:.2f}$ | позиций: {len(st.positions)}")
    while True:
        try:
            engine.daily_risk_check()
            for symbol in list(st.positions):
                price = last_price(ex, symbol)
                if price is not None:
                    engine.manage_price(symbol, price)
            if not st.halted_today and not engine.cooling_down():
                scan_and_trade(ex, engine, symbols)
            st.save()
            if once:
                log.info("✅ --once: выход")
                break
            time.sleep(CHECK_INTERVAL)
        except KeyboardInterrupt:
            log.info("⏹ Остановка"); st.save(); break
        except Exception as e:
            log.error(f"Ошибка в цикле: {e}"); time.sleep(CHECK_INTERVAL)

# ============================ БЭКТЕСТ ======================================

def simulate(frames: dict, state: State | None = None) -> State:
    """Прокатывает исторические свечи через PaperEngine — те же правила, что в live.

    frames: symbol -> DataFrame с колонками
            ts, open, high, low, close, vol, ema_fast, ema_slow, rsi, vol_ma,
            trend_1h_up, trend_1h_down.
    Сигнал на закрытии свечи N -> вход по открытию свечи N+1 (в live вход
    происходит по текущей цене сразу после закрытия сигнальной свечи).
    """
    st = state or State()
    clock = {"t": 0.0}
    engine = PaperEngine(st, now=lambda: clock["t"])

    data = {symbol: df.to_dict("records") for symbol, df in frames.items()}
    events = [(int(row["ts"]), symbol, i)
              for symbol, rows in data.items() for i, row in enumerate(rows)]
    events.sort(key=lambda e: e[0])

    last_row = {}   # symbol -> предыдущая свеча
    pending = {}    # symbol -> side: вход на открытии следующей свечи
    for ts, symbol, i in events:
        clock["t"] = ts / 1000
        engine.daily_risk_check()
        row = data[symbol][i]

        side = pending.pop(symbol, None)
        if side is not None:
            engine.open_if_signal(symbol, side, row["open"])
        engine.manage_bar(symbol, row["high"], row["low"])

        prev = last_row.get(symbol)
        if prev is not None and symbol not in st.positions and symbol not in pending:
            side = detect_signal(prev, row)
            if side is not None:
                pending[symbol] = side
        last_row[symbol] = row
    return st

def backtest(days: int = 30):
    """Честный прогон стратегии по истории: те же правила, что и в live."""
    ex = make_exchange()
    symbols = resolve_symbols(ex)
    fetch_spreads(ex, symbols)
    since_ms = ex.milliseconds() - days * 86400 * 1000
    frames = {}
    for symbol in symbols:
        try:
            raw = fetch_ohlcv_range(ex, symbol, since_ms)
        except Exception as e:
            log.warning(f"{symbol}: {e}"); continue
        if len(raw) < EMA_SLOW + 5:
            log.warning(f"{symbol}: недостаточно данных ({len(raw)} свечей)")
            continue
        df = pd.DataFrame(raw, columns=["ts", "open", "high", "low", "close", "vol"])
        frames[symbol] = add_1h_trend(add_indicators(df))
        log.info(f"{symbol}: загружено свечей {len(df)}")

    st = simulate(frames)
    total = len(st.trades)
    wins = sum(1 for t in st.trades if t["pnl"] >= 0)
    pnl = st.balance - START_BALANCE
    wr = wins / total if total else 0.0
    log.info(f"БЭКТЕСТ {days} дн., монет: {len(frames)} | сделок: {total} | "
             f"PnL={pnl:+.2f}$ | баланс={st.balance:.2f}$ | "
             f"winrate={wr:.0%} (wins={wins}, losses={total - wins})")
    log.info("Ориентир: безубыточный winrate при R:R 3:1 ≈ 25% (с комиссией чуть выше).")

# ============================ CLI ==========================================

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Bybit paper-trading scalper")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--paper", action="store_true",
                   help="бумажная торговля, цикл (режим по умолчанию)")
    g.add_argument("--once", action="store_true", help="одна итерация")
    g.add_argument("--backtest", type=int, metavar="DAYS",
                   help="бэктест за N дней")
    args = ap.parse_args()
    if args.backtest:
        backtest(args.backtest)
    else:
        run(once=args.once)
