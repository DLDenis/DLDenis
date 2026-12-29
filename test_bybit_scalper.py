"""Тесты логики bybit_scalper: индикаторы, сигналы, риск-менеджмент, бэктест.
Сеть не нужна — биржа заменена заглушкой, свечи синтетические."""

import os
import tempfile
from datetime import datetime, timezone

import pandas as pd

import bybit_scalper as m

T = 1700000000000  # стартовый ts, мс
STEP = 300000      # 5m в мс


def test_indicators():
    flat = pd.Series([1.0] * 50)
    assert (m.ema(flat, 9) == 1.0).all()
    up = pd.Series([float(i) for i in range(1, 60)])
    assert m.rsi(up).iloc[-1] > 99
    down = pd.Series([float(i) for i in range(60, 0, -1)])
    assert m.rsi(down).iloc[-1] < 1


def test_position_size():
    # риск 3$ при потере 6$/монету -> 0.5 монеты, не более 30% баланса (90$)
    assert abs(m.position_size(300.0, 100.0, 94.0) - 0.5) < 1e-9
    # расчётный размер упирается в ограничение 30% баланса -> 0.9 монеты
    assert abs(m.position_size(300.0, 100.0, 99.4) - 0.9) < 1e-9
    # после ограничения неонал ниже минимального -> сделки нет
    assert m.position_size(10.0, 100.0, 99.4) == 0.0


def test_detect_signal():
    prev = {"rsi": 49.0, "ema_fast": 95.0, "ema_slow": 100.0}
    cur = {"rsi": 51.0, "ema_fast": 110.0, "ema_slow": 100.0,
           "vol": 200.0, "vol_ma": 100.0,
           "trend_1h_up": True, "trend_1h_down": False}
    assert m.detect_signal(prev, cur) == "long"

    prev_short = {"rsi": 51.0}
    cur_short = {"rsi": 49.0, "ema_fast": 90.0, "ema_slow": 100.0,
                 "vol": 200.0, "vol_ma": 100.0,
                 "trend_1h_up": False, "trend_1h_down": True}
    assert m.detect_signal(prev_short, cur_short) == "short"

    # нет объёмного всплеска -> сигнала нет
    assert m.detect_signal(prev, dict(cur, vol=100.0)) is None
    # RSI не пересекал уровень 50 -> сигнала нет
    assert m.detect_signal({"rsi": 55.0}, cur) is None
    # старое условие (пересечение 30) больше не даёт сигнала
    assert m.detect_signal({"rsi": 29.0}, dict(cur, rsi=31.0)) is None
    # 1h-тренд против позиции -> сигнала нет
    assert m.detect_signal(prev, dict(cur, trend_1h_up=False)) is None
    assert m.detect_signal(prev_short, dict(cur_short, trend_1h_down=False)) is None
    # SHORT требует строгого ema_fast < ema_slow
    assert m.detect_signal(prev_short,
                           dict(cur_short, ema_fast=100.0)) is None


def make_engine(balance=300.0):
    clock = {"t": 1000000.0}
    st = m.State(balance=balance)
    return m.PaperEngine(st, now=lambda: clock["t"]), st, clock


def test_open_tp_close():
    eng, st, _ = make_engine()
    assert eng.open_if_signal("BTC/USDT", "long", 100.0)
    p = st.positions["BTC/USDT"]
    assert abs(p.qty - 0.9) < 1e-9
    eng.manage_price("BTC/USDT", p.tp)
    assert len(st.trades) == 1 and st.trades[0]["reason"] == "take-profit"
    expected = ((p.tp - p.entry) * p.qty - (p.entry + p.tp) * p.qty * m.FEE_RATE
                - m.SPREAD_PCT * p.entry * p.qty)
    assert expected > 0
    assert abs(st.balance - (300.0 + expected)) < 1e-9
    assert st.loss_streak == 0


def test_open_sl_close():
    eng, st, _ = make_engine()
    eng.open_if_signal("BTC/USDT", "long", 100.0)
    p = st.positions["BTC/USDT"]
    eng.manage_price("BTC/USDT", p.sl)
    expected = ((p.sl - p.entry) * p.qty - (p.entry + p.sl) * p.qty * m.FEE_RATE
                - m.SPREAD_PCT * p.entry * p.qty)
    assert expected < 0
    assert abs(st.balance - (300.0 + expected)) < 1e-9
    assert st.loss_streak == 1
    assert st.trades[0]["reason"] == "stop-loss"


def test_live_bar_processed_once():
    eng, st, _ = make_engine()
    prev = {"ts": T - STEP, "rsi": 49.0, "ema_fast": 95.0, "ema_slow": 100.0}
    cur = {"ts": T, "rsi": 51.0, "ema_fast": 110.0, "ema_slow": 100.0,
           "vol": 200.0, "vol_ma": 100.0,
           "trend_1h_up": True, "trend_1h_down": False}
    assert eng.process_live_bar("BTC/USDT", prev, cur, 100.0) is True
    assert len(st.positions) == 1
    # тот же бар на следующем цикле не обрабатывается
    assert eng.process_live_bar("BTC/USDT", prev, cur, 100.0) is False
    assert len(st.positions) == 1
    # после выхода по стопу старый сигнал не открывает позицию повторно
    p = st.positions["BTC/USDT"]
    eng.manage_price("BTC/USDT", p.sl)
    assert len(st.positions) == 0
    assert eng.process_live_bar("BTC/USDT", prev, cur, 100.0) is False
    assert len(st.positions) == 0


def test_loss_streak_cooldown():
    eng, st, clock = make_engine()
    for sym in ["A", "B", "C"]:
        assert eng.open_if_signal(sym, "long", 100.0)
        eng.manage_price(sym, st.positions[sym].sl)
    assert st.cooldown_until == clock["t"] + m.COOLDOWN_AFTER_STREAK
    assert st.loss_streak == 0
    # во время паузы вход запрещён
    assert eng.open_if_signal("D", "long", 100.0) is False
    clock["t"] += m.COOLDOWN_AFTER_STREAK + 1
    assert eng.open_if_signal("D", "long", 100.0) is True


def test_daily_stop():
    eng, st, clock = make_engine(balance=284.0)
    st.day = "2024-01-01"
    st.day_start_balance = 300.0
    clock["t"] = datetime(2024, 1, 1, 12, tzinfo=timezone.utc).timestamp()
    eng.daily_risk_check()
    assert st.halted_today is True          # потеряно 16$ >= 5% от 300$
    assert eng.open_if_signal("X", "long", 100.0) is False
    clock["t"] += 86400                     # следующий UTC-день
    eng.daily_risk_check()
    assert st.halted_today is False
    assert st.day_start_balance == 284.0


def test_max_positions():
    eng, st, _ = make_engine()
    for sym in ["A", "B", "C"]:
        assert eng.open_if_signal(sym, "long", 100.0)
    assert eng.open_if_signal("D", "long", 100.0) is False
    assert len(st.positions) == 3


def test_state_roundtrip():
    eng, st, _ = make_engine()
    eng.open_if_signal("BTC/USDT", "long", 100.0)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "state.json")
        st.save(path)
        loaded = m.State.load(path)
    p = loaded.positions["BTC/USDT"]
    assert isinstance(p, m.Position)
    assert p.entry == 100.0 and abs(p.qty - 0.9) < 1e-9
    assert loaded.balance == st.balance


def make_frame(third_bar_high, third_bar_low):
    rows = [
        # б0: RSI ниже 50, тренд вниз
        dict(ts=T, open=100, high=101, low=99, close=100, vol=100,
             ema_fast=90, ema_slow=100, rsi=40, vol_ma=100, trend_1h_up=True, trend_1h_down=False),
        # б1: RSI приближается к 50, пересечения ещё нет
        dict(ts=T + STEP, open=100, high=101, low=99, close=100, vol=100,
             ema_fast=95, ema_slow=100, rsi=45, vol_ma=100, trend_1h_up=True, trend_1h_down=False),
        # б2: RSI пересёк 50 вверх + тренд вверх + объём x2 -> сигнал LONG.
        # close намеренно 77: вход должен быть по OPEN следующей свечи, не по close.
        dict(ts=T + 2 * STEP, open=100, high=102, low=76, close=77, vol=200,
             ema_fast=110, ema_slow=100, rsi=55, vol_ma=100, trend_1h_up=True, trend_1h_down=False),
        # б3: вход по open=100 -> SL=99.4, TP=101.8
        dict(ts=T + 3 * STEP, open=100, high=third_bar_high, low=third_bar_low,
             close=101, vol=100, ema_fast=110, ema_slow=100, rsi=60, vol_ma=100, trend_1h_up=True, trend_1h_down=False),
        # б4: тихая свеча
        dict(ts=T + 4 * STEP, open=101, high=101.5, low=100.5, close=101, vol=100,
             ema_fast=110, ema_slow=100, rsi=60, vol_ma=100, trend_1h_up=True, trend_1h_down=False),
    ]
    return pd.DataFrame(rows)


def test_simulate_take_profit():
    # high задевает TP, low до SL не достаёт
    st = m.simulate({"BTC/USDT": make_frame(102, 99.5)})
    assert len(st.trades) == 1
    tr = st.trades[0]
    assert tr["reason"] == "take-profit"
    assert tr["entry"] == 100          # вход по open следующей свечи, не по close=77
    assert abs(tr["qty"] - 0.9) < 1e-9
    expected = ((tr["exit"] - tr["entry"]) * tr["qty"]
                - (tr["entry"] + tr["exit"]) * tr["qty"] * m.FEE_RATE
                - m.SPREAD_PCT * tr["entry"] * tr["qty"])
    assert abs(st.balance - (300.0 + expected)) < 1e-9


def test_simulate_sl_priority_inside_bar():
    # за одну свечу задеты и SL, и TP -> консервативно засчитываем SL
    st = m.simulate({"BTC/USDT": make_frame(105, 99)})
    assert len(st.trades) == 1
    assert st.trades[0]["reason"] == "stop-loss"
    assert st.loss_streak == 1


def test_simulate_1h_filter_blocks():
    # 1h-тренд против позиции запрещает все входы
    frame = make_frame(102, 99.5)
    frame["trend_1h_up"] = False
    st = m.simulate({"BTC/USDT": frame})
    assert len(st.trades) == 0


class FakeExchange:
    """Отдаёт не более limit свечей за запрос, как реальная биржа."""

    def __init__(self, bars):
        self.bars = bars
        self.calls = 0

    def fetch_ohlcv(self, symbol, timeframe, since=None, limit=1000):
        self.calls += 1
        out = [b for b in self.bars if since is None or b[0] >= since]
        return out[:limit]


def test_fetch_ohlcv_range_pagination():
    # 30 дней 5m-свечей = 8640 штук; за один запрос биржа дала бы лишь 1000 (~3.5 дня)
    bars = [[T + i * STEP, 100, 101, 99, 100, 10] for i in range(8640)]
    ex = FakeExchange(bars)
    raw = m.fetch_ohlcv_range(ex, "BTC/USDT", T)
    assert len(raw) == 8640
    assert raw[0][0] == T and raw[-1][0] == T + 8639 * STEP
    assert ex.calls == 9               # 8 страниц по 1000 + последняя неполная
    assert len({c[0] for c in raw}) == 8640  # без дублей


def test_call_with_retry_rate_limit():
    import ccxt
    calls = {"n": 0}

    def fn():
        calls["n"] += 1
        if calls["n"] < 3:
            raise ccxt.ExchangeError('bybit {"retCode":10006,"retMsg":"Too many visits"}')
        return 42

    assert m.call_with_retry(fn, sleep=lambda s: None) == 42
    assert calls["n"] == 3


def test_call_with_retry_other_error():
    import ccxt

    def fn():
        raise ccxt.ExchangeError("bad symbol")

    raised = False
    try:
        m.call_with_retry(fn, sleep=lambda s: None)
    except ccxt.ExchangeError:
        raised = True
    assert raised


def test_1h_trend_cache():
    class FakeOHLCV:
        def __init__(self):
            self.calls = 0

        def fetch_ohlcv(self, symbol, timeframe, since=None, limit=1000):
            self.calls += 1
            return [[1700000000000 + i * 3600000, 100 + i, 101 + i, 99 + i, 100 + i, 10]
                    for i in range(30)]

    m._1H_TREND_CACHE.clear()
    ex = FakeOHLCV()
    first = m.fetch_1h_trend(ex, "BTC/USDT:USDT")
    second = m.fetch_1h_trend(ex, "BTC/USDT:USDT")
    assert first == second and ex.calls == 1


def run_all():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL {t.__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} тестов пройдено")
    return failed


if __name__ == "__main__":
    raise SystemExit(run_all())
