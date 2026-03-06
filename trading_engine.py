#!/usr/bin/env python3
"""
LIVE CRYPTO TRADING SIMULATOR
- Escaneo 50 criptomonedas
- 3 timeframes: 3m (entrada), 5m (confirmación), 4h (tendencia)
- Múltiples exchanges con fallback
- Módulos externos: REC‑MO, BP Delta Edge, Scalp Detector, Scalp Validator, Trailing Stop avanzado
- Consola ASCII en vivo
- Persistencia de estado
- Log de trades
- GitHub Action ready
"""

import os
import sys
import json
import time
import math
import ccxt
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field, asdict
from enum import Enum

# -------------------------------------------------------------------
# CONFIGURACIÓN
# -------------------------------------------------------------------
SYMBOLS = [
    "BTC", "ETH", "SOL", "BNB", "XRP", "ADA", "DOGE", "AVAX", "LINK", "MATIC",
    "DOT", "TRX", "LTC", "BCH", "APT", "ARB", "OP", "NEAR", "ATOM", "FIL",
    "SUI", "RNDR", "INJ", "STX", "GRT", "ALGO", "EGLD", "AAVE", "FTM", "KAS",
    "PEPE", "SHIB", "SEI", "TIA", "PYTH", "JTO", "BLUR", "IMX", "RUNE", "DYDX",
    "COMP", "SNX", "MKR", "UNI", "CRV", "GMX", "LDO", "ENS", "WLD", "BONK"
]
TF_ENTRY = "3m"
TF_CONF = "5m"
TF_TREND = "4h"

CAPITAL_INICIAL = 1000.0
RIESGO_POR_TRADE = 0.01          # 1%
TP_DINAMICO = 0.005               # 0.5% (se puede usar como take profit fijo o como base)
SL_INICIAL = 0.003                 # 0.3%

EXCHANGES = [
    ccxt.kucoin(),
    ccxt.kraken(),
    ccxt.binance(),
    ccxt.bybit()
]
# CoinGecko solo para precio (no da klines)
COINGECKO = ccxt.coingecko()

CACHE_TTL = 30                     # segundos para cache de velas
LOOP_INTERVAL = 60                  # segundos

# -------------------------------------------------------------------
# MÓDULOS EXTERNOS (placeholders – el usuario debe reemplazar con los reales)
# -------------------------------------------------------------------
def REC_MO(data_3m: pd.DataFrame) -> float:
    """Retorna un score entre -1 y 1 (positivo = largos, negativo = cortos)"""
    # Placeholder: usar RSI como ejemplo
    close = data_3m['close'].values
    if len(close) < 14:
        return 0.0
    delta = np.diff(close)
    gain = np.where(delta > 0, delta, 0).mean()
    loss = -np.where(delta < 0, delta, 0).mean()
    if loss == 0:
        return 1.0
    rs = gain / loss
    rsi = 100 - 100 / (1 + rs)
    return (rsi - 50) / 50.0

def BP_Delta_Edge(data_3m: pd.DataFrame) -> float:
    """Retorna fuerza de la señal (0..1)"""
    # Placeholder: usar pendiente de EMA
    close = data_3m['close'].values
    if len(close) < 20:
        return 0.0
    ema = pd.Series(close).ewm(span=20).mean().values
    slope = (ema[-1] - ema[-5]) / ema[-5] if len(ema) >= 5 else 0
    return abs(slope) * 100  # normalizado

def Scalp_Detector(data_3m: pd.DataFrame) -> bool:
    """True si detecta oportunidad de scalping"""
    # Placeholder: mirar volumen y spread
    return True

def Scalp_Validator(data_3m: pd.DataFrame) -> bool:
    """True si valida la señal de scalp"""
    # Placeholder: checkear condiciones adicionales
    return True

# -------------------------------------------------------------------
# TRAILING STOP AVANZADO (proporcionado por el usuario)
# -------------------------------------------------------------------
class Direction(Enum):
    LONG = 1
    SHORT = -1

@dataclass
class Trade:
    id: int
    symbol: str
    direction: Direction
    entry_time: datetime
    entry_price: float
    size: float
    stop_loss: float
    risk_points: float

    highest_price: float = field(init=False)
    lowest_price: float = field(init=False)
    trailing_active: bool = False
    exit_time: Optional[datetime] = None
    exit_price: Optional[float] = None

    def __post_init__(self):
        self.highest_price = self.entry_price
        self.lowest_price = self.entry_price

    @property
    def is_closed(self) -> bool:
        return self.exit_time is not None

    @property
    def pnl(self) -> float:
        if not self.is_closed:
            return 0.0
        if self.direction == Direction.LONG:
            return (self.exit_price - self.entry_price) * self.size
        else:
            return (self.entry_price - self.exit_price) * self.size

    @property
    def R(self) -> Optional[float]:
        if not self.is_closed:
            return None
        if self.direction == Direction.LONG:
            return (self.exit_price - self.entry_price) / self.risk_points
        else:
            return (self.entry_price - self.exit_price) / self.risk_points

    @property
    def risk_amount(self) -> float:
        return self.size * self.risk_points

    def to_dict(self) -> dict:
        d = asdict(self)
        d['direction'] = self.direction.value
        d['entry_time'] = self.entry_time.isoformat()
        if self.exit_time:
            d['exit_time'] = self.exit_time.isoformat()
        return d

    @classmethod
    def from_dict(cls, data: dict) -> 'Trade':
        data['direction'] = Direction(data['direction'])
        data['entry_time'] = datetime.fromisoformat(data['entry_time'])
        if data.get('exit_time'):
            data['exit_time'] = datetime.fromisoformat(data['exit_time'])
        trade = cls(**data)
        trade.__post_init__()
        return trade

class ValidatedTrailingEngine:
    def __init__(self, config: Dict):
        self.initial_capital = config["initial_capital"]
        self.cash = self.initial_capital
        self.risk_per_trade = config["risk_per_trade"]
        self.max_total_risk = config.get("max_total_risk", 0.05)
        self.sl_atr_mult = config["sl_atr_mult"]
        self.trailing_mult = config["trailing_distance_mult"]
        self.trailing_activation_R = config.get("trailing_activation_R", 1.0)

        self.open_trades: List[Trade] = []
        self.closed_trades: List[Trade] = []
        self.next_id = 0
        self.equity_curve = []

    def _total_open_risk(self) -> float:
        return sum(t.risk_amount for t in self.open_trades)

    def open_trade(self, symbol: str, timestamp: datetime, entry_price: float,
                   direction: Direction, atr: float) -> Optional[int]:
        if atr is None or np.isnan(atr) or atr <= 0:
            return None

        if direction == Direction.LONG:
            stop = entry_price - self.sl_atr_mult * atr
            risk_points = entry_price - stop
        else:
            stop = entry_price + self.sl_atr_mult * atr
            risk_points = stop - entry_price

        if risk_points <= 0:
            return None

        risk_amount = self.cash * self.risk_per_trade
        if self._total_open_risk() + risk_amount > self.cash * self.max_total_risk:
            return None

        size = risk_amount / risk_points

        trade = Trade(
            id=self.next_id,
            symbol=symbol,
            direction=direction,
            entry_time=timestamp,
            entry_price=entry_price,
            size=size,
            stop_loss=stop,
            risk_points=risk_points
        )
        self.open_trades.append(trade)
        self.next_id += 1
        return trade.id

    def update_bar(self, symbol: str, timestamp: datetime, high: float, low: float,
                   close: float, atr: float):
        to_close = []
        for trade in self.open_trades:
            if trade.symbol != symbol:
                continue

            if trade.direction == Direction.LONG:
                trade.highest_price = max(trade.highest_price, high)

                if not trade.trailing_active:
                    if high >= trade.entry_price + self.trailing_activation_R * trade.risk_points:
                        trade.trailing_active = True

                if trade.trailing_active:
                    new_stop = trade.highest_price - self.trailing_mult * atr
                    trade.stop_loss = max(trade.stop_loss, new_stop)

                if low <= trade.stop_loss:
                    self._close_trade(trade, timestamp, trade.stop_loss)
                    to_close.append(trade)

            else:  # SHORT
                trade.lowest_price = min(trade.lowest_price, low)

                if not trade.trailing_active:
                    if low <= trade.entry_price - self.trailing_activation_R * trade.risk_points:
                        trade.trailing_active = True

                if trade.trailing_active:
                    new_stop = trade.lowest_price + self.trailing_mult * atr
                    trade.stop_loss = min(trade.stop_loss, new_stop)

                if high >= trade.stop_loss:
                    self._close_trade(trade, timestamp, trade.stop_loss)
                    to_close.append(trade)

        for t in to_close:
            self.open_trades.remove(t)

        # Equity curve
        unrealized = 0.0
        for t in self.open_trades:
            if t.direction == Direction.LONG:
                unrealized += (close - t.entry_price) * t.size
            else:
                unrealized += (t.entry_price - close) * t.size
        equity = self.cash + unrealized
        self.equity_curve.append((timestamp, equity))

    def _close_trade(self, trade: Trade, timestamp: datetime, exit_price: float):
        if trade.direction == Direction.LONG:
            pnl = (exit_price - trade.entry_price) * trade.size
        else:
            pnl = (trade.entry_price - exit_price) * trade.size
        self.cash += pnl
        trade.exit_time = timestamp
        trade.exit_price = exit_price
        self.closed_trades.append(trade)

    def to_dict(self) -> dict:
        return {
            'initial_capital': self.initial_capital,
            'cash': self.cash,
            'risk_per_trade': self.risk_per_trade,
            'max_total_risk': self.max_total_risk,
            'sl_atr_mult': self.sl_atr_mult,
            'trailing_mult': self.trailing_mult,
            'trailing_activation_R': self.trailing_activation_R,
            'next_id': self.next_id,
            'open_trades': [t.to_dict() for t in self.open_trades],
            'closed_trades': [t.to_dict() for t in self.closed_trades],
            'equity_curve': [(t.isoformat(), v) for t, v in self.equity_curve]
        }

    @classmethod
    def from_dict(cls, data: dict) -> 'ValidatedTrailingEngine':
        engine = cls({
            'initial_capital': data['initial_capital'],
            'risk_per_trade': data['risk_per_trade'],
            'max_total_risk': data['max_total_risk'],
            'sl_atr_mult': data['sl_atr_mult'],
            'trailing_distance_mult': data['trailing_mult'],
            'trailing_activation_R': data['trailing_activation_R']
        })
        engine.cash = data['cash']
        engine.next_id = data['next_id']
        engine.open_trades = [Trade.from_dict(t) for t in data['open_trades']]
        engine.closed_trades = [Trade.from_dict(t) for t in data['closed_trades']]
        engine.equity_curve = [(datetime.fromisoformat(t), v) for t, v in data['equity_curve']]
        return engine

# -------------------------------------------------------------------
# OBTENCIÓN DE DATOS CON FALLBACK
# -------------------------------------------------------------------
def fetch_ohlcv(symbol: str, timeframe: str, limit: int = 200) -> Optional[pd.DataFrame]:
    """Intenta obtener velas de los exchanges en orden, retorna DataFrame o None"""
    symbol_usdt = f"{symbol}/USDT"
    for exchange in EXCHANGES:
        try:
            # ccxt requiere el símbolo en formato del exchange
            # algunos usan '/' otros no; lo normalizamos
            exchange.load_markets()
            if symbol_usdt in exchange.markets:
                ohlcv = exchange.fetch_ohlcv(symbol_usdt, timeframe, limit=limit)
            else:
                # intentar sin slash
                alt = f"{symbol}USDT"
                if alt in exchange.markets:
                    ohlcv = exchange.fetch_ohlcv(alt, timeframe, limit=limit)
                else:
                    continue
            if ohlcv and len(ohlcv) > 20:
                df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
                df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
                return df
        except Exception as e:
            print(f"Error con {exchange.id} para {symbol}: {e}")
            continue
    # Fallback a CoinGecko solo para precio (no klines)
    # Para este simulador, si no hay datos, devolvemos None
    return None

def get_current_price(symbol: str) -> Optional[float]:
    """Obtiene solo el precio actual de cualquier exchange o CoinGecko"""
    symbol_usdt = f"{symbol}/USDT"
    for exchange in EXCHANGES + [COINGECKO]:
        try:
            if exchange.id == 'coingecko':
                ticker = exchange.fetch_ticker(f"{symbol}/usd")
                return ticker['last']
            else:
                exchange.load_markets()
                if symbol_usdt in exchange.markets:
                    ticker = exchange.fetch_ticker(symbol_usdt)
                    return ticker['last']
        except:
            continue
    return None

# -------------------------------------------------------------------
# INDICADORES
# -------------------------------------------------------------------
def compute_macd(df: pd.DataFrame, fast=12, slow=26, signal=9) -> Tuple[float, float, float]:
    """Retorna (macd_line, signal_line, histogram) para la última vela"""
    exp1 = df['close'].ewm(span=fast, adjust=False).mean()
    exp2 = df['close'].ewm(span=slow, adjust=False).mean()
    macd = exp1 - exp2
    signal_line = macd.ewm(span=signal, adjust=False).mean()
    histogram = macd - signal_line
    return macd.iloc[-1], signal_line.iloc[-1], histogram.iloc[-1]

def compute_atr(df: pd.DataFrame, period=14) -> float:
    """ATR para la última vela"""
    high, low, close = df['high'], df['low'], df['close']
    tr = np.maximum(high - low,
                    np.abs(high - close.shift()),
                    np.abs(low - close.shift()))
    atr = tr.rolling(window=period).mean().iloc[-1]
    return atr

def volume_sma(df: pd.DataFrame, period=20) -> float:
    return df['volume'].rolling(period).mean().iloc[-1]

# -------------------------------------------------------------------
# LÓGICA DE SEÑAL PARA UN SÍMBOLO
# -------------------------------------------------------------------
def analyze_symbol(symbol: str) -> Optional[Dict[str, Any]]:
    """Retorna un dict con score y datos si hay señal, None si no"""
    # 1. Tendencia 4h
    df_4h = fetch_ohlcv(symbol, TF_TREND, 100)
    if df_4h is None or len(df_4h) < 50:
        return None
    macd_4h, signal_4h, _ = compute_macd(df_4h)
    trend_long = macd_4h > signal_4h
    trend_short = macd_4h < signal_4h

    # 2. Confirmación 5m (cruce reciente, ej. en las últimas 3 velas)
    df_5m = fetch_ohlcv(symbol, TF_CONF, 60)
    if df_5m is None or len(df_5m) < 30:
        return None
    macd_5m, signal_5m, hist_5m = compute_macd(df_5m)
    # Cruce: comparar con vela anterior
    macd_prev = (df_5m['close'].ewm(span=12).mean() - df_5m['close'].ewm(span=26).mean()).iloc[-2]
    signal_prev = macd_prev.ewm(span=9).mean() if hasattr(macd_prev, 'ewm') else 0
    # simplificado: usamos hist_5m
    hist_prev = (macd_prev - signal_prev) if signal_prev else 0
    cross_up = hist_5m > 0 and hist_prev <= 0
    cross_down = hist_5m < 0 and hist_prev >= 0

    # 3. Entrada 3m y módulos
    df_3m = fetch_ohlcv(symbol, TF_ENTRY, 100)
    if df_3m is None or len(df_3m) < 30:
        return None

    # Volumen confirmación
    vol_sma = volume_sma(df_3m)
    current_vol = df_3m['volume'].iloc[-1]
    volume_ok = current_vol > vol_sma

    # Módulos externos
    recmo_score = REC_MO(df_3m)
    bp_edge = BP_Delta_Edge(df_3m)
    scalp_detected = Scalp_Detector(df_3m)
    scalp_valid = Scalp_Validator(df_3m)

    # Determinar dirección potencial según tendencia + confirmación
    possible_long = trend_long and cross_up and scalp_detected and scalp_valid
    possible_short = trend_short and cross_down and scalp_detected and scalp_valid

    if not (possible_long or possible_short):
        return None

    # Calcular score (positivo para long, negativo para short)
    # Componentes: bp_edge (0..1), |recmo_score|, volumen ratio, histograma
    vol_ratio = current_vol / vol_sma if vol_sma > 0 else 1.0
    hist_strength = abs(hist_5m) / df_5m['close'].iloc[-1] * 100  # normalizado

    # Score base: mezcla de componentes
    if possible_long:
        score = (bp_edge * 0.3 +
                 abs(recmo_score) * 0.3 +
                 min(vol_ratio, 3) * 0.2 +
                 min(hist_strength, 5) * 0.2)
        direction = Direction.LONG
    else:
        score = (bp_edge * 0.3 +
                 abs(recmo_score) * 0.3 +
                 min(vol_ratio, 3) * 0.2 +
                 min(hist_strength, 5) * 0.2)
        direction = Direction.SHORT

    # Ponderar con recmo_score negativo si short
    if direction == Direction.SHORT and recmo_score > 0:
        score *= 0.5  # penalizar si recmo apunta en contra

    return {
        'symbol': symbol,
        'direction': direction,
        'score': score,
        'entry_price': df_3m['close'].iloc[-1],
        'atr': compute_atr(df_3m, 14),
        'timestamp': df_3m['timestamp'].iloc[-1]
    }

# -------------------------------------------------------------------
# PERSISTENCIA
# -------------------------------------------------------------------
STATE_FILE = 'state.json'
TRADES_LOG = 'trades_log.txt'

def save_state(engine: ValidatedTrailingEngine):
    with open(STATE_FILE, 'w') as f:
        json.dump(engine.to_dict(), f, indent=2, default=str)

def load_state() -> Optional[ValidatedTrailingEngine]:
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, 'r') as f:
            data = json.load(f)
        return ValidatedTrailingEngine.from_dict(data)
    return None

def log_trade(trade: Trade):
    with open(TRADES_LOG, 'a') as f:
        f.write(f"{trade.exit_time.isoformat()},{trade.symbol},{trade.direction.name},"
                f"{trade.entry_price:.4f},{trade.exit_price:.4f},{trade.stop_loss:.4f},"
                f"{trade.pnl:.2f},{trade.R:.2f},{engine.cash:.2f}\n")

# -------------------------------------------------------------------
# CONSOLA ASCII
# -------------------------------------------------------------------
def clear_screen():
    os.system('cls' if os.name == 'nt' else 'clear')

def display_console(engine: ValidatedTrailingEngine, best_signal: Optional[Dict] = None):
    clear_screen()
    print("=" * 60)
    print("          LIVE TRADING SIMULATOR")
    print("=" * 60)
    print(f"Capital: {engine.cash:.2f} USDT")
    print(f"Trade activo: {len(engine.open_trades)}")
    if engine.open_trades:
        t = engine.open_trades[0]
        # Obtener precio actual
        price = get_current_price(t.symbol) or t.entry_price
        pnl_pct = (price - t.entry_price) / t.entry_price * 100 if t.direction == Direction.LONG else (t.entry_price - price) / t.entry_price * 100
        print("-" * 60)
        print(f"SYMBOL: {t.symbol}USDT")
        print(f"SIDE: {t.direction.name}")
        print(f"ENTRY: {t.entry_price:.4f}")
        print(f"PRICE: {price:.4f}")
        print(f"TP: {t.entry_price * (1 + TP_DINAMICO) if t.direction == Direction.LONG else t.entry_price * (1 - TP_DINAMICO):.4f}")
        print(f"SL: {t.stop_loss:.4f}")
        print(f"TRAILING STOP: {t.stop_loss:.4f}")
        print(f"TRAIL ACTIVE: {t.trailing_active}")
        print(f"PNL: {pnl_pct:+.2f}%")
    else:
        print("No hay trade activo")
        if best_signal:
            print(f"Mejor señal: {best_signal['symbol']} {best_signal['direction'].name} "
                  f"Score: {best_signal['score']:.2f}")
    print("=" * 60)
    print(f"Última actualización: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

# -------------------------------------------------------------------
# LOOP PRINCIPAL
# -------------------------------------------------------------------
def main_loop():
    global engine
    engine = load_state()
    if engine is None:
        config = {
            'initial_capital': CAPITAL_INICIAL,
            'risk_per_trade': RIESGO_POR_TRADE,
            'max_total_risk': 0.05,
            'sl_atr_mult': SL_INICIAL / 0.01,  # asumiendo ATR normalizado, ajustar
            'trailing_distance_mult': 1.5,      # ejemplo
            'trailing_activation_R': 1.0
        }
        engine = ValidatedTrailingEngine(config)

    while True:
        try:
            # Escanear todos los símbolos
            best_signal = None
            best_score = -1
            for sym in SYMBOLS:
                result = analyze_symbol(sym)
                if result and result['score'] > best_score:
                    best_score = result['score']
                    best_signal = result

            # Si no hay trade abierto y hay señal, abrir
            if len(engine.open_trades) == 0 and best_signal:
                # Usar TP fijo o dejarlo que el trailing lo gestione
                # Abrimos trade con el trailing engine
                trade_id = engine.open_trade(
                    symbol=best_signal['symbol'],
                    timestamp=best_signal['timestamp'],
                    entry_price=best_signal['entry_price'],
                    direction=best_signal['direction'],
                    atr=best_signal['atr']
                )
                if trade_id is not None:
                    print(f"Trade abierto: {best_signal['symbol']} {best_signal['direction'].name}")

            # Actualizar trailing para cada símbolo con trade abierto
            if engine.open_trades:
                for trade in engine.open_trades:
                    # Obtener datos de 3m para actualizar
                    df = fetch_ohlcv(trade.symbol, TF_ENTRY, 2)  # solo última vela
                    if df is not None and len(df) > 0:
                        last = df.iloc[-1]
                        atr = compute_atr(df)  # necesitamos más velas para ATR
                        # mejor calcular ATR con un fetch más grande
                        df_atr = fetch_ohlcv(trade.symbol, TF_ENTRY, 20)
                        if df_atr is not None:
                            atr = compute_atr(df_atr)
                        engine.update_bar(
                            symbol=trade.symbol,
                            timestamp=last['timestamp'],
                            high=last['high'],
                            low=last['low'],
                            close=last['close'],
                            atr=atr
                        )

            # Verificar trades cerrados para loguear
            for t in engine.closed_trades:
                if t.exit_time and t not in getattr(engine, '_logged', []):
                    log_trade(t)
                    if not hasattr(engine, '_logged'):
                        engine._logged = []
                    engine._logged.append(t)

            # Mostrar consola
            display_console(engine, best_signal)

            # Guardar estado
            save_state(engine)

            # Esperar
            time.sleep(LOOP_INTERVAL)

        except KeyboardInterrupt:
            print("\nDetenido por usuario")
            save_state(engine)
            break
        except Exception as e:
            print(f"Error en loop principal: {e}")
            time.sleep(10)

if __name__ == "__main__":
    main_loop()
