from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="BIST Binom Trader", page_icon="📈", layout="centered", initial_sidebar_state="collapsed")

# Editable starter universe. Membership in participation indices MUST be verified
# against the current official index constituent file before enabling that filter.
DEFAULT_SYMBOLS = [
    "NETCD.IS", "MCARD.IS", "GUBRF.IS", "TAVHL.IS", "CLEBI.IS",
    "RGYAS.IS", "MAALT.IS", "THYAO.IS", "ASELS.IS", "BIMAS.IS",
    "EREGL.IS", "TUPRS.IS", "FROTO.IS", "TOASO.IS", "SISE.IS",
    "KCHOL.IS", "SAHOL.IS", "AKBNK.IS", "GARAN.IS", "YKBNK.IS",
    "ISCTR.IS", "ENKAI.IS", "PGSUS.IS", "MGROS.IS", "PETKM.IS",
    "SASA.IS", "HEKTS.IS", "ASTOR.IS", "MIATK.IS", "KONTR.IS",
]

@dataclass
class Settings:
    period: str
    interval: str
    lookback: int
    steps: int
    target_pct: float
    round_trip_cost_pct: float
    buy_threshold: float
    sell_threshold: float
    min_net_edge_pct: float
    equity: float
    risk_pct: float
    max_position_pct: float

@st.cache_data(ttl=900, show_spinner=False)
def fetch_data(symbol: str, period: str, interval: str) -> pd.DataFrame:
    data = yf.download(
        symbol, period=period, interval=interval,
        auto_adjust=True, progress=False, threads=False
    )
    if data.empty:
        return pd.DataFrame()
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in data.columns]
    return data[cols].dropna(subset=["Close"])

def binomial_tree(spot: float, sigma: float, mu: float, steps: int):
    # CRR-style symmetric price multipliers; p is an estimated physical probability,
    # not a risk-neutral pricing probability.
    sigma = max(float(sigma), 1e-6)
    u, d = math.exp(sigma), math.exp(-sigma)
    p = float(np.clip(0.5 + mu / (2.0 * sigma), 0.05, 0.95))
    nodes = []
    for k in range(steps + 1):
        prob = math.comb(steps, k) * p**k * (1-p)**(steps-k)
        terminal = spot * (u**k) * (d**(steps-k))
        nodes.append((k, prob, terminal))
    return p, nodes

def analyze(symbol: str, df: pd.DataFrame, s: Settings) -> Dict:
    if df.empty or len(df) < s.lookback + 5:
        raise ValueError("Yeterli fiyat geçmişi yok")
    close = df["Close"].astype(float)
    rets = np.log(close / close.shift(1)).dropna().tail(s.lookback)
    if len(rets) < s.lookback:
        raise ValueError("Yeterli getiri verisi yok")

    # Exponentially weighted drift and volatility estimates.
    weights = np.exp(np.linspace(-3, 0, len(rets)))
    weights /= weights.sum()
    arr = rets.to_numpy()
    mu = float(np.sum(weights * arr))
    var = float(np.sum(weights * (arr - mu) ** 2))
    sigma = max(math.sqrt(var), 1e-6)

    spot = float(close.iloc[-1])
    p, nodes = binomial_tree(spot, sigma, mu, s.steps)
    expected_terminal = sum(prob * terminal for _, prob, terminal in nodes)
    target = spot * (1 + s.target_pct / 100 + s.round_trip_cost_pct / 100)
    p_above = sum(prob for _, prob, terminal in nodes if terminal >= target)
    gross_exp = expected_terminal / spot - 1
    net_exp = gross_exp - s.round_trip_cost_pct / 100

    stop_pct = max(1.5 * sigma * math.sqrt(s.steps) * 100, 0.8)
    risk_cash = s.equity * s.risk_pct / 100
    position_cash = min(risk_cash / (stop_pct / 100), s.equity * s.max_position_pct / 100)
    position_cash = max(0, position_cash)
    shares = int(position_cash // spot)

    if p_above >= s.buy_threshold and net_exp * 100 >= s.min_net_edge_pct:
        signal = "AL"
    elif p_above <= s.sell_threshold and net_exp < 0:
        signal = "SAT / AZALT"
    else:
        signal = "BEKLE"

    vol = df["Volume"].astype(float)
    avg_vol = float(vol.tail(s.lookback).mean()) if "Volume" in df else 0
    last_vol = float(vol.iloc[-1]) if "Volume" in df and len(vol) else 0
    vol_ratio = last_vol / avg_vol if avg_vol > 0 else np.nan

    return {
        "Hisse": symbol.replace(".IS", ""),
        "Son fiyat": spot,
        "Sinyal": signal,
        "P(hedef üstü)": p_above,
        "Beklenen net %": net_exp * 100,
        "Yukarı adım p": p,
        "Volatilite %/mum": sigma * 100,
        "Zarar kes mesafesi %": stop_pct,
        "Örnek pozisyon TL": position_cash,
        "Adet": shares,
        "Hacim / ortalama": vol_ratio,
        "Veri zamanı": str(df.index[-1]),
    }

def run_backtest(df: pd.DataFrame, s: Settings, cost_pct: float) -> Dict:
    """Simple walk-forward, long-only close-to-close research test."""
    close = df["Close"].astype(float).dropna()
    if len(close) < s.lookback + s.steps + 20:
        return {"trades": 0, "win_rate": np.nan, "total_return": np.nan, "max_dd": np.nan}
    equity = 1.0
    peak = 1.0
    max_dd = 0.0
    in_position = False
    entry = 0.0
    trades, wins = [], []
    for i in range(s.lookback + 1, len(close) - s.steps):
        hist = close.iloc[i-s.lookback:i+1]
        r = np.log(hist / hist.shift(1)).dropna()
        mu = float(r.mean())
        sigma = max(float(r.std(ddof=0)), 1e-6)
        spot = float(close.iloc[i])
        p, nodes = binomial_tree(spot, sigma, mu, s.steps)
        target = spot * (1 + s.target_pct/100 + cost_pct/100)
        p_above = sum(prob for _, prob, terminal in nodes if terminal >= target)
        expected = sum(prob * terminal for _, prob, terminal in nodes) / spot - 1 - cost_pct/100
        if not in_position and p_above >= s.buy_threshold and expected * 100 >= s.min_net_edge_pct:
            in_position, entry = True, spot
            equity *= (1 - cost_pct/100)
        elif in_position and (p_above <= s.sell_threshold or i == len(close)-s.steps-1):
            exit_price = spot
            trade_ret = exit_price / entry - 1 - cost_pct/100
            equity *= (1 + trade_ret)
            trades.append(trade_ret)
            wins.append(trade_ret > 0)
            in_position = False
        peak = max(peak, equity)
        max_dd = max(max_dd, (peak-equity)/peak)
    return {
        "trades": len(trades),
        "win_rate": float(np.mean(wins)) if wins else np.nan,
        "total_return": equity - 1,
        "max_dd": max_dd,
    }

st.title("📈 BIST Binom Trader")
st.caption("Araştırma ve sinyal platformu · Otomatik emir göndermez · Getiri garantisi yoktur")

with st.sidebar:
    st.header("Ayarlar")
    symbols_text = st.text_area("BIST sembolleri (virgülle ayır)", ", ".join(DEFAULT_SYMBOLS), height=150)
    interval = st.selectbox("Mum periyodu", ["15m", "30m", "60m", "1d"], index=0)
    period = st.selectbox("Veri geçmişi", ["60d", "1y", "2y", "5y"], index=0)
    lookback = st.slider("Volatilite / drift penceresi", 20, 200, 64, 4)
    steps = st.slider("Binom adımı", 2, 12, 4)
    target_pct = st.number_input("Hedef hareket (%)", min_value=0.1, max_value=10.0, value=0.5, step=0.1)
    cost_pct = st.number_input("Tahmini gidiş-dönüş maliyeti (%)", min_value=0.0, max_value=3.0, value=0.20, step=0.05)
    buy_threshold = st.slider("AL olasılık eşiği", 0.50, 0.95, 0.62, 0.01)
    sell_threshold = st.slider("SAT olasılık eşiği", 0.05, 0.50, 0.38, 0.01)
    min_edge = st.number_input("Minimum beklenen net getiri (%)", min_value=0.0, max_value=5.0, value=0.20, step=0.05)
    st.divider()
    equity = st.number_input("Sanal portföy (TL)", min_value=1000, value=100000, step=5000)
    risk_pct = st.number_input("İşlem başı risk bütçesi (%)", min_value=0.1, max_value=2.0, value=0.5, step=0.1)
    max_pos = st.number_input("Hisse başı azami portföy (%)", min_value=1.0, max_value=100.0, value=20.0, step=1.0)
    refresh = st.button("🔄 Verileri yenile", use_container_width=True)

if refresh:
    st.cache_data.clear()

symbols = list(dict.fromkeys(
    x.strip().upper() for x in symbols_text.replace("\n", ",").split(",") if x.strip()
))
symbols = [x if x.endswith(".IS") else x + ".IS" for x in symbols]

settings = Settings(
    period=period, interval=interval, lookback=lookback, steps=steps,
    target_pct=target_pct, round_trip_cost_pct=cost_pct,
    buy_threshold=buy_threshold, sell_threshold=sell_threshold,
    min_net_edge_pct=min_edge, equity=float(equity),
    risk_pct=float(risk_pct), max_position_pct=float(max_pos),
)

st.info("Veri sağlayıcı Yahoo Finance'tır. 15 dakikalık veriler gecikmeli/sınırlı olabilir; işlem kararı için aracı kurumun resmi verisiyle doğrulayın.")
if st.button("▶ Taramayı başlat", type="primary", use_container_width=True):
    rows, errors, data_cache = [], [], {}
    progress = st.progress(0)
    status = st.empty()
    for idx, symbol in enumerate(symbols):
        status.write(f"Taranıyor: {symbol}")
        try:
            data = fetch_data(symbol, period, interval)
            data_cache[symbol] = data
            rows.append(analyze(symbol, data, settings))
        except Exception as e:
            errors.append(f"{symbol}: {e}")
        progress.progress((idx+1)/max(len(symbols), 1))
    status.write("Tarama tamamlandı.")
    if rows:
        report = pd.DataFrame(rows).sort_values(
            ["P(hedef üstü)", "Beklenen net %"], ascending=False
        )
        st.subheader("Tarama sonuçları")
        st.dataframe(
            report.style.format({
                "Son fiyat": "{:.3f}", "P(hedef üstü)": "{:.1%}",
                "Beklenen net %": "{:+.3f}", "Yukarı adım p": "{:.3f}",
                "Volatilite %/mum": "{:.3f}", "Zarar kes mesafesi %": "{:.2f}",
                "Örnek pozisyon TL": "{:,.0f}", "Hacim / ortalama": "{:.2f}x",
            }),
            use_container_width=True, hide_index=True
        )
        st.download_button(
            "CSV raporunu indir",
            report.to_csv(index=False).encode("utf-8-sig"),
            file_name="bist_binom_sinyalleri.csv",
            mime="text/csv",
        )
        st.subheader("Walk-forward geçmiş test")
        selected = st.selectbox("Test edilecek hisse", list(data_cache.keys()))
        bt = run_backtest(data_cache[selected], settings, cost_pct)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Tamamlanan işlem", bt["trades"])
        c2.metric("Kazanma oranı", "—" if np.isnan(bt["win_rate"]) else f'{bt["win_rate"]:.1%}')
        c3.metric("Test getirisi", "—" if np.isnan(bt["total_return"]) else f'{bt["total_return"]:.1%}')
        c4.metric("Maksimum düşüş", "—" if np.isnan(bt["max_dd"]) else f'{bt["max_dd"]:.1%}')
        st.caption("Bu basit araştırma testi; vergi, tüm komisyon kademeleri, devre kesici, emir gerçekleşme ve likidite etkilerini tam modellemez. Geçmiş performans geleceği garanti etmez.")
    if errors:
        with st.expander(f"Veri alınamayan hisseler ({len(errors)})"):
            st.write("\n".join(errors))

st.divider()
st.caption(
    "Katılım endeksi üyeliği sabit sembol listesiyle varsayılmaz. "
    "Resmî güncel endeks bileşenleri ayrıca yüklenip doğrulanmadan katılım filtresi etkin sayılmaz."
)
