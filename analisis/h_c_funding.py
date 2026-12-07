"""H-C: funding extremo como señal contraria (corte transversal).

Cada día (00 UTC) ordenamos ~20 monedas por su funding acumulado reciente en
Hyperliquid. Short al quintil con funding más alto, long al más bajo, mismo
tamaño (neutral al mercado). Mantenemos N días. El retorno incluye:
  precio (velas spot de Binance como proxy del perp) + funding cobrado/pagado.
Costo: 0.10% ida y vuelta por pierna (taker Hyperliquid ~0.045% x2 + slippage).
También la versión de serie de tiempo en BTC: funding en percentil alto -> short.
Clúster = día de entrada.
"""
import sys

import numpy as np
import pandas as pd

from common import evaluate, holdout_pass, show

H = 3600
D = 86400
COST = 0.001


def load(data):
    c = pd.read_csv(f"{data}/candles.csv.gz")
    f = pd.read_csv(f"{data}/funding.csv.gz")
    f["hour"] = (f["time"] // H) * H
    close = c.pivot_table(index="close_ts", columns="sym", values="close")
    fund = f.pivot_table(index="hour", columns="coin", values="rate", aggfunc="mean")
    cols = sorted(set(close.columns) & set(fund.columns))
    idx = close.index.intersection(fund.index)
    return close.loc[idx, cols].sort_index(), fund.loc[idx, cols].sort_index()


def xs_trades(close, fund, look_h, hold_d, q=0.2):
    cumf = fund.rolling(look_h, min_periods=int(look_h * 0.8)).sum()
    days = [t for t in close.index if t % D == 0]
    rows, busy = [], -1
    for t in days:
        if t < busy:
            continue
        exit_t = t + hold_d * D
        if exit_t not in close.index:
            continue
        sig = cumf.loc[t].dropna()
        p0, p1 = close.loc[t], close.loc[exit_t]
        ok = sig.index[p0[sig.index].notna() & p1[sig.index].notna()]
        sig = sig[ok]
        if len(sig) < 8:
            continue
        n = max(1, int(round(len(sig) * q)))
        hi, lo = sig.nlargest(n).index, sig.nsmallest(n).index
        pr = np.log(p1 / p0)
        fsum = fund.loc[(fund.index > t) & (fund.index <= exit_t)].sum()
        # short hi: gana -precio + funding; long lo: gana precio - funding
        r_short = (-pr[hi] + fsum[hi]).mean()
        r_long = (pr[lo] - fsum[lo]).mean()
        rows.append({"time": t, "ret": 0.5 * (r_short + r_long) - COST, "cluster": t // D})
        busy = exit_t
    return pd.DataFrame(rows)


def ts_trades(close, fund, coin, look_h, hold_d, pct=0.9):
    s = fund[coin].rolling(look_h, min_periods=int(look_h * 0.8)).sum()
    thr_hi = s.rolling(24 * 180, min_periods=24 * 60).quantile(pct)
    thr_lo = s.rolling(24 * 180, min_periods=24 * 60).quantile(1 - pct)
    px = close[coin]
    rows, busy = [], -1
    for t in [x for x in close.index if x % D == 0]:
        if t < busy or pd.isna(s.get(t)) or pd.isna(thr_hi.get(t)):
            continue
        side = -1 if s[t] > thr_hi[t] else (1 if s[t] < thr_lo[t] else 0)
        if side == 0:
            continue
        exit_t = t + hold_d * D
        if exit_t not in px.index or pd.isna(px[exit_t]) or pd.isna(px[t]):
            continue
        pr = np.log(px[exit_t] / px[t])
        fs = fund[coin].loc[(fund.index > t) & (fund.index <= exit_t)].sum()
        rows.append({"time": t, "ret": side * pr - side * fs - COST, "cluster": t // D})
        busy = exit_t
    return pd.DataFrame(rows)


def main(data="data"):
    close, fund = load(data)
    print(f"H-C | monedas con velas y funding: {len(close.columns)} | horas: {len(close)} "
          f"| desde {pd.to_datetime(close.index.min(), unit='s'):%Y-%m-%d}")
    cfgs = {}
    for look in (24, 72):
        for hold in (1, 3, 7):
            cfgs[f"xs look{look}h hold{hold}d"] = xs_trades(close, fund, look, hold)
    for coin in ("BTC", "ETH"):
        if coin in close.columns:
            for hold in (1, 3):
                cfgs[f"ts {coin} look72h hold{hold}d"] = ts_trades(close, fund, coin, 72, hold)
    tab, w = evaluate(cfgs, "H-C")
    show(tab)
    if w is None:
        print("H-C: NINGUNA configuración pasa entrenamiento + validación.")
        return None
    print(f"H-C candidata: {w['config']} | holdout media {w['hold_media%']:.3f}% t={w['hold_t']:.2f} k={w['hold_k']}")
    print("H-C PASA HOLDOUT" if holdout_pass(w) else "H-C FALLA EN HOLDOUT")
    return w


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data")
