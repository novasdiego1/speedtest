"""N3: comportamiento de monedas recién listadas.

Hyperliquid (perps, operable en corto) y Binance spot (velas 4h).
Entrada al cierre del día 1 o del día 3 tras el listado; se mantiene 3, 7 o 30 días;
se prueba en corto y en largo. Costo 0.20% ida y vuelta (spread amplio en listados).
Funding no incluido (se revisa aparte si algo pasa). Clúster = semana del listado.
Vale la pena si pasa train/val/holdout y en holdout deja >= 3% por operación con t >= 2.
"""
import sys

import numpy as np
import pandas as pd

from common import evaluate, show

D = 86400
COST = 0.002


def hl_daily(data):
    c = pd.read_csv(f"{data}/hl_candles.csv.gz")
    c = c[c["interval"] == "1d"]
    return {coin: g.sort_values("open_ts").set_index("open_ts")["close"] for coin, g in c.groupby("coin")}


def bn_daily(data):
    c = pd.read_csv(f"{data}/binance_4h.csv.gz")
    c = c[~c["sym"].str.contains(r"(UP|DOWN|BULL|BEAR)USDT$")]
    stables = {"USDCUSDT", "FDUSDUSDT", "TUSDUSDT", "USDPUSDT", "DAIUSDT", "EURUSDT", "AEURUSDT", "USDEUSDT", "BUSDUSDT", "XUSDUSDT", "USD1USDT"}
    c = c[~c["sym"].isin(stables)]
    c["day"] = (c["close_ts"] - 1) // D * D
    return {s: g.groupby("day")["close"].last() for s, g in c.groupby("sym")}


def listing_trades(series, min_first, entry_d, hold_d, side):
    rows = []
    for name, s in series.items():
        if len(s) < entry_d + hold_d + 2:
            continue
        t0 = int(s.index[0])
        if t0 < min_first:  # ya existía al inicio de los datos: no es listado nuevo
            continue
        try:
            p_in = s.iloc[entry_d]
            p_out = s.iloc[entry_d + hold_d]
        except IndexError:
            continue
        if not (p_in > 0 and p_out > 0):
            continue
        r = np.log(p_out / p_in) * side - COST
        rows.append({"time": int(s.index[entry_d]), "ret": r, "cluster": t0 // (7 * D), "coin": name})
    return pd.DataFrame(rows)


def run(series, min_first, label):
    cfgs = {}
    for entry in (1, 3):
        for hold in (3, 7, 30):
            for side, sn in ((-1, "corto"), (1, "largo")):
                cfgs[f"entra d{entry} {hold}d {sn}"] = listing_trades(series, min_first, entry, hold, side)
    n = len(next(iter(cfgs.values())))
    print(f"\n{label} | listados nuevos: {n}")
    sh = cfgs["entra d1 30d corto"]
    if len(sh):
        print(f"  retorno medio en corto d1->d31: {sh['ret'].mean()*100:+.1f}% | mediana {sh['ret'].median()*100:+.1f}% | "
              f"cayó en {(sh['ret']>0).mean():.0%} de los casos")
    tab, w = evaluate(cfgs, label)
    show(tab)
    if w is None:
        print(f"{label}: ninguna configuración pasa entrenamiento + validación.")
        return
    print(f"{label} candidata: {w['config']} | holdout {w['hold_media%']:.2f}% t={w['hold_t']:.2f} k={w['hold_k']}")
    print(f"{label} VALE LA PENA" if (w["hold_media%"] >= 3 and w["hold_t"] >= 2) else f"{label}: no alcanza el umbral.")


def main(data="/home/claude/data2/wide"):
    run(hl_daily(data), 1672531200 + 20 * D, "N3-Hyperliquid")
    run(bn_daily(data), 1672531200 + 20 * D, "N3-Binance")


if __name__ == "__main__":
    main(*(sys.argv[1:]))
