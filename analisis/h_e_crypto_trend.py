"""H-E: tendencia y momentum en 20 criptos (perps, con funding).

ts = time-series momentum: long si el retorno de los últimos L días > 0, short si < 0.
xs = momentum de corte transversal: long quintil con mejor retorno, short el peor.
Rebalanceo cada `hold` días (00 UTC), pesos iguales, costo 0.10% por unidad
rotada (ida y vuelta) y funding de Hyperliquid pagado/cobrado.
Clúster = periodo de rebalanceo.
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
    close, fund = close[cols], fund.reindex(close.index)[cols].fillna(0)
    daily = close[close.index % D == 0]
    fday = fund.groupby((fund.index - 1) // D * D + D).sum()  # funding acumulado por día (hasta 00 UTC)
    return daily, fday.reindex(daily.index).fillna(0)


def run(daily, fday, kind, look, hold):
    lr = np.log(daily).diff()
    past = np.log(daily / daily.shift(look))
    rows, w_prev = [], pd.Series(0.0, index=daily.columns)
    idx = daily.index
    for i in range(look, len(idx) - hold, hold):
        t, t2 = idx[i], idx[i + hold]
        sig = past.loc[t].dropna()
        if len(sig) < 8:
            continue
        w = pd.Series(0.0, index=daily.columns)
        if kind == "ts":
            w[sig.index] = np.sign(sig) / len(sig)
        else:
            n = max(1, int(round(len(sig) * 0.2)))
            w[sig.nlargest(n).index] = 0.5 / n
            w[sig.nsmallest(n).index] = -0.5 / n
        per = lr.loc[(lr.index > t) & (lr.index <= t2)].fillna(0)
        fun = fday.loc[(fday.index > t) & (fday.index <= t2)]
        gross = (per.sum() * w).sum() - (fun.sum() * w).sum()  # long paga funding positivo
        turn = (w - w_prev).abs().sum()
        rows.append({"time": t, "ret": gross - COST * turn, "cluster": t // D})
        w_prev = w
    return pd.DataFrame(rows)


def main(data="data"):
    daily, fday = load(data)
    print(f"H-E | monedas: {daily.shape[1]} | días: {len(daily)}")
    cfgs = {}
    for kind in ("ts", "xs"):
        for look in (7, 30):
            for hold in (1, 7):
                cfgs[f"{kind} look{look}d hold{hold}d"] = run(daily, fday, kind, look, hold)
    tab, w = evaluate(cfgs, "H-E")
    show(tab)
    if w is None:
        print("H-E: NINGUNA configuración pasa entrenamiento + validación.")
        return None
    print(f"H-E candidata: {w['config']} | holdout media {w['hold_media%']:.3f}% t={w['hold_t']:.2f} k={w['hold_k']}")
    print("H-E PASA HOLDOUT" if holdout_pass(w) else "H-E FALLA EN HOLDOUT")
    return w


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data")
