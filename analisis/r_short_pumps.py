"""Regla simple derivada de N4: shortear los mayores subidones recientes en monedas chicas.

Cada día a las 00 UTC, dentro del universo (puestos 21-120 por volumen de 30 días,
fuera del top 20): short a las 5 monedas con mayor retorno en exceso en la ventana L,
cubierto con long a la canasta del universo (neutral al mercado). Se mantiene 1 día.
Costos: comisión taker 0.045% + deslizamiento 0.10% por lado sobre lo rotado.
Sin funding (se agrega aparte). L en {24h, 7d}: solo dos configuraciones, fijadas antes.
"""
import math
import sys

import numpy as np
import pandas as pd

import n4_check as C
import n4_smallcaps as N

B, D = 4 * 3600, 86400
FEE_SIDE = 0.00045 + 0.001


def run(idx, member, lc, look, n=5, hold=6):
    rows, prev = [], set()
    ts = [t for t in idx if t % D == 0]
    r_look = (lc - lc.shift(look))
    fwd = lc.shift(-hold) - lc
    for t in ts:
        m = member.loc[t]
        names = m[m].index
        if len(names) < 40:
            continue
        sig = r_look.loc[t, names].dropna()
        f = fwd.loc[t, names]
        if len(sig) < 40 or f.notna().sum() < 40:
            continue
        mk = f.mean()
        short = sig.nlargest(n).index
        fs = f[short].fillna(f[short].mean())
        gross = -(fs.mean() - mk)
        changed = len(set(short) - prev)
        cost = 2 * FEE_SIDE * changed / n
        rows.append({"t": t, "gross": gross, "net": gross - cost, "winners_ret": fs.mean(), "mkt": mk})
        prev = set(short)
    return pd.DataFrame(rows)


def report(lbl, df, cuts):
    a1, a2 = cuts
    for part, m in (("train", df["t"] <= a1), ("val", (df["t"] > a1) & (df["t"] <= a2)), ("hold", df["t"] > a2)):
        s = df[m]
        if len(s) < 10:
            continue
        t = s["net"].mean() / (s["net"].std() / math.sqrt(len(s)))
        mon = s.groupby(pd.to_datetime(s["t"], unit="s").dt.to_period("M"))["net"].sum()
        print(f"  {lbl:22s} {part:5s} bruto {s['gross'].mean()*365*100:7.1f}%/año | neto {s['net'].mean()*365*100:7.1f}%/año "
              f"t={t:5.2f} | meses + {int((mon>0).sum())}/{len(mon)} | peor día {s['net'].min()*100:6.1f}%")


def main(data="/home/claude/data2/wide"):
    close, high, low, qv, tb = C.hl_build(data)
    idx, mem, F, G, lc = C.build_from(close, high, low, qv, tb, top=100)
    tq = np.asarray(idx, float)
    v = mem.sum(axis=1) >= 40
    cuts = (np.quantile(tq[v.values], 0.5), np.quantile(tq[v.values], 0.7))
    print(f"Hyperliquid perps (incluye deslistadas), desde {pd.to_datetime(tq[v.values].min(), unit='s'):%Y-%m-%d}")
    for look, lbl in ((6, "24h"), (42, "7d")):
        report(f"short top5 {lbl}", run(idx, mem, lc, look), cuts)
    b = N.load(data)
    close_b = b[0]
    lcb = np.log(close_b)
    vol30 = b[3].rolling(180, min_periods=120).sum()
    memb = (vol30.rank(axis=1, ascending=False) <= 130) & lcb.notna()
    tb_ = np.asarray(close_b.index, float)
    vb = memb.sum(axis=1) >= 60
    cutsb = (np.quantile(tb_[vb.values], 0.5), np.quantile(tb_[vb.values], 0.7))
    print("Binance spot (solo monedas listadas hoy; para shortear hace falta perp)")
    for look, lbl in ((6, "24h"), (42, "7d")):
        report(f"short top5 {lbl}", run(close_b.index, memb, lcb, look), cutsb)


if __name__ == "__main__":
    main(*(sys.argv[1:]))
