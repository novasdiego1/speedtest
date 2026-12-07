"""Chequeos de N4 (resultado demasiado bueno para ser cierto -> buscar el truco).

1. Entrar 1 barra (4h) tarde: elimina rebote bid-ask y prints raros del cierre.
2. Separar pata larga (perdedores recientes) y pata corta (ganadores recientes).
3. Recortar retornos extremos (+-50%) para ver si lo explican pocos casos.
4. Mismo modelo en Hyperliquid (perps, operable en corto, INCLUYE monedas deslistadas).
"""
import math
import sys

import numpy as np
import pandas as pd

import n4_smallcaps as N

D = 86400
B = 4 * 3600


def legs(X, pred, n=5, clip=None, fee=N.FEE):
    d = X.loc[pred.index, ["raw"]].assign(p=pred)
    if clip:
        d["raw"] = d["raw"].clip(-clip, clip)
    out = []
    for t, g in d.groupby(level="t"):
        g = g.droplevel("t")
        if len(g) < 30:
            continue
        lo = g["p"].nlargest(n).index
        sh = g["p"].nsmallest(n).index
        mk = g["raw"].mean()
        out.append({"t": t, "long_exc": g.loc[lo, "raw"].mean() - mk, "short_exc": -(g.loc[sh, "raw"].mean() - mk),
                    "ls": 0.5 * (g.loc[lo, "raw"].mean() - g.loc[sh, "raw"].mean())})
    return pd.DataFrame(out)


def ann(s, step):
    per = 365 * 6 / step
    return s.mean() * per * 100


def report(lbl, df, a, b, step):
    s = df[(df["t"] >= a) & (df["t"] <= b)]
    day = s.groupby(s["t"] // D)["ls"].mean()
    t = day.mean() / (day.std() / math.sqrt(len(day)))
    print(f"  {lbl:40s} L/S bruto {ann(s['ls'], step):7.1f}%/año t={t:5.2f} | pata larga {ann(s['long_exc'], step):7.1f} | pata corta {ann(s['short_exc'], step):7.1f}")


def hl_build(data):
    c = pd.read_csv(f"{data}/hl_candles.csv.gz")
    c = c[c["interval"] == "4h"].copy()
    c["close_ts"] = c["open_ts"] + B
    c["qv"] = c["volume"] * c["close"]
    c = c[~c["coin"].isin(N.TOP20)]
    piv = lambda col: c.pivot_table(index="close_ts", columns="coin", values=col)  # noqa: E731
    close, high, low, qv = piv("close"), piv("high"), piv("low"), piv("qv")
    idx = pd.RangeIndex(int(close.index.min()), int(close.index.max()) + B, B)
    close, high, low, qv = [x.reindex(idx) for x in (close, high, low, qv)]
    tb = qv * 0.5  # sin dato de compras agresivas en Hyperliquid
    return close, high, low, qv, tb


def build_from(close, high, low, qv, tb, top=100):
    lc = np.log(close)
    vol30 = qv.rolling(180, min_periods=60).sum()
    member = (vol30.rank(axis=1, ascending=False) <= top) & lc.notna()
    r = {k: lc - lc.shift(k) for k in (1, 6, 42, 180)}
    mkt = {k: v.where(member).mean(axis=1) for k, v in r.items()}
    lqv = np.log(qv.replace(0, np.nan))
    F = {"r1": r[1], "r6": r[6], "r42": r[42], "r180": r[180],
         "exc6": r[6].sub(mkt[6], axis=0), "exc42": r[42].sub(mkt[42], axis=0),
         "volz": lqv - lqv.shift(1).rolling(42, min_periods=20).mean(),
         "rng": np.log(high / low) / np.log(high / low).shift(1).rolling(42, min_periods=20).mean(),
         "size": np.log(vol30),
         "rk_r6": r[6].where(member).rank(axis=1, pct=True), "rk_r42": r[42].where(member).rank(axis=1, pct=True)}
    G = pd.DataFrame({"mkt_r1": mkt[1], "mkt_r6": mkt[6], "mkt_r42": mkt[42]}, index=close.index)
    return close.index, member, F, G, lc


def main(data="/home/claude/data2/wide"):
    # --- Binance ---
    idx, member, F, G, fwd = N.build(data)
    tq = np.asarray(idx, float)
    valid = member.sum(axis=1) >= 60
    q1, q2 = np.quantile(tq[valid.values], 0.5), np.quantile(tq[valid.values], 0.7)
    lc = np.log(N.load(data)[0])
    print("Binance (solo monedas que siguen listadas hoy):")
    for lag in (0, 1):
        fw = {6: lc.shift(-(6 + lag)) - lc.shift(-lag)}
        X = N.frame(idx, member, F, G, {**fwd, **fw}, 6, 6)
        pred = N.walk(X, 6, int(q1), int(tq.max()))
        for clip in (None, 0.5):
            df = legs(X, pred, clip=clip)
            for part, (a, b) in (("val", (q1, q2)), ("hold", (q2, tq.max()))):
                report(f"24h entrada +{lag*4}h {'recortado' if clip else ''} {part}", df, a, b, 6)
    # --- Hyperliquid ---
    close, high, low, qv, tb = hl_build(data)
    idx2, mem2, F2, G2, lc2 = build_from(close, high, low, qv, tb)
    tq2 = np.asarray(idx2, float)
    v2 = mem2.sum(axis=1) >= 40
    a1, a2 = np.quantile(tq2[v2.values], 0.5), np.quantile(tq2[v2.values], 0.7)
    print(f"\nHyperliquid perps (incluye deslistadas) | universo medio {mem2.sum(axis=1)[v2].mean():.0f} | "
          f"val desde {pd.to_datetime(a1, unit='s'):%Y-%m-%d}, holdout desde {pd.to_datetime(a2, unit='s'):%Y-%m-%d}")
    for lag in (0, 1):
        fw = {6: lc2.shift(-(6 + lag)) - lc2.shift(-lag), 1: lc2.shift(-(1 + lag)) - lc2.shift(-lag)}
        X2 = N.frame(idx2, mem2, F2, G2, fw, 6, 6)
        pred2 = N.walk(X2, 6, int(a1), int(tq2.max()))
        df2 = legs(X2, pred2)
        for part, (a, b) in (("val", (a1, a2)), ("hold", (a2, tq2.max()))):
            report(f"HL 24h entrada +{lag*4}h {part}", df2, a, b, 6)


if __name__ == "__main__":
    main(*(sys.argv[1:]))
