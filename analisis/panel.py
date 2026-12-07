"""Panel horario de 20 criptos + funding + temperatura de Polymarket, con caché.

Reglas comunes de la búsqueda de patrones (fijadas antes de ver resultados):
  - Partición por tiempo: 50% entrenamiento, 20% validación, 30% holdout.
  - Clúster = día (absorbe solapamiento intradía y correlación entre monedas).
  - Minería: Benjamini-Hochberg al 5% sobre TODAS las pruebas en entrenamiento.
  - Validación: mismo signo y t >= 2. Holdout: mismo signo, t >= 2, neto de costos.
  - "Vale la pena" solo si en holdout: neto por operación >= 0.20% (patrones de evento)
    o retorno anual neto >= 20% (estrategias de portafolio), con t >= 2.
"""
import math
import os
import pickle

import numpy as np
import pandas as pd

H, D = 3600, 86400
CACHE = "/home/claude/data/panel.pkl"


def _trail_mean(df, w):
    return df.shift(1).rolling(w, min_periods=w // 2).mean()


def build(data="/home/claude/data"):
    if os.path.exists(CACHE):
        with open(CACHE, "rb") as f:
            return pickle.load(f)
    c = pd.read_csv(f"{data}/candles.csv.gz")
    fu = pd.read_csv(f"{data}/funding.csv.gz")
    piv = lambda col: c.pivot_table(index="close_ts", columns="sym", values=col)  # noqa: E731
    close, high, low, qv = piv("close"), piv("high"), piv("low"), piv("quote_volume")
    idx = pd.RangeIndex(int(close.index.min()), int(close.index.max()) + H, H)
    close, high, low, qv = [x.reindex(idx) for x in (close, high, low, qv)]
    fu["hour"] = (fu["time"] // H) * H
    fund = fu.pivot_table(index="hour", columns="coin", values="rate", aggfunc="mean").reindex(idx)[close.columns]

    lc = np.log(close)
    r1 = lc.diff()
    lqv = np.log(qv.replace(0, np.nan))
    volz = lqv - _trail_mean(lqv, 168)
    rng = np.log(high / low)
    rz = np.log(rng / _trail_mean(rng, 168))
    fwd = {h: lc.shift(-h) - lc for h in (1, 4, 24)}
    mkt_fwd = {h: f.mean(axis=1) for h, f in fwd.items()}
    exc = {h: fwd[h].sub(mkt_fwd[h], axis=0) for h in fwd}

    # Temperatura de Polymarket: agitación media de probabilidades en mercados generales
    mk = pd.read_csv(f"{data}/markets.csv.gz")
    gen = set(mk.loc[mk["group"] == "general", "token0"])
    px = pd.read_csv(f"{data}/prices.csv.gz")
    px = px[px["token"].isin(gen)].copy()
    px["h"] = (px["t"] // H) * H + H  # fin de la hora en que se observó
    last = px.sort_values("t").groupby(["token", "h"])["p"].last().reset_index()
    last = last.sort_values(["token", "h"])
    last["dp"] = last.groupby("token")["p"].diff()
    last["gap"] = last.groupby("token")["h"].diff()
    last = last[last["gap"] == H]
    agg = last.groupby("h").agg(temp=("dp", lambda x: x.abs().mean()), jumps=("dp", lambda x: (x.abs() >= 0.05).sum()),
                                n=("dp", "size"))
    agg = agg.reindex(idx)
    agg["temp_z"] = (agg["temp"] - _trail_mean(agg["temp"], 720)) / agg["temp"].shift(1).rolling(720, min_periods=200).std()
    agg["jump_rate"] = agg["jumps"] / agg["n"]

    P = dict(idx=idx, close=close, r1=r1, volz=volz, rz=rz, fund=fund, fwd=fwd, mkt_fwd=mkt_fwd, exc=exc, pm=agg)
    t = np.asarray(idx, float)
    q1, q2 = np.quantile(t, 0.5), np.quantile(t, 0.7)
    P["split"] = pd.Series(np.where(t <= q1, "train", np.where(t <= q2, "val", "hold")), index=idx)
    with open(CACHE, "wb") as f:
        pickle.dump(P, f)
    return P


def tstat_by_day(values, times):
    d = pd.DataFrame({"v": np.asarray(values, float), "c": np.asarray(times) // D}).dropna()
    if d.empty:
        return np.nan, np.nan, 0
    g = d.groupby("c")["v"].mean()
    k = len(g)
    if k < 3 or g.std(ddof=1) == 0:
        return g.mean(), np.nan, k
    return g.mean(), g.mean() / (g.std(ddof=1) / math.sqrt(k)), k


def pval(t):
    return math.erfc(abs(t) / math.sqrt(2)) if t == t else 1.0


def bh(pvals, alpha=0.05):
    p = np.asarray(pvals, float)
    n = len(p)
    order = np.argsort(p)
    thr = alpha * (np.arange(1, n + 1) / n)
    passed = p[order] <= thr
    k = np.max(np.where(passed)[0]) + 1 if passed.any() else 0
    keep = np.zeros(n, bool)
    keep[order[:k]] = True
    return keep


def split_ranges(P):
    s = P["split"]
    return {k: (int(s[s == k].index.min()), int(s[s == k].index.max())) for k in ("train", "val", "hold")}


if __name__ == "__main__":
    P = build()
    print({k: v for k, v in split_ranges(P).items()})
    for k, (a, b) in split_ranges(P).items():
        print(k, pd.to_datetime(a, unit="s").date(), "->", pd.to_datetime(b, unit="s").date())
    print("monedas:", list(P["close"].columns))
    print(P["pm"][["temp", "jumps", "n", "temp_z"]].describe().round(4))
