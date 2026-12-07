"""Pruebas de robustez de H-D (reversión en Polymarket).

La reversión con precios de último trade es famosa por dar falsas señales
(rebote bid-ask, prints aislados en libros delgados). Si la ventaja es real,
debe sobrevivir a:
  1. Entrar 1h y 2h DESPUÉS de la señal, al precio de ese momento.
  2. Costos más altos (2-3 centavos).
  3. Solo mercados con más volumen.
  4. Excluir precios de entrada extremos (lotería).
"""
import sys

import numpy as np
import pandas as pd

from common import cluster_stats, splits

H = 3600


def signals(mk, px, look_h, thr):
    info = mk.set_index("token0")
    res_t = info["closed_ts"].fillna(info["end_ts"])
    out = []
    for tok, g in px.groupby("token", sort=False):
        if tok not in res_t.index:
            continue
        s = pd.Series(g["p"].to_numpy(), index=(g["t"].to_numpy() // H) * H).groupby(level=0).last().sort_index()
        full = s.reindex(pd.RangeIndex(s.index.min(), s.index.max() + 4 * H, H)).ffill(limit=1)
        d = full - full.shift(look_h)
        lim = res_t[tok] - 24 * H
        cand = d[(d.abs() >= thr) & (full > 0.05) & (full < 0.95) & (full.index <= lim)].dropna()
        if cand.empty:
            continue
        t0 = int(cand.index[0])
        out.append({"time": t0, "dp": float(cand.iloc[0]), "p0": full.get(t0), "p1": full.get(t0 + H),
                    "p2": full.get(t0 + 2 * H), "won": int(info.loc[tok, "won0"]), "vol": float(info.loc[tok, "volume"]),
                    "event": info.loc[tok, "event_title"] if pd.notna(info.loc[tok, "event_title"]) else info.loc[tok, "question"]})
    return pd.DataFrame(out)


def rev_returns(sig, pcol, cost, pmin=0.0):
    s = sig.dropna(subset=[pcol])
    buy_yes = s["dp"] < 0
    price = np.where(buy_yes, s[pcol], 1 - s[pcol])
    keep = (price >= pmin) & (price <= 1 - pmin)
    s, price, buy_yes = s[keep], price[keep], buy_yes[keep]
    win = np.where(buy_yes, s["won"], 1 - s["won"])
    return pd.DataFrame({"time": s["time"], "ret": win / (price + cost) - 1, "cluster": s["event"], "price": price})


def report(name, tr):
    sp = splits(tr["time"])
    parts = []
    for part in ("train", "val", "hold"):
        st = cluster_stats(tr.loc[sp[part], "ret"], tr.loc[sp[part], "cluster"])
        parts.append(f"{part}: {st['mean']*100:6.1f}% t={st['t']:5.2f} k={st['k']:3d}")
    all_ = cluster_stats(tr["ret"], tr["cluster"])
    print(f"{name:38s} | total {all_['mean']*100:6.1f}% t={all_['t']:5.2f} | " + " | ".join(parts))


def main(data="data"):
    mk = pd.read_csv(f"{data}/markets.csv.gz")
    mk = mk[mk["group"] == "general"]
    px = pd.read_csv(f"{data}/prices.csv.gz")
    px = px[px["token"].isin(set(mk["token0"]))]
    sig = signals(mk, px, 24, 0.10)
    print(f"señales: {len(sig)} | entrada media del lado comprado ~{np.mean(np.where(sig.dp<0, sig.p0, 1-sig.p0)):.2f}")
    base = rev_returns(sig, "p0", 0.01)
    print(f"mediana retorno por trade: {base['ret'].median()*100:.1f}% | acierto: {(base['ret']>0).mean():.2f}")
    report("base (entrada inmediata, 1c)", base)
    report("entrada +1h, 1c", rev_returns(sig, "p1", 0.01))
    report("entrada +2h, 1c", rev_returns(sig, "p2", 0.01))
    report("entrada inmediata, 3c", rev_returns(sig, "p0", 0.03))
    report("entrada +1h, 3c", rev_returns(sig, "p1", 0.03))
    report("sin loterías (precio 0.15-0.85)", rev_returns(sig, "p0", 0.01, pmin=0.15))
    report("+1h sin loterías", rev_returns(sig, "p1", 0.01, pmin=0.15))
    big = sig[sig["vol"] >= sig["vol"].median()]
    report("solo volumen alto, +1h", rev_returns(big, "p1", 0.01))
    small = sig[sig["vol"] < sig["vol"].median()]
    report("solo volumen bajo, +1h", rev_returns(small, "p1", 0.01))
    # retorno con tope para que no dominen 2-3 loterías
    capped = base.assign(ret=base["ret"].clip(upper=3.0))
    report("base con retornos topados a +300%", capped)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data")
