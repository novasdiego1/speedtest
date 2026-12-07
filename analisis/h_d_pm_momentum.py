"""H-D: momentum o reversión dentro de Polymarket.

Cuando la probabilidad de un mercado se mueve fuerte (>= umbral en L horas),
¿sigue en esa dirección (el mercado reacciona lento) o se devuelve (sobrerreacción)?
Entrada al precio observado + 1 centavo; se mantiene hasta la resolución.
Una señal por mercado (la primera). Solo fuera de las últimas 24h antes de resolver.
Clúster = evento.
"""
import sys

import numpy as np
import pandas as pd

from common import evaluate, holdout_pass, show

H = 3600
COST = 0.01


def signals(mk, px, look_h, thr):
    res_t = mk.set_index("token0")["closed_ts"].fillna(mk.set_index("token0")["end_ts"])
    won = mk.set_index("token0")["won0"]
    ev = mk.set_index("token0")["event_title"].fillna(mk.set_index("token0")["question"])
    out = []
    for tok, g in px.groupby("token", sort=False):
        if tok not in res_t.index:
            continue
        g = g.sort_values("t")
        t = g["t"].to_numpy()
        p = g["p"].to_numpy()
        hrs = (t // H) * H
        s = pd.Series(p, index=hrs).groupby(level=0).last()
        full = s.reindex(pd.RangeIndex(s.index.min(), s.index.max() + H, H)).ffill(limit=1)  # máximo 1h de relleno
        prev = full.shift(look_h)
        d = full - prev
        lim = res_t[tok] - 24 * H
        cand = d[(d.abs() >= thr) & (full > 0.05) & (full < 0.95) & (full.index <= lim)].dropna()
        if cand.empty:
            continue
        t0 = int(cand.index[0])
        out.append((t0, float(full[t0]), float(cand.iloc[0]), int(won[tok]), ev[tok]))
    return pd.DataFrame(out, columns=["time", "p", "dp", "won", "event"])


def trades(sig, side):
    up = sig["dp"] > 0
    buy_yes = up if side == "mom" else ~up
    price = np.where(buy_yes, sig["p"], 1 - sig["p"]) + COST
    win = np.where(buy_yes, sig["won"], 1 - sig["won"])
    return pd.DataFrame({"time": sig["time"], "ret": win / price - 1, "cluster": sig["event"]})


def main(data="data"):
    mk = pd.read_csv(f"{data}/markets.csv.gz")
    mk = mk[mk["group"] == "general"]
    px = pd.read_csv(f"{data}/prices.csv.gz")
    px = px[px["token"].isin(set(mk["token0"]))]
    print(f"H-D | mercados: {len(mk)}")
    cfgs = {}
    for look in (6, 24):
        for thr in (0.10, 0.20):
            sig = signals(mk, px, look, thr)
            for side in ("mom", "rev"):
                cfgs[f"{look}h >={thr:.2f} {side}"] = trades(sig, side)
    tab, w = evaluate(cfgs, "H-D")
    show(tab)
    if w is None:
        print("H-D: NINGUNA configuración pasa entrenamiento + validación.")
        return None
    print(f"H-D candidata: {w['config']} | holdout media {w['hold_media%']:.3f}% t={w['hold_t']:.2f} k={w['hold_k']}")
    print("H-D PASA HOLDOUT" if holdout_pass(w) else "H-D FALLA EN HOLDOUT")
    return w


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data")
