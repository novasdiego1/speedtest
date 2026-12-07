"""H-A: sesgo favorito-longshot en Polymarket.

¿Los contratos baratos (longshots) ganan menos de lo que su precio implica?
Si es así, comprar el lado contrario (el favorito) da retorno positivo.
Probamos también lo opuesto (comprar el longshot) para no forzar la dirección.

Costo: se paga 1 centavo por encima del precio observado (spread/slippage).
"""
import sys

import numpy as np
import pandas as pd

from common import evaluate, holdout_pass, show

H = 3600
COST = 0.01
OFFSETS = {"6h": 6 * H, "1d": 24 * H, "7d": 7 * 24 * H}
BUCKETS = [(0.01, 0.05), (0.05, 0.10), (0.10, 0.20)]


def sample_prices(mk, px, offset, max_stale=6 * H):
    """Precio del token0 en (resolución - offset), usando el último punto disponible."""
    px = px.sort_values(["token", "t"])
    res_t = mk["closed_ts"].fillna(mk["end_ts"])
    q = pd.DataFrame({"token": mk["token0"].values, "at": (res_t - offset).values,
                      "won0": mk["won0"].values, "event": mk["event_title"].fillna(mk["question"]).values,
                      "res_t": res_t.values}).dropna(subset=["at"])
    q["at"] = q["at"].astype("int64")
    q = q.sort_values("at")
    px2 = px.rename(columns={"t": "pt"}).sort_values("pt")
    out = pd.merge_asof(q, px2, left_on="at", right_on="pt", by="token", direction="backward")
    out = out[(out["at"] - out["pt"] <= max_stale)]
    return out.dropna(subset=["p"])


def trades_for(s, lo, hi, side):
    """side='fav': compra el lado contrario al longshot; side='long': compra el longshot.
    Se consideran ambos tokens: si p0 está en el rango es longshot el token0; si 1-p0, el token1."""
    a = s[(s["p"] > lo) & (s["p"] <= hi)].assign(ls_won=lambda d: d["won0"], ls_p=lambda d: d["p"])
    b = s[(1 - s["p"] > lo) & (1 - s["p"] <= hi)].assign(ls_won=lambda d: 1 - d["won0"], ls_p=lambda d: 1 - d["p"])
    t = pd.concat([a, b])
    if side == "fav":
        price = (1 - t["ls_p"]) + COST
        win = 1 - t["ls_won"]
    else:
        price = t["ls_p"] + COST
        win = t["ls_won"]
    ret = win / price - 1
    return pd.DataFrame({"time": t["at"].values, "ret": ret.values, "cluster": t["event"].values})


def main(data="data"):
    mk = pd.read_csv(f"{data}/markets.csv.gz")
    mk = mk[mk["group"] == "general"]
    px = pd.read_csv(f"{data}/prices.csv.gz")
    print(f"H-A | mercados resueltos: {len(mk)}")

    # Calibración (diagnóstico)
    s1d = sample_prices(mk, px, OFFSETS["1d"])
    allp = pd.concat([s1d.assign(pp=s1d["p"], w=s1d["won0"]), s1d.assign(pp=1 - s1d["p"], w=1 - s1d["won0"])])
    bins = [0, .02, .05, .1, .2, .3, .5, .7, .8, .9, .95, .98, 1]
    cal = allp.groupby(pd.cut(allp["pp"], bins), observed=True).agg(n=("w", "size"), precio_medio=("pp", "mean"), gano=("w", "mean"))
    print("Calibración a 1 día de resolver (precio vs frecuencia real):")
    print(cal.round(3).to_string())

    cfgs = {}
    for oname, off in OFFSETS.items():
        s = sample_prices(mk, px, off)
        for lo, hi in BUCKETS:
            for side in ("fav", "long"):
                cfgs[f"{oname} {lo:.2f}-{hi:.2f} {side}"] = trades_for(s, lo, hi, side)
    tab, w = evaluate(cfgs, "H-A")
    show(tab)
    if w is None:
        print("H-A: NINGUNA configuración pasa entrenamiento + validación.")
        return None
    print(f"H-A candidata: {w['config']} | holdout media {w['hold_media%']:.3f}% t={w['hold_t']:.2f} k={w['hold_k']}")
    print("H-A PASA HOLDOUT" if holdout_pass(w) else "H-A FALLA EN HOLDOUT")
    return w


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data")
