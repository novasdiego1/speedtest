"""N1: primeras horas de mercados nuevos en Polymarket.

Antes de que llegue la liquidez, ¿el precio temprano está mal calibrado de forma
sistemática? Tres reglas sin referirse al tema del mercado:
  no_yes:    comprar NO (los mercados nuevos sobrevaloran el "Sí")
  extremo:   comprar el lado que ya va ganando (precio temprano poco confiado)
  contra:    comprar el lado que va perdiendo (precio temprano sobreconfiado)
a k horas del primer precio. Se mantiene hasta resolver. Costo 2 centavos
(libros delgados al inicio). Clúster = evento.
Vale la pena solo si pasa train/val/holdout Y en holdout deja >= 3% por apuesta
con t >= 2, y sigue positivo con 3 centavos de costo.
"""
import sys

import numpy as np
import pandas as pd

from common import cluster_stats, evaluate, show, splits

H = 3600
KS = (1, 6, 24, 72)


def early_prices(mk, px):
    first = px.groupby("token")["t"].min().rename("t0")
    px = px.join(first, on="token")
    px["age_h"] = (px["t"] - px["t0"]) / H
    out = []
    for k in KS:
        sub = px[(px["age_h"] <= k) & (px["age_h"] >= k - 1)]  # último punto en la hora k
        last = sub.sort_values("t").groupby("token").last()[["t", "p", "t0"]]
        last["k"] = k
        out.append(last.reset_index())
    e = pd.concat(out)
    m = mk.set_index("token0")
    e = e.join(m[["won0", "outcome0", "event_title", "question", "end_ts", "closed_ts"]], on="token")
    e["res_t"] = e["closed_ts"].fillna(e["end_ts"])
    e = e[(e["res_t"] - e["t"]) > 24 * H]  # al menos 1 día antes de resolver
    e["cluster"] = e["event_title"].fillna(e["question"])
    return e[(e["p"] > 0.02) & (e["p"] < 0.98)]


def trades(e, rule, cost):
    if rule == "no_yes":
        e = e[e["outcome0"].str.lower() == "yes"]
        buy0 = np.zeros(len(e), bool)
    elif rule == "extremo":
        buy0 = (e["p"] > 0.5).values
    else:
        buy0 = (e["p"] < 0.5).values
    price = np.where(buy0, e["p"], 1 - e["p"]) + cost
    win = np.where(buy0, e["won0"], 1 - e["won0"])
    return pd.DataFrame({"time": e["t"].values, "ret": win / price - 1, "cluster": e["cluster"].values,
                         "dias": (e["res_t"] - e["t"]).values / 86400})


def main(data="/home/claude/data2/pm_new"):
    mk = pd.read_csv(f"{data}/markets.csv.gz")
    px = pd.read_csv(f"{data}/prices.csv.gz")
    e = early_prices(mk, px)
    print(f"N1 | mercados: {len(mk)} | con precio temprano: {e['token'].nunique()}")
    # Calibración del precio temprano (diagnóstico)
    for k in (1, 24):
        s = e[e["k"] == k]
        b = pd.cut(s["p"], [0, .1, .3, .5, .7, .9, 1])
        cal = s.groupby(b, observed=True).agg(n=("won0", "size"), precio=("p", "mean"), gano=("won0", "mean"))
        print(f"calibración a {k}h:\n{cal.round(3).to_string()}")
    yes = e[e["outcome0"].str.lower() == "yes"]
    print(f"mercados Sí/No: precio medio del Sí a 1h {yes[yes.k==1]['p'].mean():.3f} vs frecuencia real {yes[yes.k==1]['won0'].mean():.3f}")
    cfgs = {}
    for k in KS:
        for rule in ("no_yes", "extremo", "contra"):
            cfgs[f"{k}h {rule}"] = trades(e[e["k"] == k], rule, 0.02)
    tab, w = evaluate(cfgs, "N1")
    show(tab)
    if w is None:
        print("N1: ninguna configuración pasa entrenamiento + validación.")
        return
    cfg = w["config"]
    k, rule = int(cfg.split("h")[0]), cfg.split()[1]
    print(f"N1 candidata: {cfg} | holdout {w['hold_media%']:.2f}% t={w['hold_t']:.2f} k={w['hold_k']}")
    tr3 = trades(e[e["k"] == k], rule, 0.03)
    sp = splits(tr3["time"])
    s3 = cluster_stats(tr3.loc[sp["hold"], "ret"], tr3.loc[sp["hold"], "cluster"])
    print(f"  con 3 centavos: holdout {s3['mean']*100:.2f}% t={s3['t']:.2f} | días hasta resolver (mediana): {tr3['dias'].median():.0f}")
    ok = w["hold_media%"] >= 3 and w["hold_t"] >= 2 and s3["mean"] > 0
    print("N1 VALE LA PENA" if ok else "N1: no alcanza el umbral (>=3% por apuesta, t>=2, positivo con 3c).")


if __name__ == "__main__":
    main(*(sys.argv[1:]))
