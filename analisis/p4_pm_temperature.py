"""P4: temperatura de Polymarket como señal para cripto.

Temperatura = cambio absoluto medio de probabilidad por hora en ~4,500 mercados
de Polymarket (política, deportes, macro...), en z-score de los últimos 30 días.
"Caliente" = z > 2. Sin referirse a ningún evento concreto.

Pruebas (18 en total):
  a) dirección: ¿BTC / canasta suben o bajan en las 1/4/24h tras una hora caliente?
  b) volatilidad: ¿se mueven más de lo normal tras una hora caliente?
  c) combinación: en horas calientes, ¿el último movimiento de BTC/canasta continúa o se revierte?
"""
import numpy as np
import pandas as pd

from panel import bh, build, pval, tstat_by_day

COST = 0.001


def main():
    P = build()
    pm = P["pm"]
    hot = (pm["temp_z"] > 2).reindex(P["idx"]).fillna(False)
    sp = P["split"]
    print(f"P4 | horas calientes: {hot.sum()} de {len(hot)} ({hot.mean():.1%})")
    series = {"BTC": (P["fwd"], P["r1"]["BTC"], "BTC"), "canasta": (P["mkt_fwd"], P["r1"].mean(axis=1), None)}
    tests = []
    for name, (fw, r1, col) in series.items():
        for h in (1, 4, 24):
            f = fw[h][col] if col else fw[h]
            past_abs = f.abs().shift(h).rolling(720, min_periods=300).mean()  # volatilidad normal, causal
            vol_y = f.abs() / past_abs - 1
            tests.append((f"{name} dirección {h}h", f.where(hot), +1))
            tests.append((f"{name} volatilidad {h}h", vol_y.where(hot) - vol_y.where(~hot).rolling(720, min_periods=300).mean().shift(h), +1))
            tests.append((f"{name} continúa {h}h (caliente)", (np.sign(r1) * f).where(hot), +1))
    rows = []
    for name, x, _ in tests:
        m = (sp == "train").values
        mean, t, k = tstat_by_day(x[m].values, x[m].index.values)
        rows.append({"prueba": name, "train_media": mean, "train_t": t, "k": k, "p": pval(t)})
    res = pd.DataFrame(rows)
    res["bh"] = bh(res["p"].fillna(1).values)
    xs = dict((n, x) for n, x, _ in tests)
    for part in ("val", "hold"):
        vals = []
        for r in res.itertuples():
            x = xs[r.prueba] * np.sign(r.train_media)
            m = (sp == part).values
            mean, t, k = tstat_by_day(x[m].values, x[m].index.values)
            vals.append((mean, t))
        res[f"{part}_media"] = [v[0] for v in vals]
        res[f"{part}_t"] = [v[1] for v in vals]
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print(res[["prueba", "k", "train_media", "train_t", "bh", "val_media", "val_t", "hold_media", "hold_t"]]
              .round(4).to_string(index=False))
    print("(dirección/continúa en retorno log; volatilidad = exceso relativo sobre lo normal; val/hold ya con el signo de train)")


if __name__ == "__main__":
    main()
