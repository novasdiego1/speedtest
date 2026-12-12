#!/usr/bin/env python3
"""NR1 (reporte): arbitraje de conjunto completo en eventos negRisk de Polymarket, con libros en vivo (negrisk_recorder.py).

  python nr1_report.py ../data10/negrisk2

Criterio fijado ANTES de ver datos: hay algo ejecutable si hay >= 20 episodios distintos (evento-direccion) con ganancia >= 2c por conjunto,
tamano >= 20 conjuntos, que duren >= 2 ciclos seguidos (ciclos separados <= 150 s), y rendimiento anualizado mediano >= 15% sobre el capital
inmovilizado hasta el cierre del evento. Cada evento tipo A o B cuenta una vez por episodio.
"""
import glob
import sys

import numpy as np
import pandas as pd

EDGE, SIZE, MIN_CYC, MIN_EP, MIN_ANN, GAP = 0.02, 20, 2, 20, 0.15, 150


def episodes(df):
    out = []
    for side in ("A", "B"):
        d = df[(df[f"edge{side}"] >= EDGE) & (df[f"size{side}"] >= SIZE)].sort_values(["slug", "ts"])
        for slug, g in d.groupby("slug"):
            ts = g["ts"].values
            start = 0
            for i in range(1, len(ts) + 1):
                if i == len(ts) or ts[i] - ts[i - 1] > GAP:
                    seg = g.iloc[start:i]
                    if len(seg) >= MIN_CYC:
                        r = seg.loc[seg[f"edge{side}"].idxmax()]
                        n = r["n"]
                        cost = (1 - r["edgeA"]) if side == "A" else ((n - 1) - r["edgeB"])
                        days = r["dias_cierre"]
                        ann = (r[f"edge{side}"] / cost) * (365 / max(days, 1)) if days == days and days is not None else np.nan
                        out.append(dict(slug=slug, lado=side, ciclos=len(seg), edge=r[f"edge{side}"], tam=r[f"size{side}"], n=int(n), dias=days, anual=ann, vol=r["vol"]))
                    start = i
    return pd.DataFrame(out)


def main(path):
    fs = sorted(glob.glob(f"{path}/negrisk_s*.csv.gz"))
    cf = sorted(glob.glob(f"{path}/negrisk_cycles_s*.csv"))
    if not fs or not cf:
        print("sin datos")
        return
    df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    cy = pd.concat([pd.read_csv(f) for f in cf], ignore_index=True)
    horas = (cy["ts"].max() - cy["ts"].min()) / 3600
    print(f"ciclos {len(cy)} en {horas:.1f} h | eventos medios {cy['eventos'].mean():.0f} | con libros completos {cy['eventos_ok'].mean():.0f} | "
          f"mejor ganancia A: mediana {cy['mejor_A'].median():+.3f}, max {cy['mejor_A'].max():+.3f} | B: mediana {cy['mejor_B'].median():+.3f}, max {cy['mejor_B'].max():+.3f}")
    for side in ("A", "B"):
        d = df[df[f"edge{side}"] >= EDGE]
        print(f"  lado {side}: filas con ganancia >= 2c: {len(d)} | eventos distintos {d['slug'].nunique()} | con tamano >= {SIZE}: {(d[f'size{side}'] >= SIZE).sum()}")
    ep = episodes(df)
    if ep.empty:
        print("episodios que cumplen el criterio: 0")
        print("VEREDICTO: no hay nada ejecutable en lo registrado")
        return
    print(f"episodios que cumplen (>= {MIN_CYC} ciclos): {len(ep)} | eventos distintos {ep['slug'].nunique()} | rendimiento anual mediano {ep['anual'].median():.0%}")
    print(ep.sort_values("anual", ascending=False).head(10).round(3).to_string(index=False))
    ok = len(ep) >= MIN_EP and ep["anual"].median() >= MIN_ANN
    print("VEREDICTO:", "HAY candidatos: revisar a mano cada evento (no exhaustivo, comisiones, fecha de cierre) antes de creerlo" if ok else "no alcanza el criterio")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "../data10/negrisk2")
