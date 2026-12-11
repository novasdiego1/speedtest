"""Resumen del registrador en vivo de rangos imposibles (live_dead_recorder.py; datos en data8/live_dead/).

Criterio fijado ANTES de ver datos: hay algo ejecutable si, en las horas registradas, aparecen >= 20 casos distintos (ciudad-día-rango) con
costo efectivo del "No" <= 0.97 (es decir, compradores de "Sí" a >= 3c o vendedores de "No" a <= 97c), tamaño >= 20 acciones a ese precio
y que sigan igual en >= 2 ciclos seguidos (<= 100 s entre observaciones). Ganancia bruta por acción = 1 - costo; se informa aparte
el dinero implícito (tamaño x ganancia) como techo, y la hora local en que aparecen.
Es solo lectura: no hay órdenes, así que no se conoce ni la cola de espera ni el efecto de que otros bots lleguen primero.
"""
import glob
import sys

import numpy as np
import pandas as pd


def load(d):
    r = [pd.read_csv(f) for f in sorted(glob.glob(f"{d}/live_dead_s*.csv.gz"))]
    c = [pd.read_csv(f) for f in sorted(glob.glob(f"{d}/live_dead_cycles_s*.csv"))]
    return (pd.concat(r, ignore_index=True) if r else pd.DataFrame()), (pd.concat(c, ignore_index=True) if c else pd.DataFrame())


def persist_cases(rows, max_gap=100):
    """Casos distintos (ciudad, día, rango) con rachas de >= 2 observaciones consecutivas. Devuelve un DataFrame por caso."""
    out = []
    for key, g in rows.sort_values("ts").groupby(["city", "day", "bracket"]):
        ts = g["ts"].values
        run_start = 0
        best = None
        for i in range(1, len(g) + 1):
            if i == len(g) or ts[i] - ts[i - 1] > max_gap:
                if i - run_start >= 2:
                    seg = g.iloc[run_start:i]
                    best = seg if best is None or len(seg) > len(best) else best
                run_start = i
        if best is not None:
            out.append(dict(city=key[0], day=key[1], bracket=key[2], obs=len(best), costo_min=best["costo_no"].min(),
                            tam_bid=best["tam_bid_si"].max(), tam_ask=best["tam_ask_no"].max(), t0=int(best["ts"].min()), t1=int(best["ts"].max())))
    return pd.DataFrame(out)


def main(d="../data8/live_dead"):
    rows, cyc = load(d)
    if cyc.empty:
        print("sin datos")
        return
    hrs = (cyc["ts"].max() - cyc["ts"].min()) / 3600
    print(f"ciclos {len(cyc)} en {hrs:.1f} h | rangos imposibles por ciclo: media {cyc['dead'].mean():.0f}, máx {cyc['dead'].max()} | "
          f"ciclos con alguno con compradores/vendedores a costo <= 0.99: {(cyc['cheap'] > 0).mean():.1%}")
    if rows.empty:
        print("ningún rango imposible tuvo costo del No <= 0.99 en todo el registro")
        print("VEREDICTO: no hay nada ejecutable en lo registrado")
        return
    rows = rows.copy()
    rows["gan_acc"] = 1 - rows["costo_no"]
    rows["tam"] = np.where(rows["costo_no"] <= 1 - rows["bid_si"] + 1e-9, rows["tam_bid_si"], rows["tam_ask_no"].fillna(0))
    print(f"filas (rango imposible con costo <= 0.99 en un ciclo): {len(rows)} | casos distintos: {rows.groupby(['city', 'day', 'bracket']).ngroups}")
    for thr in (0.99, 0.97, 0.95, 0.90):
        x = rows[rows["costo_no"] <= thr]
        print(f"  costo <= {thr:.2f}: casos distintos {x.groupby(['city', 'day', 'bracket']).ngroups:3d} | ciudades {x['city'].nunique():2d}")
    pc = persist_cases(rows[(rows["costo_no"] <= 0.97) & (rows["tam"] >= 20)])
    n = len(pc)
    print(f"\nCasos con costo <= 0.97, tamaño >= 20 y >= 2 ciclos seguidos: {n}")
    if n:
        pc["hora_utc"] = pd.to_datetime(pc["t0"], unit="s").dt.strftime("%H:%M")
        pc["dinero_techo"] = pc[["tam_bid", "tam_ask"]].max(axis=1).clip(upper=1e9) * (1 - pc["costo_min"])
        print(pc.sort_values("dinero_techo", ascending=False).head(15).round(3).to_string(index=False))
        print(f"techo de dinero (suma tamaño x ganancia, una vez por caso): ${pc['dinero_techo'].sum():,.0f} en {hrs:.1f} h")
    print("\nVEREDICTO:", "HAY ALGO EJECUTABLE (pasar a prueba con órdenes pequeñas)" if n >= 20 else f"no alcanza ({n} < 20 casos)")


if __name__ == "__main__":
    main(*(sys.argv[1:]))
