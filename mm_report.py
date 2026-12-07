#!/usr/bin/env python3
"""Resumen del market making en papel: recompensas vs pérdida por llenados (selección adversa)."""
import json
import sys

import pandas as pd

D = 86400


def main(path="mm"):
    st = json.load(open(f"{path}/state.json"))
    mk = st["markets"]
    rows = []
    for k, b in st["books"].items():
        cid, var = k.split("|")
        m = mk.get(cid, {})
        mid = b.get("mid", 0) or 0
        rows.append({"variante": var, "mercado": (m.get("question") or cid)[:48], "recompensa": b["reward"],
                     "pnl_posicion": b["cash"] + b["pos"] * mid, "llenados": b["fills"], "pos": b["pos"],
                     "capital": 2 * m.get("size", 0) * mid + abs(b["pos"]) * mid, "tasa_dia": m.get("rate", 0)})
    df = pd.DataFrame(rows)
    snap = pd.read_csv(f"{path}/snap.csv")
    t0, t1 = snap["ts"].min(), snap["ts"].max()
    dias = max((t1 - t0) / D, 1e-9)
    print(f"Periodo: {pd.to_datetime(t0, unit='s'):%Y-%m-%d %H:%M} -> {pd.to_datetime(t1, unit='s'):%Y-%m-%d %H:%M} UTC "
          f"({dias*24:.1f} h) | mercados: {len(mk)}")
    for var, g in df.groupby("variante"):
        rec, pnl = g["recompensa"].sum(), g["pnl_posicion"].sum()
        cap = g["capital"].sum()
        print(f"\n[{var}] recompensa ${rec:.2f} | P&L de posiciones ${pnl:+.2f} | neto ${rec+pnl:+.2f} | llenados {int(g['llenados'].sum())}")
        print(f"  por día: recompensa ${rec/dias:.2f}, neto ${(rec+pnl)/dias:+.2f} | capital aprox ${cap:.0f} "
              f"-> {((rec+pnl)/dias*365/cap*100 if cap else float('nan')):+.0f}% anual sobre capital")
        top = g.assign(neto=g["recompensa"] + g["pnl_posicion"]).sort_values("neto")
        print("  peores:", "; ".join(f"{r.mercado} {r.neto:+.2f}" for r in top.head(3).itertuples()))
        print("  mejores:", "; ".join(f"{r.mercado} {r.neto:+.2f}" for r in top.tail(3).itertuples()))
    try:
        f = pd.read_csv(f"{path}/fills.csv")
        s = snap.sort_values("ts")
        out = []
        for r in f.itertuples():
            later = s[(s["cid"] == r.cid) & (s["variante"] == r.variante) & (s["ts"] >= r.ts + 3600)]
            if later.empty:
                continue
            mid1 = later.iloc[0]["mid"]
            sign = 1 if r.lado == "compra" else -1
            out.append(sign * (mid1 - r.precio))
        if out:
            mo = pd.Series(out)
            print(f"\nMarkout a 1h por llenado (positivo = bueno): media {mo.mean()*100:+.2f} c | mediana {mo.median()*100:+.2f} c | n={len(mo)}")
    except FileNotFoundError:
        pass


if __name__ == "__main__":
    main(*(sys.argv[1:]))
