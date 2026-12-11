"""G1 - Escalera Polymarket "average rental price in December 2026" (H100/H200/B200) vs modelo del promedio parcial.

Idea: el promedio de diciembre = media de los valores diarios de Ornn. Los dias ya publicados son conocidos; solo se modelan los restantes.
Comparamos el centro y la dispersion que implica el mercado (ajuste normal a la escalera) con (a) el promedio ya conocido / ultimo valor
y (b) la dispersion historica (90 dias de indice publico de Ornn, razon de varianza).
Limite honesto: 0 meses resueltos con escalera -> NO hay backtest posible; solo comparacion de calibracion y, luego, paper trading.
Uso: python analisis/g1_gpu_escalera.py   (datos: data6/gpu/ornn_history.json, poly_gpu_events.json)
"""
import json

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.stats import norm

H = json.load(open("data6/gpu/ornn_history.json"))
EV = json.load(open("data6/gpu/poly_gpu_events.json"))


def serie(g):
    d = H[g]["data"]
    t = pd.to_datetime([x["timestamp"] for x in d]).tz_convert("America/New_York").strftime("%Y-%m-%d")
    return pd.Series([x["index_value"] for x in d], index=pd.to_datetime(t))


for g, slug in (("H100 SXM", "h100"), ("H200", "h200"), ("B200", "b200")):
    s = serie(g)
    dec = s["2026-12-01":]
    r = np.log(s).diff().dropna()
    vr = {k: round(float(np.log(s).diff(k).dropna().var() / (k * r.var())), 2) for k in (5, 10, 20)}
    ev = EV[f"{slug}-average-rental-price-in-december-2026"]
    lad = sorted((float(m["question"].split("$")[-1].rstrip("?")), (float(m["bestBid"]) + float(m["bestAsk"])) / 2) for m in ev["markets"])
    K = np.array([x[0] for x in lad])
    P = np.array([x[1] for x in lad])
    w = (P > 0.03) & (P < 0.97)
    th = least_squares(lambda t: norm.sf((K[w] - t[0]) / t[1]) - P[w], [dec.mean(), 0.15]).x
    print(f"{g}: dias conocidos {len(dec)} media {dec.mean():.3f} ultimo {s.iloc[-1]:.2f} | mercado: media {th[0]:.3f} sd {th[1]:.3f}"
          f" | sd diario 90d {r.std():.3f} razon de varianza {vr}")
    if g == "H100 SXM":
        v = s.values
        R = np.array([v[i:i + 21].mean() / v[i - 10:i].mean() for i in range(10, len(v) - 20)])
        avg = (dec.sum() + 21 * R * dec.mean()) / 31
        print(f"  empirico (ventanas solapadas n={len(R)}): sd del promedio de diciembre {avg.std():.3f} (mercado {th[1]:.3f}); "
              f"centro neutral {dec.mean():.3f} -> P(>3.00)={norm.sf((3.0 - dec.mean()) / th[1]):.3f} (mercado {P[list(K).index(3.0)]:.3f})")
