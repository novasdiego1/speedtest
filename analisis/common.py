"""Evaluación común con reglas fijadas ANTES de mirar los resultados.

Partición cronológica: 50% entrenamiento, 20% validación, 30% holdout.
Una configuración solo se considera ganadora si:
  1. En entrenamiento: media neta > 0 y t (por clúster) >= 2.0  -> se elige la mejor.
  2. En validación:    media neta > 0 y t >= 1.65
  3. En holdout (se mira una sola vez): media neta > 0 y t >= 1.65
  y tiene al menos 30 clústeres independientes en cada tramo.
El t-stat se calcula por clúster (evento / día) para no contar varias veces lo mismo.
"""
import math

import numpy as np
import pandas as pd

MIN_CLUSTERS = 30


def cluster_stats(r, c):
    d = pd.DataFrame({"r": np.asarray(r, float), "c": np.asarray(c)}).dropna()
    if d.empty:
        return dict(n=0, k=0, mean=np.nan, t=np.nan, hit=np.nan)
    g = d.groupby("c")["r"].mean()
    k = len(g)
    m = g.mean()
    sd = g.std(ddof=1) if k > 1 else np.nan
    t = m / (sd / math.sqrt(k)) if k > 1 and sd > 0 else np.nan
    return dict(n=len(d), k=k, mean=m, t=t, hit=(d["r"] > 0).mean())


def splits(times):
    t = np.asarray(times, float)
    q1, q2 = np.quantile(t, 0.5), np.quantile(t, 0.7)
    return {"train": t <= q1, "val": (t > q1) & (t <= q2), "hold": t > q2}


def evaluate(trades_by_cfg, label):
    """trades_by_cfg: {cfg_name: DataFrame(time, ret, cluster)}. Devuelve (tabla, ganadora|None)."""
    rows = []
    for cfg, tr in trades_by_cfg.items():
        if tr is None or tr.empty:
            continue
        sp = splits(tr["time"])
        row = {"hipotesis": label, "config": cfg}
        for part in ("train", "val", "hold"):
            s = cluster_stats(tr.loc[sp[part], "ret"], tr.loc[sp[part], "cluster"])
            row.update({f"{part}_n": s["n"], f"{part}_k": s["k"], f"{part}_media%": s["mean"] * 100,
                        f"{part}_t": s["t"], f"{part}_acierto": s["hit"]})
        rows.append(row)
    tab = pd.DataFrame(rows)
    if tab.empty:
        return tab, None
    cand = tab[(tab["train_media%"] > 0) & (tab["train_t"] >= 2.0) & (tab["train_k"] >= MIN_CLUSTERS)]
    cand = cand.sort_values("train_t", ascending=False)
    winner = None
    for _, r in cand.iterrows():
        if r["val_media%"] > 0 and r["val_t"] >= 1.65 and r["val_k"] >= MIN_CLUSTERS:
            winner = r
            break
    return tab, winner


def holdout_pass(w):
    return w is not None and w["hold_media%"] > 0 and w["hold_t"] >= 1.65 and w["hold_k"] >= MIN_CLUSTERS


def show(tab, cols=None):
    cols = cols or ["config", "train_k", "train_media%", "train_t", "val_k", "val_media%", "val_t"]
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(tab[cols].round(3).to_string(index=False))
