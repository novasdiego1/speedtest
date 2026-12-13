#!/usr/bin/env python3
"""INC1: ¿la boveda HLP de Hyperliquid es una opcion de ingreso pasivo que valga la pena? (descripcion, no es backtest de una regla)

Datos: data11/income/hl_vault_<HLP>.json (vaultDetails, periodo allTime; recolector income_scan.py).
Retorno por punto = (pnl_t - pnl_{t-1}) / valor_de_cuenta_{t-1} (los depositos/retiros mueven el valor pero no el pnl). Indice = producto de (1+r).
Criterio fijado ANTES de calcular (con el apr actual de 3.9% que ya mostraba la API a la vista):
  vale la pena probarla con dinero real pequeno solo si: (1) anualizado ultimos 365 d >= 8%, (2) >= 70% de los meses positivos,
  (3) peor caida del indice <= 5% (los puntos son cada ~7-14 dias: la caida real intradia puede ser mayor), (4) anualizado ultimos 90 d >= 5%.
"""
import json
import sys

import numpy as np
import pandas as pd

HLP = "0xdfc24b077bc1425ad1dea75bcb6f8158e10df303"


def series(path, period="allTime"):
    d = json.load(open(path))
    blk = dict(d["portfolio"])[period]
    v = pd.Series({pd.to_datetime(t, unit="ms"): float(x) for t, x in blk["accountValueHistory"]})
    p = pd.Series({pd.to_datetime(t, unit="ms"): float(x) for t, x in blk["pnlHistory"]})
    df = pd.DataFrame({"v": v, "pnl": p}).sort_index()
    df["r"] = df["pnl"].diff() / df["v"].shift(1)
    df["dt_d"] = df.index.to_series().diff().dt.total_seconds() / 86400
    df = df[df["v"].shift(1) >= 2e6].dropna()   # al inicio la boveda tenia ~0 de valor: el retorno por punto no tiene sentido
    df["idx"] = (1 + df["r"]).cumprod()
    return df


def stats(df, label):
    days = (df.index[-1] - df.index[0]).total_seconds() / 86400
    idx = (1 + df["r"]).cumprod()      # reindexado al inicio del tramo
    tot = idx.iloc[-1] - 1
    ann = (1 + tot) ** (365 / max(days, 1)) - 1
    dd = (idx / idx.cummax().clip(lower=1.0) - 1).min()
    m = idx.resample("MS").last().pct_change().dropna()
    print(f"  {label}: {df.index[0].date()} -> {df.index[-1].date()} ({days:.0f} d, {len(df)} puntos) | retorno total {tot:+.1%} | anualizado {ann:+.1%} | peor caida {dd:.1%} | meses positivos {(m > 0).mean():.0%} de {len(m)}")
    return ann, dd, (m > 0).mean(), len(m)


def main(path):
    df = series(path)
    print(f"INC1 HLP | puntos {len(df)} | separacion mediana {df['dt_d'].median():.1f} d | valor de cuenta actual ${df['v'].iloc[-1] / 1e6:.0f}M")
    a_all, dd_all, pm_all, nm = stats(df, "toda la historia")
    last = df[df.index >= df.index[-1] - pd.Timedelta(days=365)]
    a365, _, pm365, _ = stats(last, "ultimos 365 d")
    last90 = df[df.index >= df.index[-1] - pd.Timedelta(days=90)]
    a90, _, _, _ = stats(last90, "ultimos 90 d")
    last30 = df[df.index >= df.index[-1] - pd.Timedelta(days=30)]
    stats(last30, "ultimos 30 d")
    yr = df["idx"].resample("YS").last().pct_change().dropna()
    print("  por ano:", {k.year: f"{v:+.1%}" for k, v in yr.items()})
    worst = df.sort_values("r").head(4)
    print("  peores periodos:", [(i.date().isoformat(), f"{r:+.2%}") for i, r in zip(worst.index, worst["r"])])
    ok = a365 >= 0.08 and pm365 >= 0.70 and dd_all >= -0.05 and a90 >= 0.05
    print(f"  criterios: 365d>=8% {'SI' if a365 >= 0.08 else 'NO'} | meses+ >=70% {'SI' if pm365 >= 0.70 else 'NO'} | caida<=5% {'SI' if dd_all >= -0.05 else 'NO'} | 90d>=5% {'SI' if a90 >= 0.05 else 'NO'}")
    print("VEREDICTO:", "vale la pena probarla con poco dinero" if ok else "no alcanza el criterio")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else f"../data11/income/hl_vault_{HLP}.json")
