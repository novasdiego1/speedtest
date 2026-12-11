"""F1: carry de funding delta-neutral (long spot + short perpetuo) en Hyperliquid, 20 monedas, dic-2023 a dic-2026.

Idea: cuando el funding es alto y positivo, los largos del perpetuo le pagan a los cortos. Tener spot largo y perp corto en la misma
cantidad no tiene riesgo de dirección y cobra el funding. Se prueba si, neto de costos y de la base (perp vs spot), deja un retorno
estable. NO es un patrón de predicción: es un carry estructural; lo que puede fallar es que el funding alto no dure, la base se mueva
en contra, o los costos se coman todo.

REGLAS FIJADAS ANTES DE VER RESULTADOS
  - Datos: data/funding.csv.gz (funding horario y premium de Hyperliquid) y velas horarias de Binance spot (data/candles.csv.gz).
  - Decisión diaria a las 00:00 UTC. Señal por moneda = funding medio de las últimas 168 h, anualizado (x 8760).
  - Entrada: señal >= TH_ENTRADA (10%, 20% o 30% anual) y la moneda no está en cartera. Se abren hasta 5 posiciones (las de mayor señal);
    cada una pesa 1/5 del nocional; los cupos libres rinden 0 (conservador).
  - Salida: funding medio de las últimas 72 h < 0, o 30 días de tenencia (lo que ocurra primero). Se evalúa a las 00:00 UTC.
  - PnL por posición (por unidad de nocional) = suma del funding horario cobrado entre entrada y salida
        - (premium_salida - premium_entrada)   [base: el perp corto pierde si el perp se encarece frente al spot/oráculo]
        - costo ida y vuelta (0.30% o 0.50%: spot 0.1% x2 + perp 0.045% x2 + deslizamiento).
  - Capital: nocional / (1 + 1/3) (spot pagado completo + margen del perp con apalancamiento 3x). Se informa también sobre nocional.
  - Partición temporal 50% / 20% / 30% (entrenamiento / validación / holdout). Se elige la configuración con mejor APR en entrenamiento
    (con APR>0); debe seguir positiva en validación; el holdout se mira UNA vez.
  - VALE LA PENA (paper trading en vivo) solo si en el holdout, con costo 0.50% y la configuración elegida: APR neto sobre capital >= 10%,
    positivo en >= 70% de los meses del holdout, y peor caída acumulada <= 3% del nocional.
  - Límites conocidos: la base se mide con el 'premium' de Hyperliquid (no es el precio de Binance spot); no se modela liquidación,
    riesgo de exchange ni límites de tamaño; 20 monedas grandes (sesgo de supervivencia hacia monedas que siguieron listadas).
"""
import sys

import numpy as np
import pandas as pd

H = 3600
D = 86400
ENTRADAS = (0.10, 0.20, 0.30)
COSTOS = (0.003, 0.005)
SLOTS = 5
MAX_DIAS = 30
LEV = 3.0


def load(data):
    f = pd.read_csv(f"{data}/funding.csv.gz")
    f["hour"] = (f["time"] // H) * H
    fund = f.pivot_table(index="hour", columns="coin", values="rate", aggfunc="mean").sort_index()
    prem = f.pivot_table(index="hour", columns="coin", values="premium", aggfunc="mean").sort_index()
    return fund, prem


def simulate(fund, prem, th, cost):
    """Devuelve (serie diaria de retorno sobre nocional, lista de posiciones)."""
    idx = fund.index.values
    hours168, hours72 = 168, 72
    sig7 = fund.rolling(hours168, min_periods=int(hours168 * .8)).mean() * 8760
    sig3 = fund.rolling(hours72, min_periods=int(hours72 * .8)).mean() * 8760
    days = [t for t in idx if t % D == 0]
    daily = {}
    pos, closed = {}, []
    fx = fund.fillna(0.0)
    for k, t in enumerate(days):
        # 1) cobrar el funding y la base de las posiciones abiertas durante el día anterior se hace al evaluar la salida/diario
        # salidas
        for c in list(pos):
            p = pos[c]
            held = (t - p["t0"]) / D
            if sig3.at[t, c] < 0 or held >= MAX_DIAS:
                f_sum = fx.loc[(fx.index > p["t0"]) & (fx.index <= t), c].sum()
                base = (prem.at[t, c] - p["prem0"]) if prem.at[t, c] == prem.at[t, c] else 0.0
                closed.append(dict(coin=c, t0=p["t0"], t1=t, fund=f_sum, base=-base, cost=cost, net=f_sum - base - cost))
                del pos[c]
        # entradas
        cand = sig7.loc[t].dropna()
        cand = cand[(cand >= th) & ~cand.index.isin(pos.keys())].sort_values(ascending=False)
        for c in cand.index:
            if len(pos) >= SLOTS:
                break
            p0 = prem.at[t, c]
            pos[c] = dict(t0=t, prem0=p0 if p0 == p0 else 0.0)
    # retorno diario sobre nocional: repartir el neto de cada posición uniformemente entre sus días (cada una pesa 1/SLOTS)
    ser = pd.Series(0.0, index=pd.to_datetime([d * 1 for d in days], unit="s"))
    for p in closed:
        a, b = pd.to_datetime(p["t0"], unit="s"), pd.to_datetime(p["t1"], unit="s")
        rng = ser.index[(ser.index > a) & (ser.index <= b)]
        if len(rng):
            ser.loc[rng] += p["net"] / len(rng) / SLOTS
    return ser, closed


def stats(s, label=""):
    if len(s) == 0:
        return {}
    apr_nom = s.mean() * 365
    apr_cap = apr_nom / (1 + 1 / LEV)
    eq = s.cumsum()
    dd = (eq - eq.cummax()).min()
    m = s.groupby(s.index.to_period("M")).sum()
    return dict(dias=len(s), apr_nocional=apr_nom, apr_capital=apr_cap, meses_pos=(m > 0).mean(), peor_caida=dd, peor_dia=s.min(),
                posiciones_activas=None)


def main(data="../data"):
    fund, prem = load(data)
    print(f"F1 | monedas {fund.shape[1]} | horas {len(fund)} | {pd.to_datetime(fund.index.min(), unit='s'):%Y-%m-%d} -> {pd.to_datetime(fund.index.max(), unit='s'):%Y-%m-%d}")
    ann = (fund.mean() * 8760).sort_values(ascending=False)
    print("funding medio anualizado por moneda (todo el periodo): " + ", ".join(f"{c} {v:.1%}" for c, v in ann.head(6).items()) + " ... " +
          ", ".join(f"{c} {v:.1%}" for c, v in ann.tail(3).items()))
    yr = (fund.mean(axis=1) * 8760).groupby(pd.to_datetime(fund.index, unit="s").year).mean()
    print("funding medio anualizado del conjunto por año: " + ", ".join(f"{y} {v:.1%}" for y, v in yr.items()))
    res = {}
    rows = []
    for th in ENTRADAS:
        for cost in COSTOS:
            s, closed = simulate(fund, prem, th, cost)
            n = len(s)
            cuts = [s.index[int(n * 0.5)], s.index[int(n * 0.7)]]
            parts = {"train": s[s.index <= cuts[0]], "val": s[(s.index > cuts[0]) & (s.index <= cuts[1])], "hold": s[s.index > cuts[1]]}
            res[(th, cost)] = (s, closed, parts)
            for name, part in parts.items():
                st = stats(part)
                rows.append(dict(entrada=f"{th:.0%}", costo=f"{cost:.2%}", tramo=name, dias=st["dias"], apr_nocional=st["apr_nocional"], apr_capital=st["apr_capital"],
                                 meses_pos=st["meses_pos"], peor_caida=st["peor_caida"], peor_dia=st["peor_dia"]))
            cl = pd.DataFrame(closed)
            if len(cl):
                print(f"  entrada {th:.0%} costo {cost:.2%}: {len(cl)} posiciones | neto medio por posición {cl['net'].mean():+.3%} | funding {cl['fund'].mean():+.3%} "
                      f"base {cl['base'].mean():+.3%} | duración media {((cl['t1'] - cl['t0']) / D).mean():.1f} d | % posiciones con neto>0 {(cl['net'] > 0).mean():.0%}")
    R = pd.DataFrame(rows)
    pd.options.display.float_format = "{:,.3f}".format
    print("\nTabla completa (APR = retorno anualizado simple; capital = nocional/(1+1/3)):")
    print(R.to_string(index=False))
    # selección en entrenamiento con costo 0.50%
    cand = [(th, res[(th, 0.005)][2]["train"]) for th in ENTRADAS]
    best = max(cand, key=lambda x: stats(x[1])["apr_capital"])
    th = best[0]
    tr = stats(res[(th, 0.005)][2]["train"])
    va = stats(res[(th, 0.005)][2]["val"])
    print(f"\nElegida en entrenamiento (costo 0.50%): entrada {th:.0%} | APR capital train {tr['apr_capital']:.1%} | val {va['apr_capital']:.1%}")
    if tr["apr_capital"] <= 0 or va["apr_capital"] <= 0:
        print("VEREDICTO: no pasa entrenamiento+validación; holdout sin abrir.")
        return
    ho = stats(res[(th, 0.005)][2]["hold"])
    ok = ho["apr_capital"] >= 0.10 and ho["meses_pos"] >= 0.7 and ho["peor_caida"] >= -0.03
    print(f"HOLDOUT (una vez): APR capital {ho['apr_capital']:.1%} | meses positivos {ho['meses_pos']:.0%} | peor caída {ho['peor_caida']:.2%} | peor día {ho['peor_dia']:.2%}")
    print("VEREDICTO:", "VALE LA PENA (paper trading en vivo)" if ok else "no alcanza")


if __name__ == "__main__":
    main(*(sys.argv[1:]))
