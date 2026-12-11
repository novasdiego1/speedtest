"""Prueba de W1 con datos sintéticos (no baja nada de internet).

Mundo A (mercado eficiente): el precio ya es la probabilidad correcta dado el pronóstico  -> W1 NO debe encontrar ventaja.
Mundo B (mercado ingenuo):   el precio solo usa la climatología y ignora el pronóstico    -> W1 SÍ debe encontrarla.
Además prueba por separado los dos puntos donde se cuela el futuro: la calibración y el precio al decidir.

  python w1_selftest.py
"""
import contextlib
import io
import os
import sys
import tempfile

import numpy as np
import pandas as pd

import w1_weather_madrid as W

CORE = W.CORE


def make_world(world, outdir, seed=1):
    rng = np.random.default_rng(seed)
    days = pd.date_range("2024-01-01", "2026-12-10", freq="D")
    n = len(days)
    doy = days.dayofyear.values
    clim = 15 + 10 * np.sin(2 * np.pi * (doy - 110) / 365)
    a = np.zeros(n)
    for i in range(1, n):
        a[i] = 0.7 * a[i - 1] + rng.normal(0, 2.2)
    T = clim + a
    Y = np.floor(T + 0.5 + rng.normal(0, 0.3, n)).astype(int)
    c1, c2 = rng.normal(0, 1.0, n), rng.normal(0, 1.7, n)
    f1 = {m: T - 0.3 + c1 + rng.normal(0, 0.7, n) for m in CORE}
    f2 = {m: T - 0.3 + c2 + rng.normal(0, 0.9, n) for m in CORE}
    day0 = np.array([int(d.tz_localize("UTC").timestamp()) for d in days])

    # pronósticos horarios (la máxima de 08-17 UTC es el valor del día)
    om = []
    for m in CORE:
        for h in range(24):
            shape = -0.15 * np.abs(h - 14)
            om.append(pd.DataFrame({"model": m, "t": day0 + h * 3600, "temp": T + shape, "prev1": f1[m] + shape,
                                    "prev2": f2[m] + shape, "prev3": f2[m] + shape}))
    om = pd.concat(om, ignore_index=True)

    # METAR cada 30 min: el máximo del día es Y
    met = []
    for j in range(48):
        h = j / 2
        met.append(pd.DataFrame({"station": "LEMD", "valid": pd.to_datetime(day0 + j * 1800, unit="s").strftime("%Y-%m-%d %H:%M"),
                                 "tmpc": np.round(Y - 0.5 * np.abs(h - 14)).astype(float), "metar": "LEMD ..."}))
    met = pd.concat(met, ignore_index=True)

    # mercados: 11 rangos centrados en el pronóstico, desde el 19-mar-2026
    fbar1 = np.mean([f1[m] for m in CORE], axis=0)
    mk, px = [], []
    start = int(np.where(days == pd.Timestamp("2026-03-19"))[0][0])
    for i in range(start, n):
        day = days[i]
        c = int(np.round(fbar1[i] + 0.3))
        ks = np.arange(c - 5, c + 6)
        kinds = np.array(["le"] + ["eq"] * 9 + ["ge"])
        if world == "A":     # eficiente: la probabilidad correcta dado el pronóstico de L1
            q = W.probs(kinds, ks, fbar1[i] + 0.3, 1.16)
        else:                # ingenuo: solo climatología
            q = W.probs(kinds, ks, clim[i], 3.1)
        won = np.array([(kd == "eq" and Y[i] == k) or (kd == "le" and Y[i] <= k) or (kd == "ge" and Y[i] >= k) for kd, k in zip(kinds, ks)]).astype(int)
        s1 = day0[i] - 3 * 3600  # 21:00 UTC del día anterior
        for j in range(11):
            tok = f"{day:%Y%m%d}_{j}"
            mk.append({"event_date": f"{day:%Y-%m-%d}", "kind": kinds[j], "k": int(ks[j]), "token0": tok, "won0": float(won[j]),
                       "closed": True, "volume": 5000.0, "src": "metar"})
            # API v2: buckets de 3 h sellados al INICIO; el precio es el del CIERRE del bucket (el peor caso para mirar el futuro)
            ts_ = np.arange(day0[i] - 4 * 86400, day0[i] + 86400, 10800)
            tc = ts_ + 10800
            p = np.where(tc <= s1 + 60, q[j] + rng.normal(0, 0.002, len(ts_)), 0)
            drift = np.clip((tc - s1) / (day0[i] + 20 * 3600 - s1), 0, 1)        # después de decidir, la noticia llega
            p = np.where(tc > s1 + 60, (1 - drift) * q[j] + drift * won[j], p)
            px.append(pd.DataFrame({"token": tok, "t": ts_, "p": np.clip(p, 0.001, 0.999), "res": 10800}))
    os.makedirs(outdir, exist_ok=True)
    pd.DataFrame(mk).to_csv(f"{outdir}/pm_markets.csv.gz", index=False)
    pd.concat(px).to_csv(f"{outdir}/pm_prices.csv.gz", index=False)
    om.to_csv(f"{outdir}/om_prev.csv.gz", index=False)
    met.to_csv(f"{outdir}/lemd_metar.csv.gz", index=False)


def run(world):
    with tempfile.TemporaryDirectory() as d:
        make_world(world, d)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            W.main(d)
    return buf.getvalue()


def test_no_future():
    # calibración: un valor extremo en el último día NO conocido no puede mover sesgo ni sigma
    idx = pd.date_range("2026-01-01", periods=100, freq="D")
    rng = np.random.default_rng(0)
    f = pd.Series(10 + rng.normal(0, 2, 100), index=idx)
    y = f + 0.5 + rng.normal(0, 1, 100)
    pairs = pd.DataFrame({"f": f, "y": y})
    day = idx[80]
    base = W.calibrate(pairs, day, 2)
    bad = pairs.copy()
    bad.loc[idx[79], "y"] += 50           # día D-1: no se conoce al decidir en L1
    bad.loc[idx[80], "y"] += 50           # el propio día
    assert W.calibrate(bad, day, 2) == base, "la calibración usa días que aún no se conocían"
    bad2 = pairs.copy()
    bad2.loc[idx[78], "y"] += 50          # día D-2: sí se conoce
    assert W.calibrate(bad2, day, 2) != base
    # precio: cada punto describe [t, t+res]; un bucket que cierra DESPUES de decidir no puede usarse; el sello (inicio) no puede tener >3 h
    s = (1_800_000_000 // 86400) * 86400 + 21 * 3600
    px = pd.DataFrame({"token": ["a"] * 3, "t": [s - 6 * 3600, s - 3 * 3600, s], "p": [0.1, 0.2, 0.9], "res": [10800] * 3})
    lk = W.price_lookup(px)
    assert W.price_at(lk, "a", s) == 0.2, "debe usar el bucket [s-3h, s) que cierra justo al decidir"
    assert np.isnan(W.price_at(lk, "a", s - 100)), "a las 20:58 el bucket [15:00,18:00) ya tiene sello de >3 h y el de [18:00,21:00) no termino"
    assert np.isnan(W.price_at(lk, "a", s + 3600)), "una hora despues, el sello del bucket usable (18:00) ya tiene 4 h"
    assert np.isnan(W.price_at(lk, "a", s - 10 * 3600)) and np.isnan(W.price_at(lk, "zz", s))
    px5 = pd.DataFrame({"token": ["c"] * 3, "t": [s - 600, s - 300, s], "p": [0.30, 0.35, 0.99], "res": [300] * 3})
    assert W.price_at(W.price_lookup(px5), "c", s) == 0.35 and W.price_find(W.price_lookup(px5), "c", s)[1] == 300
    px0 = pd.DataFrame({"token": ["b"] * 2, "t": [s - 3600, s + 60], "p": [0.4, 0.8], "res": [0, 0]})   # operaciones reales (res=0)
    assert W.price_at(W.price_lookup(px0), "b", s) == 0.4
    # probabilidades: suman 1
    kinds, ks = np.array(["le"] + ["eq"] * 9 + ["ge"]), np.arange(5, 16)
    assert abs(W.probs(kinds, ks, 10.2, 1.3).sum() - 1) < 1e-12
    print("OK: sin futuro en calibración ni en precios; las probabilidades suman 1")


if __name__ == "__main__":
    test_no_future()
    for world in ("A", "B"):
        out = run(world)
        print(f"\n===== MUNDO {world} =====")
        print(out[-1800:])
        ok_line = "W1 VALE LA PENA" in out
        if world == "A":
            assert not ok_line, "Mundo A (sin ventaja): W1 dice que vale la pena -> hay un error"
            print("-> Mundo A: correcto, no encuentra ventaja")
        else:
            assert ok_line, "Mundo B (mercado ingenuo): W1 no encontró la ventaja -> hay un error"
            print("-> Mundo B: correcto, encuentra la ventaja")
    print("\nSELFTEST OK")
