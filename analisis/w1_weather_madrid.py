"""W1: ¿el mercado 'Highest temperature in Madrid on <día>?' de Polymarket ignora lo que dicen los modelos?

Idea: la máxima del día en Barajas (LEMD) se puede pronosticar con ECMWF/GFS/ICON. Se arma una distribución
para esa máxima y se compra el rango cuando (probabilidad del modelo - precio) supera un umbral.

REGLAS FIJADAS ANTES DE VER RESULTADOS (no se tocan después):
  - Verdad para calibrar el modelo: máxima del día en los METAR de rutina de LEMD (NOAA ISD: incluye los de hh:30; IEM solo trae
    los de hh:00 y coincidía apenas 89.5% con Polymarket), día local de Madrid, entero. Se valida contra el rango que Polymarket
    resolvió; el pago de cada apuesta SIEMPRE usa lo que resolvió Polymarket.
  - Pronóstico: media de ECMWF IFS, GFS e ICON de la corrida de hace 1 día (L1) o 2 días (L2), Open-Meteo
    Previous Runs, máximo de las 08-17 UTC (así solo usa corridas ya publicadas al momento de decidir).
  - Momento de decidir: L1 = 21:00 UTC del día anterior; L2 = 21:00 UTC de dos días antes.
    Precio = último punto de la API v2 de Polymarket cuyo intervalo YA TERMINÓ (t + resolución <= momento) y cuyo sello
    (inicio del bucket) tiene a lo sumo 3 h de antigüedad. El endpoint viejo fue retirado; la serie nueva sella cada punto al
    INICIO del bucket y su precio coincide con el de la serie de 1 minuto en ese instante (verificado en 3 800 buckets recientes).
    Rangos o suma de precios raros -> se descarta el día.
  - Distribución: Normal(media + sesgo, sigma) con continuidad por rango. Sesgo y sigma de los últimos 60 días
    con verdad conocida en ese momento (mín 30 días; sigma >= 0.8). Nada del futuro.
  - Costo: 1 centavo sobre el precio (se prueba 2 y 3 solo para la ganadora). No se compra por debajo de 5 centavos.
  - 36 configuraciones: pronóstico {L1,L2} x lado {sí,no,ambos} x ventaja neta mínima {5,10,15 centavos}
    x selección {todos los rangos, solo el mejor del día}.
  - Evaluación: common.evaluate (50/20/30, clúster por día). El holdout solo se mira para la ganadora.
  - VALE LA PENA solo si pasa holdout (t>=1.65) Y deja >=3% por apuesta con t>=2 Y sigue positivo con 3 centavos.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.special import ndtr

from common import MIN_CLUSTERS, cluster_stats, evaluate, holdout_pass, show, splits

H, D = 3600, 86400
CORE = ["ecmwf_ifs025", "gfs_seamless", "icon_seamless"]
WIN, MIN_TRAIN, SIGMA_MIN = 60, 30, 0.8
COST, PMIN, STALE, TOL = 0.01, 0.05, 3 * H, 0
S_HOUR = 21
MIN_REPORTS = 20  # LEMD publica METAR cada hora (24 al día)
FC_HOURS = list(range(8, 18))
LEADS = {"L1": 1, "L2": 2}
SIDES = ("yes", "no", "both")
THETAS = (0.05, 0.10, 0.15)
SELS = ("all", "top1")
TZ = "Europe/Madrid"


# --------------------------------------------------------------------------- datos

def local_day(utc):
    return utc.dt.tz_convert(TZ).dt.tz_localize(None).dt.normalize()


def load(data):
    isd = f"{data}/isd_lemd.csv.gz"
    return (pd.read_csv(f"{data}/pm_markets.csv.gz"), pd.read_csv(f"{data}/pm_prices.csv.gz"),
            pd.read_csv(f"{data}/om_prev.csv.gz"), pd.read_csv(f"{data}/lemd_metar.csv.gz"),
            pd.read_csv(isd) if os.path.exists(isd) else None)


def isd_truth(isd, types=("FM-15",), name=None):
    """Máxima entera del día con todos los METAR (hh:00 y hh:30) de LEMD en NOAA ISD. {'local': serie, 'utc': serie}."""
    m = isd[isd["REPORT_TYPE"].astype(str).str.strip().isin(types)].dropna(subset=["tmpc"]).copy()
    m["utc"] = pd.to_datetime(m["DATE"], utc=True)
    m = m.drop_duplicates(subset=["utc"])
    out = {}
    for nm, key in (("local", local_day(m["utc"])), ("utc", m["utc"].dt.tz_localize(None).dt.normalize())):
        g = m.groupby(key)["tmpc"].agg(["max", "count"])
        out[nm] = np.floor(g[g["count"] >= MIN_REPORTS]["max"] + 0.5)
    return out


def metar_truth(me):
    """Máxima entera del día con los METAR de rutina. Devuelve {'local': serie, 'utc': serie}."""
    m = me.dropna(subset=["tmpc"]).copy()
    m["utc"] = pd.to_datetime(m["valid"], utc=True)
    out = {}
    for name, key in (("local", local_day(m["utc"])), ("utc", m["utc"].dt.tz_localize(None).dt.normalize())):
        g = m.groupby(key)["tmpc"].agg(["max", "count"])
        out[name] = np.floor(g[g["count"] >= MIN_REPORTS]["max"] + 0.5)
    return out


def valid_partition(g):
    kinds, ks = g["kind"].tolist(), g["k"].astype(int).tolist()
    if len(g) < 5 or kinds[0] != "le" or kinds[-1] != "ge" or any(x != "eq" for x in kinds[1:-1]):
        return False
    mid = ks[1:-1]
    return all(b - a == 1 for a, b in zip(mid, mid[1:])) and ks[0] == mid[0] - 1 and ks[-1] == mid[-1] + 1


def resolved_events(mk):
    """Eventos con rangos completos y exactamente un ganador."""
    r = mk[mk["won0"].notna() & mk["kind"].notna()].copy()
    r["k"] = r["k"].astype(int)
    ev = {}
    for d, g in r.groupby("event_date"):
        g = g.sort_values("k")
        if g["won0"].sum() == 1 and valid_partition(g):
            ev[pd.Timestamp(d)] = g
    return ev


def poly_matches(ev, y):
    ok = []
    for day, g in ev.items():
        if day not in y.index:
            continue
        w = g[g["won0"] == 1].iloc[0]
        v = y[day]
        ok.append((w["kind"] == "eq" and v == w["k"]) or (w["kind"] == "le" and v <= w["k"]) or (w["kind"] == "ge" and v >= w["k"]))
    return (np.mean(ok) if ok else np.nan), len(ok)


def forecasts(om):
    """Máxima pronosticada (media de los 3 modelos), por día local y antigüedad de la corrida."""
    om = om[om["model"].isin(CORE)].copy()
    utc = pd.to_datetime(om["t"], unit="s", utc=True)
    om["day"] = local_day(utc)
    om = om[utc.dt.hour.isin(FC_HOURS).values]
    res = {}
    for lead in (1, 2):
        g = om.groupby(["model", "day"])[f"prev{lead}"].agg(["max", "count"])
        g = g[g["count"] == len(FC_HOURS)]["max"].unstack("model")
        res[lead] = g.dropna(subset=CORE).mean(axis=1) if set(CORE) <= set(g.columns) else pd.Series(dtype=float)
    return res


def calibrate(pairs, day, lag):
    """Sesgo y sigma con los últimos WIN días cuya verdad ya se conocía al decidir."""
    hi = day - pd.Timedelta(days=lag)
    lo = hi - pd.Timedelta(days=WIN - 1)
    r = pairs.loc[lo:hi]
    if len(r) < MIN_TRAIN:
        return None
    e = r["y"] - r["f"]
    return e.mean(), max(e.std(ddof=1), SIGMA_MIN)


def probs(kinds, ks, mu, sigma):
    ks = np.asarray(ks, float)
    le = ndtr((ks + 0.5 - mu) / sigma)
    lo = ndtr((ks - 0.5 - mu) / sigma)
    return np.where(kinds == "le", le, np.where(kinds == "ge", 1 - lo, le - lo))


def price_lookup(px):
    """Cada punto describe el intervalo [t, t+res] (res = resolution_seconds; 0 = operación real). Solo se conoce al terminar."""
    px = px.dropna(subset=["p"]).copy()
    px["te"] = px["t"] + px["res"].fillna(0).clip(lower=0)
    px = px.sort_values(["token", "te"])
    return {tok: (g["te"].values, g["t"].values, g["p"].values) for tok, g in px.groupby("token")}


def price_find(lk, tok, s):
    """(precio, antigüedad en s) del último punto cuyo intervalo terminó <= s; NaN si no hay o su sello tiene más de 3 h."""
    if tok not in lk:
        return np.nan, np.nan
    te, t, p = lk[tok]
    i = np.searchsorted(te, s + TOL, side="right") - 1
    if i < 0 or s - t[i] > STALE:
        return np.nan, np.nan
    return p[i], s - t[i]


def price_at(lk, tok, s):
    return price_find(lk, tok, s)[0]


def build_table(ev, lk, fb, y):
    """Una fila por rango: probabilidad del modelo, precio del mercado al decidir y resultado."""
    pairs = {l: pd.DataFrame({"f": fb[l], "y": y}).dropna().sort_index() for l in (1, 2)}
    rows, skipped = [], {"sin pronóstico": 0, "sin calibración": 0, "precios": 0}
    for day, g in ev.items():
        for name, lead in LEADS.items():
            f = fb[lead].get(day, np.nan)
            if not f == f:
                skipped["sin pronóstico"] += 1
                continue
            cal = calibrate(pairs[lead], day, lead + 1)
            if cal is None:
                skipped["sin calibración"] += 1
                continue
            bias, sigma = cal
            s = int((day.tz_localize("UTC") - pd.Timedelta(days=lead) + pd.Timedelta(hours=S_HOUR)).timestamp())
            qa = np.array([price_find(lk, t, s) for t in g["token0"]])
            q, age = qa[:, 0], qa[:, 1]
            if np.isnan(q).any() or not 0.85 <= q.sum() <= 1.25:
                skipped["precios"] += 1
                continue
            p = probs(g["kind"].values, g["k"].values, f + bias, sigma)
            rows.append(pd.DataFrame({"day": day, "lead": name, "S": s, "token": g["token0"].values, "kind": g["kind"].values,
                                      "k": g["k"].values, "p": p, "q": q, "won0": g["won0"].values.astype(int),
                                      "mu": f + bias, "sigma": sigma, "vol": g["volume"].values, "age": age.max()}))
    B = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    return B, skipped


# --------------------------------------------------------------------------- apuestas

def make_trades(B, lead, side, theta, sel, cost=COST):
    b = B[B["lead"] == lead]
    parts = []
    if side in ("yes", "both"):
        price = b["q"] + cost
        net = b["p"] - price
        ok = ((b["q"] >= PMIN) & (price < 0.99) & (net >= theta)).values
        parts.append(pd.DataFrame({"S": b["S"], "day": b["day"], "price": price, "net": net, "win": b["won0"]})[ok])
    if side in ("no", "both"):
        price = (1 - b["q"]) + cost
        net = (1 - b["p"]) - price
        ok = (((1 - b["q"]) >= PMIN) & (price < 0.99) & (net >= theta)).values
        parts.append(pd.DataFrame({"S": b["S"], "day": b["day"], "price": price, "net": net, "win": 1 - b["won0"]})[ok])
    t = pd.concat(parts) if parts else pd.DataFrame()
    if t.empty:
        return pd.DataFrame(columns=["time", "ret", "cluster", "price", "win"])
    if sel == "top1":
        t = t.sort_values("net", ascending=False).groupby("day").head(1)
    return pd.DataFrame({"time": t["S"].values, "ret": (t["win"] / t["price"] - 1).values,
                         "cluster": t["day"].dt.strftime("%Y-%m-%d").values, "price": t["price"].values, "win": t["win"].values})


def all_configs(B, cost=COST):
    cfgs = {}
    for lead in LEADS:
        for side in SIDES:
            for th in THETAS:
                for sel in SELS:
                    cfgs[f"{lead} {side} ventaja>={int(th * 100)}c {sel}"] = make_trades(B, lead, side, th, sel, cost)
    return cfgs


def parse_cfg(name):
    lead, side, th, sel = name.split()
    return lead, side, int(th.split(">=")[1].rstrip("c")) / 100, sel


# --------------------------------------------------------------------------- diagnósticos (solo entrenamiento y validación)

def diagnostics(B):
    rows = []
    for (lead, day), g in B.groupby(["lead", "day"]):
        qn = (g["q"] / g["q"].sum()).values
        w = g["won0"].values == 1
        p = g["p"].values
        rows.append({"lead": lead, "day": day, "S": g["S"].iloc[0], "fino": g["age"].iloc[0] <= H,
                     "ll_model": -np.log(np.clip(p[w][0], 1e-4, 1)), "ll_mkt": -np.log(np.clip(qn[w][0], 1e-4, 1)),
                     "tv": 0.5 * np.abs(p - qn).sum(), "hit_model": int(p.argmax() == w.argmax()),
                     "hit_mkt": int(qn.argmax() == w.argmax())})
    E = pd.DataFrame(rows)
    for lead in LEADS:
        e = E[E["lead"] == lead]
        if e.empty:
            continue
        sp = splits(e["S"].values)
        for part in ("train", "val"):
            for reg, name in ((None, "todo"), (True, "fino"), (False, "grueso")):
                s = e[sp[part]]
                if reg is not None:
                    s = s[s["fino"] == reg]
                if s.empty:
                    continue
                d = s["ll_mkt"] - s["ll_model"]  # >0: el modelo asigna más probabilidad al rango que ganó
                st = cluster_stats(d, s["day"].dt.strftime("%Y-%m-%d"))
                print(f"  {lead} {part:5s} {name:6s} días={len(s):3d} | log-loss modelo {s['ll_model'].mean():.3f} vs mercado {s['ll_mkt'].mean():.3f} "
                      f"| ventaja del modelo {st['mean']:+.3f} (t={st['t']:.2f}) | distancia modelo-mercado {s['tv'].mean():.3f} "
                      f"| acierta el rango top: modelo {s['hit_model'].mean():.2f} mercado {s['hit_mkt'].mean():.2f}")


def calibration_table(B):
    sp = splits(B["S"].values)
    b = B[sp["train"] | sp["val"]].copy()
    b["qn"] = b["q"] / b.groupby(["lead", "day"])["q"].transform("sum")
    bins = [0, .03, .08, .15, .25, .4, .6, 1]
    t = b.groupby(pd.cut(b["qn"], bins), observed=True).agg(n=("won0", "size"), precio_mercado=("qn", "mean"),
                                                            prob_modelo=("p", "mean"), gano=("won0", "mean"))
    print("Calibración (entrenamiento+validación, todos los rangos y pronósticos):")
    print(t.round(3).to_string())


# --------------------------------------------------------------------------- main

def main(data="../data5/weather_madrid"):
    mk, px, om, me, isd = load(data)
    ev = resolved_events(mk)
    print(f"W1 | mercados: {len(mk)} rangos | días resueltos completos: {len(ev)} "
          f"({min(ev):%Y-%m-%d} a {max(ev):%Y-%m-%d})" if ev else "W1 | sin días resueltos")
    if not ev:
        return
    print(f"  fuente de resolución por rango: {mk['src'].value_counts(dropna=False).to_dict()}")
    cands = {f"IEM {k}": v for k, v in metar_truth(me).items()}
    if isd is not None and len(isd):
        print(f"  ISD: {len(isd)} reportes | tipos {isd['REPORT_TYPE'].astype(str).str.strip().value_counts().head(6).to_dict()}")
        for types in (("FM-15",), ("FM-15", "FM-16")):
            for k, v in isd_truth(isd, types).items():
                cands[f"ISD {'+'.join(types)} {k}"] = v
    agree = {k: poly_matches(ev, v) for k, v in cands.items()}
    for k, (a, n) in agree.items():
        print(f"  verdad {k} coincide con el rango que resolvió Polymarket: {a:.1%} de {n} días")
    best = max(agree, key=lambda k: (round(agree[k][0], 3), "local" in k, "FM-16" not in k))
    y = cands[best]
    print(f"  verdad usada: {best} | días con >={MIN_REPORTS} reportes: {len(y)}")
    fb = forecasts(om)
    for lead, s in fb.items():
        print(f"  pronóstico L{lead}: {len(s)} días con los 3 modelos ({s.index.min():%Y-%m-%d} a {s.index.max():%Y-%m-%d})" if len(s) else f"  pronóstico L{lead}: SIN DATOS")
        if len(s):
            first = min(ev)
            e = (y - s).dropna()
            e = e[e.index < first]  # solo antes de que existan los mercados
            if len(e):
                print(f"    habilidad previa a los mercados (n={len(e)}): sesgo {e.mean():+.2f} °C | MAE {e.abs().mean():.2f} | sd {e.std():.2f}")
    lk = price_lookup(px)
    B, skipped = build_table(ev, lk, fb, y)
    print(f"  tabla de rangos: {len(B)} filas | días-pronóstico usables: {B.groupby(['lead', 'day']).ngroups if len(B) else 0} | descartados: {skipped}")
    if B.empty:
        print("W1: sin datos utilizables.")
        return
    print("Diagnóstico (solo entrenamiento y validación):")
    diagnostics(B)
    calibration_table(B)

    cfgs = all_configs(B)
    tab, w = evaluate(cfgs, "W1")
    show(tab)
    out = os.path.join(os.path.dirname(os.path.abspath(data)), "results_w1_train_val.csv")
    try:
        tab[[c for c in tab.columns if not c.startswith("hold")]].to_csv(out, index=False)
    except OSError:
        pass
    if w is None:
        print("W1: NINGUNA configuración pasa entrenamiento + validación.")
        return
    cfg = w["config"]
    print(f"W1 candidata: {cfg} | holdout media {w['hold_media%']:.2f}% t={w['hold_t']:.2f} k={w['hold_k']}")
    lead, side, th, sel = parse_cfg(cfg)
    for c in (0.01, 0.02, 0.03):
        t = make_trades(B, lead, side, th, sel, cost=c)
        sp = splits(t["time"])
        s = cluster_stats(t.loc[sp["hold"], "ret"], t.loc[sp["hold"], "cluster"])
        print(f"  costo {c * 100:.0f}c: holdout {s['mean'] * 100:.2f}% t={s['t']:.2f} k={s['k']} n={s['n']} acierto={s['hit']:.2f}")
        if c == 0.03:
            pos3 = s["mean"] > 0
    ok = holdout_pass(w) and w["hold_media%"] >= 3 and w["hold_t"] >= 2 and pos3
    print("W1 VALE LA PENA" if ok else "W1: no alcanza el umbral (holdout >=3% por apuesta con t>=2 y positivo con 3c).")


if __name__ == "__main__":
    main(*(sys.argv[1:]))
