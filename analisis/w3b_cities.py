"""W3b: rangos de temperatura que el METAR ya volvió imposibles ('dead') o seguros ('sure'), en MUCHAS ciudades de Polymarket.

Extiende W3 (solo Madrid: 15 compras en 13 días, 100% aciertos, no llegó al mínimo de 30 compras/20 días). Las reglas son las de W3,
sin cambios, escritas ANTES de bajar los datos de las otras ciudades:

REGLAS FIJADAS ANTES DE VER RESULTADOS
  - Muestra: eventos 'Highest temperature in <ciudad>' del 2026-09-14 al último día resuelto, con todos los rangos resueltos
    (exactamente un ganador y >= 5 rangos). Ciudades: todas las que el recolector (collect7_cities.py) encuentre con estación METAR.
  - Observaciones: METAR de IEM, SIN los reportes SPECI (el texto de resolución de Polymarket dice que un SPECI no cuenta; corrección
    hecha antes de ver resultados). En muchas estaciones solo hay hh:00, lo que SUBESTIMA la máxima, así que 'imposible' lo es de verdad. Un METAR válido a las hh:mm se conoce a las hh:mm+10. Día local de la estación. >= 8 observaciones.
  - Máxima M = entero de °C redondeado. Rangos en °F: se usa la cota inferior segura de la máxima en °F = floor(1.8*(M-0.5)+32).
  - Momentos de decisión: cada hora en punto, 13:00 a 21:00 hora local.
  - Precio: último punto de la API v2 cuyo intervalo ya terminó y cuyo sello tiene <= 30 min.
  - dead = rango '<=k', 'k' o 'a-b' con tope < M -> comprar "No" (ganancia esperada q - costo).
    sure = rango '>=k' con k <= M -> comprar "Sí" (ganancia esperada 1 - q - costo). (La familia 'locked' de W3 NO se repite: perdió.)
  - Una sola compra por día, ciudad y rango (la primera hora que cumple). Retorno = pago / precio - 1, pago según lo que resolvió Polymarket.
  - Costo 1, 2 o 3 centavos sobre el precio; umbral de ventaja neta 1, 2 o 3 centavos. Se informa TODA la tabla (no se escoge ganadora).
  - Clúster: por FECHA del evento (todas las ciudades del mismo día juntas; más conservador que por ciudad-día).
  - VALE LA PENA (pasar a paper trading con libro de órdenes) solo si, con todas las ciudades juntas, costo 2c y umbral 1c, una familia da
    >= 30 compras en >= 20 días, retorno medio >= 1% por compra con t >= 2 y ninguna pérdida mayor a 10 veces la ganancia media por compra.
  - Se informa además, sin que cuente para el veredicto: por unidad (°C/°F), por ciudad, compras por día, qué parte de las compras seguía
    disponible en el siguiente punto de precio ('persistente'), volumen del rango y capital implícito.
  - Límite conocido: los precios son 'estado' (último/medio), no precios ejecutables; sin libro de órdenes esto es un techo.
"""
import glob
import sys

import numpy as np
import pandas as pd

import w1_weather_madrid as W
from common import cluster_stats

START = pd.Timestamp("2026-09-14")
HOURS = list(range(13, 22))
KNOWN_DELAY = 600
MIN_OBS = 8
STALE = 1800
COSTS = (0.01, 0.02, 0.03)
THETAS = (0.01, 0.02, 0.03)


def f_lower(m_c):
    return int(np.floor(1.8 * (m_c - 0.5) + 32))


def load(data):
    def cat(pat, **kw):
        fs = sorted(glob.glob(f"{data}/{pat}"))
        return pd.concat([pd.read_csv(f, **kw) for f in fs], ignore_index=True) if fs else pd.DataFrame()
    mk = cat("cities_markets_s*.csv.gz", dtype={"token0": str})
    st = cat("cities_stations_s*.csv")
    me = cat("cities_metar_iem_s*.csv.gz")
    px = cat("cities_prices_s*.csv.gz", dtype={"token": str})
    return mk, st, me, px


def obs_tables(me, st):
    out = {}
    tz = dict(zip(st["city"], st["tz"]))
    for city, g in me.dropna(subset=["tmpc"]).groupby("city"):
        z = tz.get(city)
        if not isinstance(z, str):
            continue
        g = g[~g["metar"].fillna("").str.startswith("SPECI")].copy()
        u = pd.to_datetime(g["valid"], utc=True)
        g["epoch"] = (u - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(seconds=1)
        g["day"] = u.dt.tz_convert(z).dt.tz_localize(None).dt.normalize()
        g["t"] = np.floor(g["tmpc"] + 0.5)
        out[city] = (z, g.sort_values("epoch"))
    return out


def running_max(od, t):
    known = od[od["epoch"] + KNOWN_DELAY <= t]
    return (known["t"].max(), len(known)) if len(known) >= MIN_OBS else (None, len(known))


def find(lk, tok, s):
    if tok not in lk:
        return np.nan, np.nan
    te, t, p = lk[tok]
    i = np.searchsorted(te, s, side="right") - 1
    if i < 0 or s - t[i] > STALE:
        return np.nan, np.nan
    return p[i], s - t[i]


def classify(r, M):
    """'dead' / 'sure' / None según el rango y la máxima entera M (en °C) observada."""
    if r["unit"] == "F":
        lim = f_lower(M)
        top_dead = r["hi"] is not None and r["hi"] == r["hi"] and r["hi"] < lim
        sure = r["kind"] == "ge" and r["lo"] <= lim
    else:
        top_dead = r["hi"] is not None and r["hi"] == r["hi"] and r["hi"] < M
        sure = r["kind"] == "ge" and r["lo"] <= M
    if r["kind"] in ("le", "eq", "rng") and top_dead:
        return "dead"
    if r["kind"] == "ge" and sure:
        return "sure"
    return None


def build(mk, obs, lk):
    rows = []
    mk = mk[mk["kind"].notna() & mk["won0"].notna()].copy()
    for (city, ed), g in mk.groupby(["city", "event_date"]):
        day = pd.Timestamp(ed)
        if day < START or city not in obs or len(g) < 5 or g["won0"].sum() != 1:
            continue
        z, o = obs[city]
        od = o[o["day"] == day]
        if od.empty:
            continue
        mid = day.tz_localize(z, ambiguous="NaT", nonexistent="shift_forward")
        if mid is pd.NaT:
            continue
        for h in HOURS:
            t = int((mid + pd.Timedelta(hours=h)).tz_convert("UTC").timestamp())
            M, n = running_max(od, t)
            if M is None:
                continue
            for _, r in g.iterrows():
                fam = classify(r, M)
                if fam is None:
                    continue
                q, age = find(lk, r["token0"], t)
                if q != q:
                    continue
                # ¿seguía disponible en el siguiente punto de precio? (solo informativo)
                te, tt, pp = lk[r["token0"]]
                j = np.searchsorted(te, t, side="right")
                q2 = pp[j] if j < len(pp) and te[j] - t <= 3600 else np.nan
                rows.append(dict(city=city, unit=r["unit"], day=day, h=h, fam=fam, kind=r["kind"], lo=r["lo"], hi=r["hi"], M=M, q=q, q_next=q2,
                                 age=age, won=int(r["won0"]), vol=r["volume"]))
    return pd.DataFrame(rows)


def trades(T, fam, cost, theta):
    t = T[T["fam"] == fam].sort_values(["day", "h"])
    if fam == "dead":
        price, win, edge, qn = (1 - t["q"]) + cost, 1 - t["won"], t["q"] - cost, t["q_next"]
        edge_next = qn - cost
    else:
        price, win, edge, qn = t["q"] + cost, t["won"], 1 - t["q"] - cost, t["q_next"]
        edge_next = 1 - qn - cost
    ok = (edge >= theta) & (price < 0.995)
    x = pd.DataFrame({"city": t["city"], "unit": t["unit"], "day": t["day"], "h": t["h"], "tok": t["kind"] + t["lo"].astype(str) + t["hi"].astype(str),
                      "price": price, "win": win, "edge": edge, "persist": (edge_next >= theta), "vol": t["vol"]})[ok.values]
    x = x.drop_duplicates(["city", "day", "tok"], keep="first")
    x["ret"] = x["win"] / x["price"] - 1
    return x


def table(T):
    out = []
    for fam in ("dead", "sure"):
        for cost in COSTS:
            for th in THETAS:
                x = trades(T, fam, cost, th)
                if x.empty:
                    out.append(dict(familia=fam, costo_c=cost * 100, umbral_c=th * 100, compras=0))
                    continue
                s = cluster_stats(x["ret"], x["day"].dt.strftime("%Y-%m-%d"))
                out.append(dict(familia=fam, costo_c=cost * 100, umbral_c=th * 100, compras=len(x), dias=x["day"].nunique(), ciudades=x["city"].nunique(),
                                ret_medio_pct=s["mean"] * 100, t=s["t"], aciertos=x["win"].mean(), ventaja_c=x["edge"].mean() * 100,
                                peor_pct=x["ret"].min() * 100, gan_x_acc_c=(x["win"] - x["price"]).mean() * 100))
    return pd.DataFrame(out)


def verdict(T):
    res = []
    for fam in ("dead", "sure"):
        x = trades(T, fam, 0.02, 0.01)
        if len(x) < 30 or x["day"].nunique() < 20:
            res.append((fam, False, f"{len(x)} compras en {x['day'].nunique() if len(x) else 0} días (<30 compras o <20 días)"))
            continue
        s = cluster_stats(x["ret"], x["day"].dt.strftime("%Y-%m-%d"))
        gain = (x["win"] - x["price"]).clip(lower=0).mean()
        loss_ok = (x["win"] - x["price"]).min() >= -10 * max(gain, 1e-9)
        ok = s["mean"] >= 0.01 and s["t"] >= 2 and loss_ok
        res.append((fam, ok, f"{len(x)} compras / {x['day'].nunique()} días, retorno {s['mean'] * 100:.2f}% t={s['t']:.2f}, peor pérdida {'aceptable' if loss_ok else 'DEMASIADO GRANDE'}"))
    return res


def realismo(T):
    """DIAGNÓSTICO añadido DESPUÉS de ver el veredicto formal (no cambia las reglas): ¿sobrevive la familia 'dead' cuando el precio es fino
    (eventos desde 2026-10-13, puntos de 5 min) y cuando se compra en el SIGUIENTE punto de precio (latencia de un punto)?"""
    def run(T_, cost, th, label, execute):
        t = T_[T_["fam"] == "dead"].sort_values(["day", "h"]).copy()
        t["tok"] = t["kind"] + t["lo"].astype(str) + t["hi"].astype(str)
        q = t["q"] if execute == "same" else t["q_next"]
        ok = ((q - cost) >= th) & (((1 - q) + cost) < 0.995) & q.notna()
        if execute == "next":
            ok &= ((t["q"] - cost) >= th)
        x = t[ok].drop_duplicates(["city", "day", "tok"]).copy()
        qq = x["q"] if execute == "same" else x["q_next"]
        x["ret"] = (1 - x["won"]) / ((1 - qq) + cost) - 1
        s_ = cluster_stats(x["ret"], x["day"].dt.strftime("%Y-%m-%d"))
        print(f"  {label:36s} costo {cost * 100:.0f}c umbral {th * 100:.0f}c | compras {len(x):4d} días {x['day'].nunique():3d} | "
              f"ret {s_['mean'] * 100:+7.2f}% t={s_['t']:.2f} | aciertos {(1 - x['won']).mean():.3f}")
    fine, coarse = T[T["day"] >= "2026-10-13"], T[T["day"] < "2026-10-13"]
    print("\nREALISMO (diagnóstico posterior al veredicto formal):")
    for lab, d in (("precio de 30 min (hasta 12-oct)", coarse), ("precio de 5 min (desde 13-oct)", fine)):
        run(d, 0.02, 0.01, lab + ", precio inmediato", "same")
        run(d, 0.02, 0.01, lab + ", siguiente punto", "next")
    dd = T[(T["fam"] == "dead") & (T["day"] < "2026-10-13")]
    print("  persistencia (el rango imposible seguía caro en el siguiente punto): "
          f"30 min {((dd['q_next'] - 0.02) >= 0.01).mean() / max(((dd['q'] - 0.02) >= 0.01).mean(), 1e-9):.1%} de los casos con señal")


def selftest():
    rows = [dict(city="x", event_date="2026-11-01", kind="le", lo=None, hi=10, unit="C", token0="a", won0=0, volume=1),
            dict(city="x", event_date="2026-11-01", kind="eq", lo=11, hi=11, unit="C", token0="b", won0=0, volume=1),
            dict(city="x", event_date="2026-11-01", kind="eq", lo=12, hi=12, unit="C", token0="c", won0=1, volume=1),
            dict(city="x", event_date="2026-11-01", kind="eq", lo=13, hi=13, unit="C", token0="d", won0=0, volume=1),
            dict(city="x", event_date="2026-11-01", kind="ge", lo=14, hi=None, unit="C", token0="e", won0=0, volume=1)]
    r = pd.DataFrame(rows)
    assert [classify(x, 12) for _, x in r.iterrows()] == ["dead", "dead", None, None, None]
    assert classify(pd.Series(dict(kind="ge", lo=12, hi=None, unit="C")), 12) == "sure"
    f = pd.Series(dict(kind="rng", lo=50, hi=51, unit="F"))      # M=14C -> max F >= floor(1.8*13.5+32)=56
    assert classify(f, 14) == "dead" and classify(pd.Series(dict(kind="rng", lo=56, hi=57, unit="F")), 14) is None
    assert f_lower(14) == 56
    od = pd.DataFrame({"epoch": np.arange(10) * 3600, "t": np.arange(10, 20.0)})
    assert running_max(od, 9 * 3600 + 599)[0] == 18 and running_max(od, 9 * 3600 + 600)[0] == 19
    assert running_max(od, 5 * 3600)[0] is None
    print("OK: autopruebas de W3b")


def main(data="../data7/weather_cities"):
    selftest()
    mk, st, me, px = load(data)
    obs = obs_tables(me, st)
    lk = W.price_lookup(px)
    T = build(mk, obs, lk)
    ncity = mk["city"].nunique()
    res = mk[mk["won0"].notna()]
    print(f"W3b | ciudades con mercados {ncity}, con METAR+zona {len(obs)} | eventos resueltos desde {START:%Y-%m-%d}: "
          f"{res[res['event_date'] >= START.strftime('%Y-%m-%d')].groupby(['city', 'event_date']).ngroups} | filas candidatas {len(T)}")
    if T.empty:
        print("sin filas candidatas")
        return None, None
    bad_dead = int(((T["fam"] == "dead") & (T["won"] == 1)).sum())
    bad_sure = int(((T["fam"] == "sure") & (T["won"] == 0)).sum())
    print(f"consistencia: 'imposibles' que ganaron = {bad_dead} de {int((T['fam'] == 'dead').sum())}; 'seguros' que perdieron = {bad_sure} de {int((T['fam'] == 'sure').sum())}")
    for fam in ("dead", "sure"):
        f = T[T["fam"] == fam]
        if f.empty:
            continue
        e = f["q"] if fam == "dead" else 1 - f["q"]
        print(f"  {fam}: filas={len(f)} | q medio {f['q'].mean():.4f} | ventaja bruta media {e.mean():+.4f} | q>=2c {(f['q'] >= .02).mean():.2%} | q>=5c {(f['q'] >= .05).mean():.2%}")
    R = table(T)
    print("\nTabla completa (todas las ciudades):")
    print(R.round(2).to_string(index=False))
    print("\nVeredicto con la configuración fijada (costo 2c, umbral 1c):")
    for fam, ok, msg in verdict(T):
        print(f"  {fam}: {'VALE LA PENA (paper trading)' if ok else 'no alcanza'} | {msg}")
    for fam in ("dead", "sure"):
        x = trades(T, fam, 0.02, 0.01)
        if x.empty:
            continue
        print(f"\n[{fam}] costo 2c, umbral 1c: por unidad")
        print(x.groupby("unit").agg(compras=("ret", "size"), dias=("day", "nunique"), ret_medio=("ret", "mean"), aciertos=("win", "mean")).round(3).to_string())
        print(f"[{fam}] persistentes (el siguiente punto aún cumple): {x['persist'].mean():.0%} | compras por día (media sobre días con alguna): "
              f"{x.groupby('day').size().mean():.2f} | volumen mediano del rango ${x['vol'].median():,.0f}")
        print(x.groupby("city").agg(compras=("ret", "size"), ret_medio=("ret", "mean"), ganancia_c_x_acc=("edge", lambda e: e.mean() * 100)).sort_values("compras", ascending=False).head(12).round(3).to_string())
    realismo(T)
    return T, R


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--selftest":
        selftest()
    else:
        main(*(sys.argv[1:]))
