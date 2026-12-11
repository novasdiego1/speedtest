"""W3: el mismo día, ¿Polymarket tarda en descartar los rangos de temperatura que el METAR ya hizo imposibles?

Idea: la máxima del día solo puede subir. Si el METAR de hoy ya marcó M grados, un rango "<=k" o "k" con k < M no puede ganar
(se compra "No") y un rango ">=k" con k <= M ya ganó (se compra "Sí"). Tarde en el día, además, el rango que contiene a M
suele quedar fijo (se compra "Sí" si el precio es menor que la frecuencia histórica de que no suba más).

REGLAS FIJADAS ANTES DE VER RESULTADOS (no se tocan después):
  - Muestra: eventos con precios finos (30 min o 5 min), del 2026-09-14 al último día resuelto, con rangos completos.
  - Observaciones: v1 = METAR horario de IEM (solo hh:00). v2 (CORRECCIÓN DE DATOS, reglas idénticas) = METAR/SPECI completos de Ogimet
    (incluye hh:30 y especiales), porque IEM omite los hh:30 y Polymarket resuelve ~10% de los días un grado más alto (ver chequeo de verdad).
    Un METAR válido a las hh:mm se considera conocido a las hh:mm+10. Día local de Madrid. Se exigen >= 8 observaciones del día.
  - Momentos de decisión: cada hora en punto, 13:00 a 21:00 hora de Madrid.
  - Precio: último punto de la API v2 cuyo intervalo ya terminó (t + resolución <= momento) y cuyo sello tiene <= 30 min.
  - Familias:  dead   = rango "<=k"/"k" con k < M  -> comprar "No"   (ganancia esperada q - costo)
               sure   = rango ">=k" con k <= M    -> comprar "Sí"   (ganancia esperada 1 - q - costo)
               locked = desde las 17:00, el rango que contiene a M -> comprar "Sí" si p_lock(h) - q - costo >= umbral,
                        p_lock(h) = frecuencia histórica (oct-dic de 2024 y 2025, antes de la muestra) de que la máxima
                        del día NO suba después de la hora h dado M observado a esa hora (Beta(1,1)).
  - Una sola compra por día y rango (la primera hora que cumple). Retorno = pago / precio - 1; pago según lo que resolvió Polymarket.
  - Costo 1, 2 o 3 centavos por encima del precio; umbral de ventaja neta 1, 2 o 3 centavos. Se informa TODA la tabla (no se escoge ganadora).
  - VALE LA PENA (para pasar a paper trading con libro de órdenes) solo si, con costo 2c y umbral 1c, una familia da >= 30 compras
    en >= 20 días, retorno realizado medio >= 1% por compra con t >= 2 (clúster por día) y ninguna pérdida mayor a 10 veces la ganancia media.
  - Límite conocido: los precios son "estado" (último/medio), no precios ejecutables; sin libro de órdenes esto es un techo.
"""
import sys

import numpy as np
import pandas as pd

import w1_weather_madrid as W
from common import cluster_stats

TZ = "Europe/Madrid"
START = pd.Timestamp("2026-09-14")
HOURS = list(range(13, 22))
LOCK_FROM = 17
KNOWN_DELAY = 600
MIN_OBS = 8
STALE_FINE = 1800
COSTS = (0.01, 0.02, 0.03)
THETAS = (0.01, 0.02, 0.03)


def obs_table(me):
    m = me.dropna(subset=["tmpc"]).copy()
    m["utc"] = pd.to_datetime(m["valid"], utc=True)
    m["epoch"] = (m["utc"] - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(seconds=1)
    m["day"] = W.local_day(m["utc"])
    m["t"] = np.floor(m["tmpc"] + 0.5)
    return m.sort_values("epoch")


def running_max(obs_day, t_epoch):
    """Máxima entera conocida en t_epoch con las observaciones del día (válidas + 10 min <= t). None si hay pocas."""
    known = obs_day[obs_day["epoch"] + KNOWN_DELAY <= t_epoch]
    return (known["t"].max(), len(known)) if len(known) >= MIN_OBS else (None, len(known))


def test_runmax():
    hrs = list(range(5, 17))
    temps = [5., 6, 7, 8, 9, 10, 11, 12, 13, 14, 20, 15]           # a las 15:00 UTC sube a 20
    me = pd.DataFrame({"valid": [f"2026-11-01 {h:02d}:00" for h in hrs], "tmpc": temps})
    o = obs_table(me)
    d = o[o["day"] == o["day"].iloc[0]]
    ts = lambda h, m: int(pd.Timestamp(f"2026-11-01 {h:02d}:{m:02d}", tz="UTC").timestamp())
    assert running_max(d, ts(14, 3))[0] == 13, "a las 14:03 el METAR de las 14:00 aún no es conocido"
    assert running_max(d, ts(14, 11))[0] == 14
    assert running_max(d, ts(15, 9))[0] == 14, "el METAR de las 15:00 (20 C) no se conoce a las 15:09"
    assert running_max(d, ts(15, 10))[0] == 20
    assert running_max(d, ts(7, 0))[0] is None, "con menos de 8 observaciones no se decide"
    print("OK: el máximo corrido no usa observaciones que aún no se conocían")


def contains(kind, k, m):
    return (kind == "eq" and k == m) or (kind == "le" and m <= k) or (kind == "ge" and m >= k)


def lock_table(obs):
    """P(la máxima del día no sube después de la hora h | M observado a esa hora), oct-dic 2024-2025 (antes de la muestra)."""
    o = obs[(obs["day"] < START) & obs["day"].dt.month.isin([10, 11, 12])].copy()
    loc = o["utc"].dt.tz_convert(TZ)
    o["lh"] = loc.dt.hour + loc.dt.minute / 60
    res = {}
    for h in range(LOCK_FROM, 22):
        k = n = 0
        for day, g in o.groupby("day"):
            if len(g) < 40:                       # día completo: ~48 reportes (hh:00 y hh:30)
                continue
            known = g[g["lh"] <= h - KNOWN_DELAY / 3600]   # reportes ya conocidos a las h:00 (valid + 10 min <= h:00)
            if len(known) < MIN_OBS:
                continue
            n += 1
            k += int(g["t"].max() <= known["t"].max())
        res[h] = ((k + 1) / (n + 2), n)
    return res


def build(ev, lk, obs, lock):
    rows = []
    for day, g in ev.items():
        if day < START:
            continue
        od = obs[obs["day"] == day]
        if od.empty:
            continue
        mid = day.tz_localize(TZ)
        for h in HOURS:
            t = int((mid + pd.Timedelta(hours=h)).tz_convert("UTC").timestamp())
            M, n = running_max(od, t)
            if M is None:
                continue
            pl = lock.get(h, (np.nan, 0))[0] if h >= LOCK_FROM else np.nan
            for _, r in g.iterrows():
                kind, k = r["kind"], int(r["k"])
                fam = None
                if kind in ("le", "eq") and k < M:
                    fam = "dead"
                elif kind == "ge" and k <= M:
                    fam = "sure"
                elif h >= LOCK_FROM and contains(kind, k, M):
                    fam = "locked"
                if fam is None:
                    continue
                q, age = _find(lk, r["token0"], t)
                if q != q:
                    continue
                rows.append(dict(day=day, h=h, fam=fam, kind=kind, k=k, M=M, q=q, age=age, won=int(r["won0"]), p_lock=pl,
                                 vol=r["volume"]))
    return pd.DataFrame(rows)


def _find(lk, tok, s):
    if tok not in lk:
        return np.nan, np.nan
    te, t, p = lk[tok]
    i = np.searchsorted(te, s, side="right") - 1
    if i < 0 or s - t[i] > STALE_FINE:
        return np.nan, np.nan
    return p[i], s - t[i]


def trades(T, fam, cost, theta):
    t = T[T["fam"] == fam].sort_values(["day", "h"])
    if fam == "dead":
        price, win, edge = (1 - t["q"]) + cost, 1 - t["won"], t["q"] - cost
    elif fam == "sure":
        price, win, edge = t["q"] + cost, t["won"], 1 - t["q"] - cost
    else:
        price, win, edge = t["q"] + cost, t["won"], t["p_lock"] - t["q"] - cost
    ok = (edge >= theta) & (price < 0.995)
    x = pd.DataFrame({"day": t["day"], "h": t["h"], "tok": t["k"].astype(str) + t["kind"], "price": price, "win": win, "edge": edge})[ok.values]
    x = x.drop_duplicates(["day", "tok"], keep="first")      # una compra por día y rango
    x["ret"] = x["win"] / x["price"] - 1
    return x


def truth_check(obs, ev):
    """Chequeo de verdad: ¿la máxima entera de Ogimet cae en el rango que Polymarket resolvió como ganador?"""
    ok = n = 0
    for day, g in ev.items():
        if day < START:
            continue
        od = obs[obs["day"] == day]
        if len(od) < 40 or not (g["won0"] == 1).any():
            continue
        M = od["t"].max()
        w = g[g["won0"] == 1].iloc[0]
        n += 1
        ok += int(contains(w["kind"], int(w["k"]), M))
    return ok, n


def main(data="../data5/weather_madrid", fuente="ogimet"):
    test_runmax()
    mk, px, om, me = W.load(data)
    if fuente == "ogimet":
        me = pd.read_csv(f"{data}/ogimet_lemd.csv.gz")
    ev = W.resolved_events(mk)
    lk = W.price_lookup(px)
    obs = obs_table(me)
    ok, n = truth_check(obs, ev)
    print(f"Fuente METAR: {fuente} | chequeo de verdad: la máxima observada cae en el rango ganador de Polymarket en {ok}/{n} días ({ok / max(n, 1):.1%})")
    lock = lock_table(obs)
    print("P(la máxima no sube más) por hora local (oct-dic 2024-25, antes de la muestra): " +
          ", ".join(f"{h}h {p:.3f} (n={n})" for h, (p, n) in lock.items()))
    T = build(ev, lk, obs, lock)
    days = sorted(T["day"].unique())
    print(f"W3 | muestra: {len([d for d in ev if d >= START])} días resueltos desde {START:%Y-%m-%d} | filas candidatas: {len(T)} | días con alguna: {len(days)}")
    # consistencia: ¿algún rango "imposible" ganó o algún "seguro" perdió?
    bad_dead = int(((T["fam"] == "dead") & (T["won"] == 1)).sum())
    bad_sure = int(((T["fam"] == "sure") & (T["won"] == 0)).sum())
    print(f"  consistencia con lo que resolvió Polymarket: rangos 'imposibles' que ganaron = {bad_dead} de {int((T['fam'] == 'dead').sum())} filas; "
          f"rangos 'seguros' que perdieron = {bad_sure} de {int((T['fam'] == 'sure').sum())}")
    for fam in ("dead", "sure", "locked"):
        f = T[T["fam"] == fam]
        if f.empty:
            continue
        edge = {"dead": f["q"], "sure": 1 - f["q"], "locked": f["won"] - f["q"]}[fam]
        print(f"  {fam:6s}: filas={len(f)} | precio q medio {f['q'].mean():.3f} | ventaja bruta media {edge.mean():+.3f} | q>=2c: {(f['q'] >= 0.02).mean():.2%} "
              f"| q>=5c: {(f['q'] >= 0.05).mean():.2%} | antigüedad media del precio {f['age'].mean() / 60:.1f} min")
    if (T["fam"] == "locked").any():
        L = T[T["fam"] == "locked"]
        t = L.groupby("h").agg(n=("won", "size"), precio_mercado=("q", "mean"), se_quedo_fijo=("won", "mean"), p_lock=("p_lock", "mean"))
        print("Rango que contiene a M (desde las 17h): lo que cobra el mercado vs lo que pasó")
        print(t.round(3).to_string())

    print("\nTabla completa (una compra por día y rango):")
    out = []
    for fam in ("dead", "sure", "locked"):
        for cost in COSTS:
            for th in THETAS:
                x = trades(T, fam, cost, th)
                if x.empty:
                    out.append(dict(familia=fam, costo_c=cost * 100, umbral_c=th * 100, compras=0))
                    continue
                s = cluster_stats(x["ret"], x["day"].dt.strftime("%Y-%m-%d"))
                out.append(dict(familia=fam, costo_c=cost * 100, umbral_c=th * 100, compras=len(x), dias=x["day"].nunique(),
                                ret_medio_pct=s["mean"] * 100, t=s["t"], aciertos=x["win"].mean(), ventaja_esperada_c=x["edge"].mean() * 100,
                                peor_pct=x["ret"].min() * 100, gan_x_acc_c=(x["win"] - x["price"]).mean() * 100))
    R = pd.DataFrame(out)
    print(R.round(2).to_string(index=False))
    # veredicto con la configuración fijada de antemano
    v = []
    for fam in ("dead", "sure", "locked"):
        x = trades(T, fam, 0.02, 0.01)
        if len(x) < 30 or x["day"].nunique() < 20:
            v.append((fam, False, f"{len(x)} compras en {x['day'].nunique() if len(x) else 0} días (<30 compras o <20 días)"))
            continue
        s = cluster_stats(x["ret"], x["day"].dt.strftime("%Y-%m-%d"))
        gain = (x["win"] - x["price"]).clip(lower=0).mean()
        loss_ok = (x["win"] - x["price"]).min() >= -10 * max(gain, 1e-9)
        ok = s["mean"] >= 0.01 and s["t"] >= 2 and loss_ok
        v.append((fam, ok, f"{len(x)} compras / {x['day'].nunique()} días, retorno {s['mean'] * 100:.2f}% t={s['t']:.2f}, peor pérdida {'aceptable' if loss_ok else 'DEMASIADO GRANDE'}"))
    for fam, ok, msg in v:
        print(f"  {fam:6s}: {'VALE LA PENA (paper trading)' if ok else 'no alcanza'} | {msg}")
    return T, R


if __name__ == "__main__":
    main(*(sys.argv[1:]))
