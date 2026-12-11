#!/usr/bin/env python3
"""Registrador SOLO DE LECTURA: ¿hay compradores reales para los rangos de temperatura que el METAR ya volvió imposibles?

  python live_dead_recorder.py <minutos>

No envía órdenes. Cada ~45 s:
  1. Pide a aviationweather.gov los METAR recientes de las estaciones de 46 ciudades de Polymarket (rutinarios; SPECI no cuenta).
  2. Calcula la máxima entera del día local hasta ahora M y marca como 'imposible' todo rango cuyo tope sea < M
     (en °F: tope < floor(1.8*(M-0.5)+32)).
  3. Lee el libro de órdenes del token "No" de cada rango imposible (POST /books) y guarda su mejor oferta de venta (lo que costaría
     comprar "No", que paga 1 seguro): ganancia bruta por acción = 1 - ask_no.
Salida: out/live_dead/live_dead.csv.gz (una fila por rango imposible con ask_no <= 0.99 y por ciclo) y live_dead_cycles.csv (resumen por ciclo).
Criterio fijado de antemano para decir que hay algo ejecutable: >= 20 casos distintos (ciudad-día-rango) con ask_no <= 0.97 y tamaño >= 20
acciones a ese precio que sigan igual en >= 2 ciclos seguidos, en las ~5 h registradas.
"""
import datetime as dt
import glob
import json
import math
import sys
import time

import pandas as pd

import collect2 as C
import collect5 as K5
import collect7_cities as K7

BOOKS = "https://clob.polymarket.com/books"
AW = "https://aviationweather.gov/api/data/metar"
TZ_FIX = {"KBKF": "America/Denver"}
CYCLE_S = 45


def f_lower(m_c):
    return int(math.floor(1.8 * (m_c - 0.5) + 32))


def is_dead(kind, hi, unit, M):
    if kind not in ("le", "eq", "rng") or hi is None or hi != hi:
        return False
    lim = f_lower(M) if unit == "F" else M
    return hi < lim


def load_stations():
    fs = sorted(glob.glob("data7/weather_cities/cities_stations_s*.csv"))
    st = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    st["tz"] = [TZ_FIX.get(i, z) for i, z in zip(st["icao"], st["tz"])]
    return st.dropna(subset=["icao", "tz"]).reset_index(drop=True)


def refresh_events(st):
    """{city: dict(day, tz, icao, unit, brackets=[(kind, lo, hi, tok_yes, tok_no, group)])} para el día local de HOY de cada ciudad."""
    out = {}
    now = pd.Timestamp.now(tz="UTC")
    for _, r in st.iterrows():
        d = now.tz_convert(r["tz"]).date()
        js = K5.get_json(f"{C.GAMMA}/events", {"slug": K7.slug(r["city"], d)}, label=f"gamma {r['city']}")
        br = []
        for ev in js or []:
            for m in ev.get("markets") or []:
                try:
                    toks = json.loads(m.get("clobTokenIds") or "[]")
                except Exception:  # noqa: BLE001
                    continue
                kind, lo, hi, unit = K7.parse_bracket2(m.get("groupItemTitle"), m.get("question"))
                if kind and len(toks) == 2 and not m.get("closed"):
                    br.append((kind, lo, hi, unit, toks[0], toks[1], m.get("groupItemTitle")))
        if br:
            out[r["city"]] = dict(day=d, tz=r["tz"], icao=r["icao"], brackets=br)
    return out


def get_metars(icaos):
    for i in range(3):
        try:
            r = C.S.get(AW, params={"ids": ",".join(icaos), "format": "json", "hours": 40}, timeout=60)
            if r.status_code == 200:
                return r.json()
            C.log(f"aviationweather HTTP {r.status_code} {r.text[:120]!r}")
        except Exception as e:  # noqa: BLE001
            C.log(f"aviationweather error {e}")
        time.sleep(3)
    return []


def get_iem(icaos):
    """Reportes rutinarios de hoy y ayer (UTC) de IEM: cubre el día local completo (aviationweather solo da ~5 h)."""
    import io
    now = dt.datetime.now(dt.timezone.utc)
    a, b = now - dt.timedelta(days=1), now + dt.timedelta(days=1)
    params = [("station", i) for i in icaos] + [("data", "tmpc"), ("data", "metar"), ("year1", a.year), ("month1", a.month), ("day1", a.day),
                                               ("year2", b.year), ("month2", b.month), ("day2", b.day), ("tz", "Etc/UTC"), ("format", "onlycomma"),
                                               ("latlon", "no"), ("elev", "no"), ("missing", "empty"), ("trace", "empty"), ("direct", "no"), ("report_type", "3")]
    for _ in range(3):
        try:
            r = C.S.get(K5.IEM_URL, params=params, timeout=120)
            if r.status_code == 200:
                df = pd.read_csv(io.StringIO(r.text), comment="#")
                out = []
                for _, x in df.dropna(subset=["tmpc"]).iterrows():
                    st = str(x["station"])
                    st = st if len(st) == 4 else "K" + st
                    t = int(pd.Timestamp(x["valid"], tz="UTC").timestamp())
                    out.append({"icaoId": st, "obsTime": t, "temp": float(x["tmpc"]),
                                "metarType": "SPECI" if str(x.get("metar", "")).startswith("SPECI") else "METAR"})
                return out
            C.log(f"IEM HTTP {r.status_code} {r.text[:100]!r}")
        except Exception as e:  # noqa: BLE001
            C.log(f"IEM error {e}")
        time.sleep(3)
    return []


def day_max(metars, ev):
    """{icao: (M, hora_ultimo_reporte_utc)} máxima entera del día local con reportes rutinarios."""
    best = {}
    for m in metars:
        icao, t = m.get("icaoId"), m.get("obsTime")
        temp = m.get("temp")
        if icao is None or t is None or temp is None or str(m.get("metarType", "METAR")).upper().startswith("SPECI"):
            continue
        for city, e in ev.items():
            if e["icao"] != icao:
                continue
            loc = pd.Timestamp(t, unit="s", tz="UTC").tz_convert(e["tz"])
            if loc.date() != e["day"]:
                continue
            v = int(math.floor(float(temp) + 0.5))
            cur = best.get(icao, (None, 0))
            best[icao] = (max(v, cur[0]) if cur[0] is not None else v, max(t, cur[1]))
    return best


def books(tokens):
    res = {}
    for i in range(0, len(tokens), 400):
        chunk = tokens[i:i + 400]
        for k in range(3):
            try:
                r = C.S.post(BOOKS, json=[{"token_id": t} for t in chunk], timeout=60)
                if r.status_code == 200:
                    for b in r.json():
                        res[str(b.get("asset_id"))] = b
                    break
                C.log(f"books HTTP {r.status_code} {r.text[:150]!r}")
            except Exception as e:  # noqa: BLE001
                C.log(f"books error {e}")
            time.sleep(2)
    return res


def best_bids(b):
    return sorted(((float(x["price"]), float(x["size"])) for x in (b or {}).get("bids", [])), key=lambda z: -z[0])


def best_ask(b):
    asks = sorted(((float(x["price"]), float(x["size"])) for x in (b or {}).get("asks", [])), key=lambda z: z[0])
    return asks


def selftest():
    assert is_dead("eq", 11, "C", 12) and not is_dead("eq", 12, "C", 12) and not is_dead("ge", None, "C", 12)
    assert is_dead("rng", 51, "F", 14) and not is_dead("rng", 56, "F", 14)
    assert best_ask({"asks": [{"price": "0.99", "size": "10"}, {"price": "0.95", "size": "7"}]})[0] == (0.95, 7.0)
    C.log("autoprueba OK")


def main():
    selftest()
    minutes = float(sys.argv[1]) if len(sys.argv) > 1 else 5
    seg = sys.argv[2] if len(sys.argv) > 2 else "0"
    o = C.out("live_dead")
    st = load_stations()
    C.log(f"estaciones {len(st)}; duración {minutes} min")
    ev, last_ref = {}, 0
    iem_cache = []
    rows, cyc = [], []
    t_end = time.time() + minutes * 60
    n = 0
    while time.time() < t_end:
        t0 = time.time()
        if t0 - last_ref > 1800 or not ev:
            ev = refresh_events(st)
            last_ref = t0
            C.log(f"eventos de hoy: {len(ev)} ciudades, {sum(len(e['brackets']) for e in ev.values())} rangos")
        icaos = sorted({e["icao"] for e in ev.values()})
        if n % 4 == 0 or not iem_cache:
            iem_cache = get_iem(icaos) or iem_cache
        mets = get_metars(icaos) + iem_cache
        dm = day_max(mets, ev)
        if n == 0 and mets:
            by = pd.Series([m.get("icaoId") for m in mets]).value_counts()
            tt = [m.get("obsTime") for m in mets if m.get("obsTime")]
            C.log(f"METAR (aviationweather+IEM): {len(by)} estaciones, obs por estación mediana {by.median():.0f} (min {by.min()}, max {by.max()}), "
                  f"más antiguo hace {(time.time() - min(tt)) / 3600:.1f} h, tipos {pd.Series([str(m.get('metarType')) for m in mets]).value_counts().to_dict()}")
        dead = []
        for city, e in ev.items():
            M, tlast = dm.get(e["icao"], (None, 0))
            if M is None:
                continue
            for kind, lo, hi, unit, tyes, tno, g in e["brackets"]:
                if is_dead(kind, hi, unit, M):
                    dead.append((city, e["day"], g, M, tlast, tno, tyes))
        bk = books([d[5] for d in dead] + [d[6] for d in dead]) if dead else {}
        ts = int(time.time())
        cheap = 0
        n_ok = sum(1 for d_ in dead if best_bids(bk.get(str(d_[6]))))
        min_ask = max([best_bids(bk.get(str(d_[6])))[0][0] for d_ in dead if best_bids(bk.get(str(d_[6])))] or [float("nan")])
        for city, day, g, M, tlast, tno, tyes in dead:
            bids = best_bids(bk.get(str(tyes)))
            asks = best_ask(bk.get(str(tno)))
            b = bids[0] if bids else (0.0, 0.0)
            a = asks[0] if asks else (None, 0.0)
            # costo efectivo de comprar "No": 1 - mejor compra de "Sí" (se cruza por complemento) o la mejor venta de "No"
            c_yes = 1 - b[0] if bids else None
            cost = min([x for x in (c_yes, a[0]) if x is not None] or [None]) if (c_yes is not None or a[0] is not None) else None
            if cost is not None and cost <= 0.99:
                cheap += 1
                rows.append((ts, city, str(day), g, M, tlast, tno, cost, b[0], b[1], a[0], a[1],
                             ";".join(f"{p:.3f}x{sz:.0f}" for p, sz in bids[:4])))
        cyc.append((ts, len(ev), len(dead), cheap, len(mets), len(dm), n_ok, min_ask))
        n += 1
        if n % 20 == 1:
            C.log(f"ciclo {n}: ciudades {len(ev)}, METAR {len(mets)} de {len(dm)} estaciones con M, rangos imposibles {len(dead)} (con compradores de Sí: {n_ok}, mejor compra de Sí {min_ask}), con costo del No <= 0.99: {cheap}")
            if n == 1 and dead:
                d0 = dead[0]
                C.log(f"ejemplo: {d0[0]} {d0[2]} M={d0[3]} libro Sí: {json.dumps(bk.get(str(d0[6])))[:300]}")
        if n % 40 == 0:
            flush(o, rows, cyc, seg)
        time.sleep(max(1, CYCLE_S - (time.time() - t0)))
    flush(o, rows, cyc, seg)
    C.log(f"LISTO: {n} ciclos, {len(rows)} filas")


def flush(o, rows, cyc, seg):
    pd.DataFrame(rows, columns=["ts", "city", "day", "bracket", "M", "last_obs", "tok_no", "costo_no", "bid_si", "tam_bid_si", "ask_no", "tam_ask_no", "bids_si"]).to_csv(f"{o}/live_dead_s{seg}.csv.gz", index=False)
    pd.DataFrame(cyc, columns=["ts", "cities", "dead", "cheap", "metars", "stations_M", "books_with_ask", "min_ask"]).to_csv(f"{o}/live_dead_cycles_s{seg}.csv", index=False)


if __name__ == "__main__":
    main()
