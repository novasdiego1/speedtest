#!/usr/bin/env python3
"""Recolector del experimento W1: clima de Madrid vs mercados de temperatura de Polymarket.

  python collect5.py    -> out/weather_madrid/*.csv.gz   (el workflow las copia a data5/weather_madrid/)

Baja tres cosas y las guarda para reutilizarlas sin volver a descargar:
  pm_markets.csv.gz / pm_prices.csv.gz : mercados 'Highest temperature in Madrid on <dia>?' (un mercado por
                                          rango de grados) y su precio horario
  om_prev.csv.gz   : pronosticos de corridas previas (Open-Meteo Previous Runs) por modelo, en las coordenadas de LEMD
  lemd_metar.csv.gz: METAR de rutina de LEMD (Iowa Environmental Mesonet) = la 'verdad' con la que resuelve Polymarket
Reutiliza funciones de collect2.py.
"""
import datetime as dt
import io
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

import collect2 as C

LAT, LON = 40.4719, -3.5626          # Madrid-Barajas (LEMD)
STATION = "LEMD"
FIRST_DAY = dt.date(2026, 1, 1)      # primer dia a buscar mercados
OM_START = dt.date(2024, 1, 1)
OM_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
IEM_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
# Los 3 primeros son el nucleo del analisis; el resto se guarda para reutilizar
MODELS = ["ecmwf_ifs025", "gfs_seamless", "icon_seamless", "meteofrance_seamless", "ukmo_seamless",
          "gem_seamless", "jma_seamless", "ecmwf_aifs025_single"]
MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
          "november", "december"]
TODAY = dt.datetime.now(dt.timezone.utc).date()


_ERRS = {"n": 0}


def get_json(url, params=None, tries=6, label=""):
    """Como C.get pero deja ver por que fallo (Open-Meteo explica el 400). Solo registra los primeros 25 errores."""
    last = None
    for i in range(tries):
        try:
            r = C.S.get(url, params=params, timeout=90)
            if r.status_code == 429:
                time.sleep(3 + 5 * i)
                continue
            if r.status_code >= 500:
                time.sleep(2 * (i + 1))
                continue
            try:
                js = r.json()
            except Exception:  # noqa: BLE001
                js = None
            if r.status_code >= 400:
                _ERRS["n"] += 1
                if _ERRS["n"] <= 25:
                    C.log(f"{label} HTTP {r.status_code}: {str(js if js is not None else r.text)[:200]}")
                return None
            return js
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(2 * (i + 1))
    C.log(f"{label} sin respuesta tras {tries} intentos: {last}")
    return None


def slug(d):
    return f"highest-temperature-in-madrid-on-{MONTHS[d.month - 1]}-{d.day}-{d.year}"


def parse_bracket(title, question):
    """'12°C' -> ('eq', 12); '6°C or below' -> ('le', 6); '15°C or higher' -> ('ge', 15)."""
    for s in (title, question):
        if not s:
            continue
        m = re.search(r"(-?\d+(?:\.\d+)?)\s*°?\s*C", s)
        if m:
            k = int(round(float(m.group(1))))
            tail = s[m.end():m.end() + 14].lower()
            if "below" in tail or "lower" in tail:
                return "le", k
            if "higher" in tail or "above" in tail:
                return "ge", k
            return "eq", k
    return None, None


def market_rows(ev, d):
    rows = []
    for m in ev.get("markets") or []:
        try:
            toks = json.loads(m.get("clobTokenIds") or "[]")
            outs = json.loads(m.get("outcomes") or "[]")
            prices = json.loads(m.get("outcomePrices") or "[]")
            p0 = float(prices[0])
        except Exception:  # noqa: BLE001
            continue
        if len(toks) != 2 or len(outs) != 2:
            continue
        closed = bool(m.get("closed"))
        won0 = (1 if p0 > 0.99 else (0 if p0 < 0.01 else None)) if closed else None
        kind, k = parse_bracket(m.get("groupItemTitle"), m.get("question"))
        desc = m.get("description") or ev.get("description") or ""
        low = desc.lower()
        src = "wunderground" if "wunderground" in low else ("metar" if ("aviationweather" in low or "metar" in low) else "")
        try:
            vol = float(m.get("volumeNum") or m.get("volume") or 0)
        except (TypeError, ValueError):
            vol = 0.0
        rows.append({"event_date": d.isoformat(), "event_slug": ev.get("slug"), "market_id": m.get("id"),
                     "question": m.get("question"), "group_title": m.get("groupItemTitle"), "kind": kind, "k": k,
                     "token0": toks[0], "token1": toks[1], "outcome0": outs[0], "won0": won0, "closed": closed,
                     "p0_last": p0, "volume": vol,
                     "created_ts": C.ts(m.get("createdAt")), "start_ts": C.ts(m.get("startDate")) or C.ts(ev.get("startDate")),
                     "end_ts": C.ts(m.get("endDate")) or C.ts(ev.get("endDate")), "closed_ts": C.ts(m.get("closedTime")),
                     "src": src, "desc": desc[:300].replace("\n", " ")})
    return rows


def job_markets():
    days = [FIRST_DAY + dt.timedelta(n) for n in range((TODAY + dt.timedelta(days=2) - FIRST_DAY).days + 1)]

    def one(d):
        js = get_json(f"{C.GAMMA}/events", {"slug": slug(d)}, label=f"gamma {d}")
        rows = []
        for ev in js or []:
            rows += market_rows(ev, d)
        return rows

    rows = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        for r in ex.map(one, days):
            rows += r
    mk = pd.DataFrame(rows)
    if mk.empty:
        C.log("ATENCION: no se encontro ningun mercado")
        return mk
    mk = mk.drop_duplicates("token0").sort_values(["event_date", "k"]).reset_index(drop=True)
    n_ev = mk["event_date"].nunique()
    res = mk[mk["won0"].notna()]
    C.log(f"mercados: {len(mk)} rangos en {n_ev} dias | resueltos: {res['event_date'].nunique()} dias | "
          f"primer dia {mk['event_date'].min()} ultimo {mk['event_date'].max()}")
    C.log(f"fuente de resolucion (por rango): {mk['src'].value_counts().to_dict()} | sin parsear: {int(mk['kind'].isna().sum())}")
    return mk


def nz(*xs):
    for x in xs:
        if x is not None and x == x and x:
            return int(x)
    return None


def window(r):
    s = nz(r.start_ts, r.created_ts)
    e = nz(r.closed_ts, r.end_ts)
    end = (e + 2 * C.H) if (getattr(r, "closed", False) and e) else C.NOW
    start = (s - C.D) if s else ((e or C.NOW) - 7 * C.D)
    return start, end


VARIANTS = ["ts60", "ts10", "ts", "max60", "all60"]


def hist_params(variant, tok, s, e):
    p = {"market": tok}
    if variant.startswith("ts"):
        p.update({"startTs": int(s), "endTs": int(e)})
        f = {"ts60": 60, "ts10": 10}.get(variant)
        if f:
            p["fidelity"] = f
    else:
        p.update({"interval": "max" if variant == "max60" else "all", "fidelity": 60})
    return p


def probe_history(mk):
    """El historial de precios vino vacio en la primera corrida: prueba formatos y devuelve el primero que sirve."""
    c = mk[mk["won0"].notna() & (mk["volume"] > 5000)].sort_values("event_date")
    for r in (c.iloc[-1], c.iloc[len(c) // 2]) if len(c) > 1 else ():
        s, e = window(next(pd.DataFrame([r]).itertuples()))
        for v in VARIANTS:
            try:
                resp = C.S.get(f"{C.CLOB}/prices-history", params=hist_params(v, r["token0"], s, e), timeout=60)
                js = resp.json() if resp.status_code == 200 else None
                n = len((js or {}).get("history") or [])
                C.log(f"probe {r['event_date']} {v}: HTTP {resp.status_code} puntos={n} cuerpo={resp.text[:160]!r}")
                if n >= 3:
                    return v
            except Exception as ex:  # noqa: BLE001
                C.log(f"probe {v} error {ex}")
    return None


def job_prices(mk):
    v = probe_history(mk)
    if v is None:
        C.log("ATENCION: ningun formato devolvio historial de precios")
        return pd.DataFrame(columns=["token", "t", "p"])
    C.log(f"formato de historial elegido: {v}")

    def one(r):
        s, e = window(r)
        js = get_json(f"{C.CLOB}/prices-history", hist_params(v, r.token0, s, e), tries=4, label="clob")
        return [(r.token0, int(x["t"]), float(x["p"])) for x in (js or {}).get("history") or []]

    recs, done = [], 0
    with ThreadPoolExecutor(max_workers=8) as ex:
        for part in ex.map(one, list(mk.itertuples())):
            recs += part
            done += 1
            if done % 500 == 0:
                C.log(f"precios clima: {done}/{len(mk)} historiales, {len(recs)} puntos")
    px = pd.DataFrame(recs, columns=["token", "t", "p"])
    C.log(f"precios: {len(px)} puntos en {px['token'].nunique() if len(px) else 0} tokens")
    return px


def om_chunk(model, start, end):
    vars_ = "temperature_2m,temperature_2m_previous_day1,temperature_2m_previous_day2,temperature_2m_previous_day3"
    js = get_json(OM_URL, {"latitude": LAT, "longitude": LON, "hourly": vars_, "models": model,
                           "start_date": start.isoformat(), "end_date": end.isoformat(), "timezone": "UTC"},
                  label=f"open-meteo {model} {start}")
    if not js or "hourly" not in js:
        return None
    h = js["hourly"]
    t = pd.to_datetime(h["time"], utc=True)
    df = pd.DataFrame({"t": ((t - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(seconds=1)).astype("int64")})
    names = {"temperature_2m": "temp", "temperature_2m_previous_day1": "prev1",
             "temperature_2m_previous_day2": "prev2", "temperature_2m_previous_day3": "prev3"}
    for key, vals in h.items():
        base = re.sub(rf"_{re.escape(model)}$", "", key)
        if base in names:
            df[names[base]] = pd.to_numeric(pd.Series(vals), errors="coerce")
    for c in names.values():
        if c not in df:
            df[c] = float("nan")
    df.insert(0, "model", model)
    return df


def job_openmeteo():
    parts = []
    for model in MODELS:
        got, s = 0, OM_START
        while s <= TODAY:
            e = min(s + dt.timedelta(days=182), TODAY + dt.timedelta(days=2))
            df = om_chunk(model, s, e)
            if df is None and e > TODAY:      # a veces no deja pedir dias futuros
                df = om_chunk(model, s, TODAY)
            if df is not None:
                parts.append(df)
                got += len(df)
            s = e + dt.timedelta(days=1)
            time.sleep(0.4)
        if got:
            d = pd.concat([p for p in parts if p["model"].iloc[0] == model])
            ok = {c: int(d[c].notna().sum()) for c in ("prev1", "prev2", "prev3")}
            first = {c: (pd.to_datetime(d.loc[d[c].notna(), "t"].min(), unit="s", utc=True).date().isoformat()
                         if d[c].notna().any() else None) for c in ("prev1", "prev2")}
            C.log(f"open-meteo {model}: {got} horas | con datos {ok} | primer dato {first}")
        else:
            C.log(f"open-meteo {model}: SIN DATOS")
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["model", "t", "temp", "prev1", "prev2", "prev3"])


def job_metar():
    parts = []
    for y in range(OM_START.year, TODAY.year + 1):
        end = dt.date(y + 1, 1, 1) if y < TODAY.year else TODAY + dt.timedelta(days=2)
        params = {"station": STATION, "data": ["tmpc", "metar"], "year1": y, "month1": 1, "day1": 1,
                  "year2": end.year, "month2": end.month, "day2": end.day, "tz": "Etc/UTC", "format": "onlycomma",
                  "latlon": "no", "elev": "no", "missing": "empty", "trace": "empty", "direct": "no", "report_type": ["3"]}
        text = None
        for i in range(4):
            try:
                r = C.S.get(IEM_URL, params=params, timeout=180)
                if r.status_code == 200:
                    text = r.text
                    break
                C.log(f"IEM {y} HTTP {r.status_code}")
            except Exception as e:  # noqa: BLE001
                C.log(f"IEM {y} error {e}")
            time.sleep(5 * (i + 1))
        if not text:
            continue
        try:
            df = pd.read_csv(io.StringIO(text), comment="#")
        except Exception as e:  # noqa: BLE001
            C.log(f"IEM {y}: no pude leer el CSV ({e}); inicio: {text[:200]!r}")
            continue
        C.log(f"IEM {y}: {len(df)} reportes, con temperatura {int(df['tmpc'].notna().sum()) if 'tmpc' in df else 0}")
        parts.append(df)
    if not parts:
        return pd.DataFrame(columns=["station", "valid", "tmpc", "metar"])
    me = pd.concat(parts, ignore_index=True).drop_duplicates(["valid", "metar"])
    return me


def main():
    t0 = time.time()
    o = C.out("weather_madrid")
    mk = job_markets()
    if not mk.empty:
        mk.to_csv(f"{o}/pm_markets.csv.gz", index=False)
        px = job_prices(mk)
        px.to_csv(f"{o}/pm_prices.csv.gz", index=False)
    om = job_openmeteo()
    om.to_csv(f"{o}/om_prev.csv.gz", index=False)
    me = job_metar()
    me.to_csv(f"{o}/lemd_metar.csv.gz", index=False)
    C.log(f"LISTO en {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
