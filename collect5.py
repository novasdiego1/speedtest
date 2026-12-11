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
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

import collect2 as C

LAT, LON = 40.4719, -3.5626          # Madrid-Barajas (LEMD)
STATION = "LEMD"
FIRST_DAY = dt.date(2026, 1, 1)      # primer dia a buscar mercados
OM_START = dt.date(2024, 1, 1)
OM_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
IEM_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
ISD_URL = "https://www.ncei.noaa.gov/data/global-hourly/access/{y}/08221099999.csv"   # Madrid-Barajas en NOAA ISD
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


PH = "https://data-api.polymarket.com/v2/prices-history"   # el endpoint de CLOB fue retirado (HTTP 410)


def ph_get(params):
    """Una pagina del historial v2 -> (status, json, texto). Respeta Retry-After."""
    for i in range(6):
        try:
            r = C.S.get(PH, params=params, timeout=60)
        except Exception:  # noqa: BLE001
            time.sleep(2 * (i + 1))
            continue
        if r.status_code in (429, 503):
            try:
                time.sleep(min(float(r.headers.get("Retry-After", 3 + 3 * i)), 30))
            except ValueError:
                time.sleep(5)
            continue
        if r.status_code >= 500:
            time.sleep(2 * (i + 1))
            continue
        try:
            js = r.json()
        except Exception:  # noqa: BLE001
            js = None
        return r.status_code, js, r.text[:300]
    return None, None, ""


def ph_series(tok, start, end, bucket=None, interval=None):
    """Serie completa de un token (sigue la paginacion). Devuelve (puntos, status, texto)."""
    pts, cur, st, txt = [], None, None, ""
    for _ in range(60):
        p = {"token_id": tok, "limit": 10000}
        if interval:
            p["interval"] = interval
        else:
            p.update({"start": int(start), "end": int(end)})
        if bucket:
            p["bucket_seconds"] = bucket
        if cur:
            p["cursor"] = cur
        st, js, txt = ph_get(p)
        if st != 200 or not js:
            break
        d = js.get("data") or []
        pts += d if isinstance(d, list) else [d]
        pg = js.get("pagination") or {}
        cur = pg.get("next_cursor")
        if not (pg.get("has_more") and cur):
            break
    return pts, st, txt


def ph_asof(tok, ts_):
    st, js, txt = ph_get({"token_id": tok, "as_of": int(ts_)})
    if st != 200 or not js:
        return None, st, txt
    d = js.get("data")
    d = d[0] if isinstance(d, list) and d else d
    return (d if isinstance(d, dict) else None), st, txt


def snapshot_times(event_date):
    d0 = pd.Timestamp(event_date, tz="UTC")
    return {1: int((d0 - pd.Timedelta(days=1) + pd.Timedelta(hours=21)).timestamp()),
            2: int((d0 - pd.Timedelta(days=2) + pd.Timedelta(hours=21)).timestamp())}


def _w(row):
    return window(SimpleNamespace(**row.to_dict()))


def _desc(pts):
    if not pts:
        return "sin puntos"
    res = pd.Series([x.get("resolution_seconds") for x in pts]).value_counts().to_dict()
    a = pd.to_datetime(pts[0]["timestamp"], unit="s", utc=True)
    b = pd.to_datetime(pts[-1]["timestamp"], unit="s", utc=True)
    return f"{len(pts)} pts, resoluciones={res}, {a:%m-%d %H:%M} -> {b:%m-%d %H:%M}"


def probe_history(mk):
    """Sondeo de la API v2: registra como responde en mercados recientes y viejos y guarda, para los recientes,
    el MISMO token a 1 min / 5 min / 30 min / 3 h y varios as_of, para entender que significa cada punto
    (apertura/cierre del bucket) y poder evitar mirar el futuro."""
    c = mk[mk["won0"].notna() & (mk["volume"] > 1000)].copy()
    c["ed"] = pd.to_datetime(c["event_date"])
    if c.empty:
        return pd.DataFrame(), pd.DataFrame()
    last = c["ed"].max()
    rec = c[c["ed"] >= last - pd.Timedelta(days=5)].sort_values("volume", ascending=False).head(4)
    old = c.sort_values("ed")
    olds = [old.iloc[int(len(old) * q)] for q in (0.05, 0.3, 0.6)]
    chk, achk = [], []
    for kind, rows in (("reciente", [r for _, r in rec.iterrows()]), ("viejo", olds)):
        for r in rows:
            s_, e_ = _w(r)
            tok, ed = r["token0"], r["event_date"]
            plan = [("defecto", {})]
            plan += [(f"bucket {b}", {"bucket": b}) for b in ((60, 300, 1800, 10800) if kind == "reciente" else (300, 1800, 10800, 43200))]
            plan += [("interval=max", {"interval": "max"})]
            for name, kw in plan:
                pts, st, txt = ph_series(tok, s_, e_, **kw)
                C.log(f"probe {kind} {ed} k={r['k']} vol={r['volume']:.0f} {name}: HTTP {st} {_desc(pts)}" + ("" if pts else f" {txt[:160]!r}"))
                if kind == "reciente" and name.startswith("bucket"):
                    chk += [(tok, kw["bucket"], int(x["timestamp"]), float(x["price"]), x.get("resolution_seconds")) for x in pts]
            for lead, t in snapshot_times(ed).items():
                for dt_, lab in ((0, "S"), (-1800, "S-30m"), (1800, "S+30m"), (-5400, "S-90m")):
                    d, st, txt = ph_asof(tok, t + dt_)
                    if d:
                        achk.append((tok, lead, t + dt_, int(d["timestamp"]), float(d["price"]), d.get("resolution_seconds"), kind))
                    if dt_ == 0:
                        C.log(f"probe {kind} {ed} as_of L{lead} S={pd.to_datetime(t, unit='s', utc=True):%m-%d %H:%M}: HTTP {st} -> "
                              + (f"t={pd.to_datetime(d['timestamp'], unit='s', utc=True):%m-%d %H:%M} p={d['price']} res={d.get('resolution_seconds')}" if d else txt[:160]))
    return (pd.DataFrame(chk, columns=["token", "bucket", "t", "p", "res"]),
            pd.DataFrame(achk, columns=["token", "lead", "req", "t", "p", "res", "kind"]))


def job_prices(mk):
    """Serie de precios por token (resolucion que elija el servidor) + precio 'as_of' en los momentos de decision."""
    rows = list(mk.itertuples())

    def one(r):
        s, e = window(r)
        pts, st, txt = ph_series(r.token0, s, e)
        for b in (1800, 10800, 43200):             # el servidor no devolvio nada: pido una resolucion mas gruesa
            if pts or st != 200:
                break
            pts, st, txt = ph_series(r.token0, s, e, bucket=b)
        ser = [(r.token0, int(x["timestamp"]), float(x["price"]), x.get("resolution_seconds")) for x in pts]
        asof = []
        if r.won0 == r.won0 and r.won0 is not None:   # solo mercados resueltos
            for lead, t in snapshot_times(r.event_date).items():
                d, _, _ = ph_asof(r.token0, t)
                if d:
                    asof.append((r.token0, lead, t, int(d["timestamp"]), float(d["price"]), d.get("resolution_seconds")))
        return ser, asof, st

    ser, asof, bad, done = [], [], {}, 0
    with ThreadPoolExecutor(max_workers=6) as ex:
        for s_, a_, st in ex.map(one, rows):
            ser += s_
            asof += a_
            if not s_:
                bad[st] = bad.get(st, 0) + 1
            done += 1
            if done % 500 == 0:
                C.log(f"precios clima: {done}/{len(rows)} tokens, {len(ser)} puntos, {len(asof)} as_of | sin datos por status: {bad}")
    px = pd.DataFrame(ser, columns=["token", "t", "p", "res"])
    ao = pd.DataFrame(asof, columns=["token", "lead", "as_of", "t", "p", "res"])
    C.log(f"precios: {len(px)} puntos en {px['token'].nunique() if len(px) else 0} tokens | as_of: {len(ao)} | sin datos por status: {bad}")
    return px, ao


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


def job_isd():
    """NOAA ISD de Barajas: trae TODOS los METAR (tambien los de :30), que IEM casi no guarda."""
    parts = []
    for y in range(OM_START.year, TODAY.year + 1):
        text = None
        for i in range(3):
            try:
                r = C.S.get(ISD_URL.format(y=y), timeout=300)
                if r.status_code == 200:
                    text = r.text
                    break
                C.log(f"ISD {y} HTTP {r.status_code}")
            except Exception as e:  # noqa: BLE001
                C.log(f"ISD {y} error {e}")
            time.sleep(5 * (i + 1))
        if not text:
            continue
        try:
            df = pd.read_csv(io.StringIO(text), usecols=lambda c: c in ("DATE", "REPORT_TYPE", "TMP", "REM"), dtype=str)
        except Exception as e:  # noqa: BLE001
            C.log(f"ISD {y}: no pude leer el CSV ({e}); inicio: {text[:200]!r}")
            continue
        tmp = df["TMP"].str.split(",").str[0].astype(float) / 10
        df["tmpc"] = tmp.where(tmp.abs() < 90)
        df["REM"] = df["REM"].fillna("").str.slice(0, 200)
        C.log(f"ISD {y}: {len(df)} reportes | tipos {df['REPORT_TYPE'].value_counts().head(5).to_dict()} | con temperatura {int(df['tmpc'].notna().sum())}")
        parts.append(df[["DATE", "REPORT_TYPE", "tmpc", "REM"]])
    if not parts:
        return pd.DataFrame(columns=["DATE", "REPORT_TYPE", "tmpc", "REM"])
    return pd.concat(parts, ignore_index=True)


def main():
    t0 = time.time()
    o = C.out("weather_madrid")
    mk = job_markets()
    if not mk.empty:
        mk.to_csv(f"{o}/pm_markets.csv.gz", index=False)
        chk, achk = probe_history(mk)
        chk.to_csv(f"{o}/pm_bucket_check.csv.gz", index=False)
        achk.to_csv(f"{o}/pm_asof_check.csv.gz", index=False)
        px, ao = job_prices(mk)
        px.to_csv(f"{o}/pm_prices.csv.gz", index=False)
        ao.to_csv(f"{o}/pm_asof.csv.gz", index=False)
    om = job_openmeteo()
    om.to_csv(f"{o}/om_prev.csv.gz", index=False)
    me = job_metar()
    me.to_csv(f"{o}/lemd_metar.csv.gz", index=False)
    # ISD: lo baja collect5_isd.py (este job_isd daba KeyError 'TMP' con la URL vieja); ISD termina en 2025-08 y ya no se usa
    C.log(f"LISTO en {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
