#!/usr/bin/env python3
"""Recolector W3b: mercados 'Highest temperature in <ciudad> on <dia>?' de Polymarket en MUCHAS ciudades.

  python collect7_cities.py <shard> <n_shards>   -> out/weather_cities/*_s<shard>.csv.gz

Para cada ciudad candidata: ve si existe el evento (slug), baja sus rangos, saca la estacion METAR de la fuente de resolucion
(Wunderground), la zona horaria (API de IEM), los METAR (IEM) y, solo para los rangos que alguna vez pudieron quedar imposibles o
seguros ese dia, el precio en la tarde local (API v2 de precios de Polymarket). Sin mirar resultados: solo recolecta.
"""
import datetime as dt
import io
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

import collect2 as C
import collect5 as K

FIRST_DAY = dt.date(2026, 9, 14)
MONTHS = K.MONTHS
CITIES = ["nyc", "new-york-city", "london", "seoul", "chicago", "dallas", "miami", "atlanta", "seattle", "toronto", "paris",
          "wellington", "buenos-aires", "sao-paulo", "ankara", "lucknow", "munich", "milan", "madrid", "tel-aviv", "shanghai",
          "beijing", "tokyo", "hong-kong", "singapore", "warsaw", "moscow", "los-angeles", "houston", "denver", "san-francisco",
          "austin", "mexico-city", "cape-town", "istanbul", "berlin", "rome", "amsterdam", "taipei", "chengdu", "chongqing",
          "wuhan", "shenzhen", "kuala-lumpur", "jakarta", "panama-city", "karachi", "delhi", "new-delhi", "mumbai", "dubai",
          "doha", "helsinki", "oslo", "stockholm", "dublin", "lisbon", "vienna", "prague", "athens", "cairo", "nairobi",
          "lagos", "johannesburg", "sydney", "melbourne", "auckland", "bangkok", "manila", "ho-chi-minh-city", "riyadh",
          "lima", "bogota", "santiago", "caracas", "guadalajara", "monterrey", "montreal", "vancouver", "philadelphia",
          "boston", "phoenix", "las-vegas", "washington-dc", "minneapolis", "detroit", "kansas-city", "new-orleans",
          "san-diego", "orlando", "tampa", "nashville", "salt-lake-city", "portland", "honolulu", "anchorage", "barcelona",
          "brussels", "copenhagen", "budapest", "bucharest", "kyiv", "belgrade", "zurich", "geneva", "osaka", "busan",
          "guangzhou", "hangzhou", "nanjing", "qingdao", "xian", "dhaka", "colombo", "kathmandu", "tashkent", "baku", "tbilisi"]


def slug(city, d):
    return f"highest-temperature-in-{city}-on-{MONTHS[d.month - 1]}-{d.day}-{d.year}"


def parse_bracket2(title, question):
    """-> (kind, lo, hi, unit). le: hi=k | ge: lo=k | eq: lo=hi=k | rng: lo-hi."""
    for s in (title, question):
        if not s:
            continue
        u = re.search(r"°\s*([CF])", s)
        if not u:
            continue
        unit = u.group(1)
        m = re.search(r"(-?\d+)\s*(?:-|–|to)\s*(-?\d+)\s*°", s)
        if m:
            return "rng", int(m.group(1)), int(m.group(2)), unit
        m = re.search(r"(-?\d+(?:\.\d+)?)\s*°", s)
        if m:
            k = int(round(float(m.group(1))))
            tail = s[m.end():m.end() + 16].lower()
            if "below" in tail or "lower" in tail:
                return "le", None, k, unit
            if "higher" in tail or "above" in tail:
                return "ge", k, None, unit
            return "eq", k, k, unit
    return None, None, None, None


ICAO_RES = [re.compile(r"[?&](?:site|station|id|icao)=([A-Z0-9]{4})(?![A-Za-z0-9])"),
            re.compile(r"/history/daily/\S*?/([A-Z0-9]{4})(?![A-Za-z0-9])"),
            re.compile(r"station[^.]{0,80}?\(([A-Z]{4})\)"),
            re.compile(r"[Ss]tation(?: ID| id| code)?:?\s+([A-Z]{4})(?![A-Za-z])")]
# respaldo por nombre del aeropuerto (texto de resolucion de Polymarket) si el texto no trae el codigo
NAME2ICAO = {"laguardia": "KLGA", "o'hare": "KORD", "seattle-tacoma": "KSEA", "pistarini": "SAEZ", "munich airport": "EDDM",
             "shanghai pudong": "ZSPD", "singapore changi": "WSSS", "hobby": "KHOU", "benito ju": "MMMX", "chongqing jiangbei": "ZUCK",
             "helsinki vantaa": "EFHK", "ninoy aquino": "RPLL", "dallas love": "KDAL", "toronto pearson": "CYYZ",
             "guarulhos": "SBGR", "malpensa": "LIMC", "beijing capital": "ZBAA", "warsaw chopin": "EPWA", "buckley": "KBKF",
             "cape town intern": "FACT", "schiphol": "EHAM", "wuhan tianhe": "ZHHH", "gelabert": "MPMG", "london city": "EGLC",
             "miami intl": "KMIA", "le bourget": "LFPB", "esenbo": "LTAC", "madrid-barajas": "LEMD", "haneda": "RJTT",
             "vnukovo": "UUWW", "san francisco international": "KSFO", "istanbul airport": "LTFM", "shenzhen bao": "ZGSZ",
             "jinnah": "OPKC", "gimhae": "RKPK", "incheon": "RKSI", "hartsfield": "KATL", "wellington intl": "NZWN",
             "chaudhary charan": "VILK", "ben gurion": "LLBG", "los angeles international": "KLAX", "austin-bergstrom": "KAUS",
             "chengdu shuangliu": "ZUUU", "kuala lumpur intl": "WMKK", "guangzhou baiyun": "ZGGG", "qingdao": "ZSQD",
             "songshan": "RCSS", "taoyuan": "RCTP"}


def find_icao(text):
    for rx in ICAO_RES:
        m = rx.search(text or "")
        if m:
            return m.group(1)
    low = (text or "").lower()
    for name, code in NAME2ICAO.items():
        if name in low:
            return code
    return None


def rows_for(ev, city, d):
    out = []
    for m in ev.get("markets") or []:
        try:
            toks = json.loads(m.get("clobTokenIds") or "[]")
            outs = json.loads(m.get("outcomes") or "[]")
            p0 = float(json.loads(m.get("outcomePrices") or "[]")[0])
        except Exception:  # noqa: BLE001
            continue
        if len(toks) != 2 or len(outs) != 2:
            continue
        closed = bool(m.get("closed"))
        won0 = (1 if p0 > 0.99 else (0 if p0 < 0.01 else None)) if closed else None
        kind, lo, hi, unit = parse_bracket2(m.get("groupItemTitle"), m.get("question"))
        desc = m.get("description") or ev.get("description") or ""
        try:
            vol = float(m.get("volumeNum") or m.get("volume") or 0)
        except (TypeError, ValueError):
            vol = 0.0
        out.append({"city": city, "event_date": d.isoformat(), "event_slug": ev.get("slug"), "market_id": m.get("id"),
                    "question": m.get("question"), "group_title": m.get("groupItemTitle"), "kind": kind, "lo": lo, "hi": hi,
                    "unit": unit, "token0": toks[0], "won0": won0, "closed": closed, "volume": vol,
                    "start_ts": C.ts(m.get("startDate")) or C.ts(ev.get("startDate")),
                    "end_ts": C.ts(m.get("endDate")) or C.ts(ev.get("endDate")), "closed_ts": C.ts(m.get("closedTime")),
                    "icao": find_icao(desc), "desc": desc[:900].replace("\n", " ")})
    return out


def city_events(city, days):
    def one(d):
        js = K.get_json(f"{C.GAMMA}/events", {"slug": slug(city, d)}, label=f"gamma {city} {d}")
        rows = []
        for ev in js or []:
            rows += rows_for(ev, city, d)
        return rows
    rows = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        for r in ex.map(one, days):
            rows += r
    return rows


def station_tz(icao):
    js = K.get_json(f"https://mesonet.agron.iastate.edu/api/1/station/{icao}.json", label=f"iem station {icao}")
    try:
        d = js["data"][0]
        return d.get("tzname"), d.get("latitude"), d.get("longitude"), d.get("name")
    except Exception:  # noqa: BLE001
        return None, None, None, None


def iem_metar(icao, start, end):
    params = {"station": icao, "data": ["tmpc", "metar"], "year1": start.year, "month1": start.month, "day1": start.day,
              "year2": end.year, "month2": end.month, "day2": end.day, "tz": "Etc/UTC", "format": "onlycomma",
              "latlon": "no", "elev": "no", "missing": "empty", "trace": "empty", "direct": "no", "report_type": ["3", "4"]}
    for i in range(4):
        try:
            r = C.S.get(K.IEM_URL, params=params, timeout=180)
            if r.status_code == 200:
                df = pd.read_csv(io.StringIO(r.text), comment="#")
                return df
            C.log(f"IEM {icao} HTTP {r.status_code}")
        except Exception as e:  # noqa: BLE001
            C.log(f"IEM {icao} error {e}")
        time.sleep(4 * (i + 1))
    return pd.DataFrame()


def local_day_max(me, tz, unit_f=False):
    """Maxima entera por dia local (C redondeada) con los METAR de IEM."""
    m = me.dropna(subset=["tmpc"]).copy()
    if m.empty:
        return {}
    t = pd.to_datetime(m["valid"], utc=True)
    loc = t.dt.tz_convert(tz or "UTC")
    m["day"] = loc.dt.strftime("%Y-%m-%d")
    m["c"] = (m["tmpc"] + 0.5).apply(lambda x: int(x // 1))
    return m.groupby("day")["c"].max().to_dict()


def keep_token(r, mc):
    """Solo precios de rangos que ese dia pudieron quedar imposibles ('dead') o seguros ('sure')."""
    if mc is None or r["kind"] is None:
        return True            # sin METAR o sin parsear: guardar por si acaso
    hi_lim = (mc * 9 / 5 + 32 + 1.5) if r["unit"] == "F" else mc
    if r["kind"] in ("le", "eq", "rng"):
        return r["hi"] < hi_lim + (0 if r["unit"] == "F" else 0.001)
    return r["lo"] <= hi_lim


def window_for(d, tz):
    day = pd.Timestamp(d)
    try:
        a = (day + pd.Timedelta(hours=11, minutes=30)).tz_localize(tz or "UTC", ambiguous="NaT", nonexistent="shift_forward")
        b = (day + pd.Timedelta(hours=22, minutes=30)).tz_localize(tz or "UTC", ambiguous="NaT", nonexistent="shift_forward")
        return int(a.timestamp()), int(b.timestamp())
    except Exception:  # noqa: BLE001
        return int((day - pd.Timedelta(hours=6)).timestamp()), int((day + pd.Timedelta(hours=36)).timestamp())


def self_test():
    assert parse_bracket2("12°C", "") == ("eq", 12, 12, "C")
    assert parse_bracket2("13°C or below", "") == ("le", None, 13, "C")
    assert parse_bracket2("15°C or higher", "") == ("ge", 15, None, "C")
    assert parse_bracket2("44-45°F", "") == ("rng", 44, 45, "F")
    assert parse_bracket2("", "Will the highest temperature in NYC be between 46-47°F on December 12?") == ("rng", 46, 47, "F")
    assert parse_bracket2("33°F or below", "") == ("le", None, 33, "F")
    assert find_icao("... Wunderground ... https://www.wunderground.com/history/daily/es/madrid/LEMD.") == "LEMD"
    assert find_icao("https://www.wunderground.com/history/daily/us/ny/new-york-city/KLGA)") == "KLGA"
    C.log("autoprueba OK")


def main():
    self_test()
    shard, n = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (0, 1)
    o = C.out("weather_cities")
    today = K.TODAY
    days = [FIRST_DAY + dt.timedelta(k) for k in range((today + dt.timedelta(days=1) - FIRST_DAY).days + 1)]
    probe_days = [dt.date(2026, 12, 1), dt.date(2026, 11, 15), dt.date(2026, 10, 20)]
    mine = [c for i, c in enumerate(CITIES) if i % n == shard]
    valid = []
    for c in mine:
        for d in probe_days:
            js = K.get_json(f"{C.GAMMA}/events", {"slug": slug(c, d)}, label=f"probe {c}")
            if js:
                valid.append(c)
                break
    C.log(f"shard {shard}/{n}: ciudades candidatas {len(mine)}; con mercados: {valid}")
    mk_all, st_rows, me_all, px_all = [], [], [], []
    for c in valid:
        rows = city_events(c, days)
        if not rows:
            continue
        mk = pd.DataFrame(rows).drop_duplicates("token0")
        icaos = mk["icao"].dropna().value_counts()
        icao = icaos.index[0] if len(icaos) else None
        units = mk["unit"].dropna().value_counts().to_dict()
        C.log(f"{c}: {len(mk)} rangos en {mk['event_date'].nunique()} dias | resueltos {mk[mk['won0'].notna()]['event_date'].nunique()} | "
              f"icao={icao} ({icaos.to_dict()}) | unidades {units} | sin parsear {int(mk['kind'].isna().sum())} | "
              f"vol mediana/rango {mk['volume'].median():.0f}")
        last = mk.sort_values("event_date").iloc[-1]
        C.log(f"{c}: descripcion (ultimo evento): {last['desc']!r}")
        if not icao:
            C.log(f"{c}: sin estacion")
            mk_all.append(mk)
            continue
        tz, lat, lon, nm = station_tz(icao)
        st_rows.append((c, icao, tz, lat, lon, nm, ",".join(units)))
        me = iem_metar(icao, FIRST_DAY - dt.timedelta(days=1), today + dt.timedelta(days=2))
        C.log(f"{c} {icao} tz={tz}: METAR IEM {len(me)} reportes, con temperatura {int(me['tmpc'].notna().sum()) if 'tmpc' in me else 0}")
        if len(me):
            me.insert(0, "city", c)
            me_all.append(me)
        mx = local_day_max(me, tz) if len(me) else {}
        mk["keep"] = [keep_token(r, mx.get(r["event_date"])) for _, r in mk.iterrows()]
        mk["tz"] = tz
        mk_all.append(mk)
        todo = mk[mk["keep"]]
        C.log(f"{c}: precios para {len(todo)} de {len(mk)} rangos")

        def one(r):
            a, b = window_for(r["event_date"], tz)
            pts, st, _ = K.ph_series(r["token0"], a, b)
            return [(r["token0"], int(x["timestamp"]), float(x["price"]), x.get("resolution_seconds")) for x in pts]
        with ThreadPoolExecutor(max_workers=6) as ex:
            for ser in ex.map(one, [r for _, r in todo.iterrows()]):
                px_all += ser
        C.log(f"{c}: acumulado {len(px_all)} puntos de precio")
    if mk_all:
        pd.concat(mk_all, ignore_index=True).to_csv(f"{o}/cities_markets_s{shard}.csv.gz", index=False)
    if st_rows:
        pd.DataFrame(st_rows, columns=["city", "icao", "tz", "lat", "lon", "name", "units"]).to_csv(f"{o}/cities_stations_s{shard}.csv", index=False)
    if me_all:
        pd.concat(me_all, ignore_index=True).to_csv(f"{o}/cities_metar_iem_s{shard}.csv.gz", index=False)
    pd.DataFrame(px_all, columns=["token", "t", "p", "res"]).to_csv(f"{o}/cities_prices_s{shard}.csv.gz", index=False)
    C.log("LISTO")


if __name__ == "__main__":
    main()
