#!/usr/bin/env python3
"""Recolector v2 (corre en GitHub Actions, un trabajo por fuente).

  python collect2.py pm_new   -> mercados resueltos de Polymarket + sus primeros 10 días (horario)
  python collect2.py sports   -> partidos NBA/NFL/MLB/NHL en Kalshi y Polymarket (horario)
  python collect2.py wide     -> Binance 4h de todos los pares USDT + Hyperliquid diario/4h
  python collect2.py m5       -> Binance 5m del top 20, últimos 12 meses
Salida en out/<trabajo>/*.csv.gz
"""
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests

GAMMA = "https://gamma-api.polymarket.com"
CLOB = "https://clob.polymarket.com"
KAL = "https://api.elections.kalshi.com/trade-api/v2"
HL = "https://api.hyperliquid.xyz/info"
BIN = "https://data-api.binance.vision"
H, D = 3600, 86400
NOW = int(time.time())
S = requests.Session()
S.headers["User-Agent"] = "research/2.0"


def get(url, params=None, tries=6):
    for i in range(tries):
        try:
            r = S.get(url, params=params, timeout=40)
            if r.status_code == 429:
                time.sleep(2 + 3 * i); continue
            if r.status_code in (400, 403, 404, 422, 451):
                return None
            if r.status_code >= 500:
                time.sleep(2 * (i + 1)); continue
            return r.json()
        except Exception:  # noqa: BLE001
            time.sleep(2 * (i + 1))
    return None


def post(body, tries=6):
    for i in range(tries):
        try:
            r = S.post(HL, json=body, timeout=40)
            if r.status_code == 429:
                time.sleep(5 + 5 * i); continue
            if r.status_code >= 400:
                time.sleep(2 * (i + 1)); continue
            return r.json()
        except Exception:  # noqa: BLE001
            time.sleep(2 * (i + 1))
    return None


def ts(s):
    if not s:
        return None
    try:
        t = pd.Timestamp(s)
        t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
        return int(t.timestamp())
    except Exception:  # noqa: BLE001
        return None


def out(job):
    p = f"out/{job}"
    os.makedirs(p, exist_ok=True)
    return p


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def page_events(params, max_pages, label):
    res, off = [], 0
    for _ in range(max_pages):
        d = get(f"{GAMMA}/events", dict(params, limit=100, offset=off))
        if d is None and "order" in params:
            params = {k: v for k, v in params.items() if k not in ("order", "ascending")}
            continue
        if not d:
            break
        res += d
        off += 100
        if off % 2000 == 0:
            log(f"{label}: {len(res)} eventos")
    return res


def pm_history(token, s, e):
    pts, s = [], int(s)
    e = int(min(e, NOW))
    while s < e:
        x = min(s + 14 * D, e)
        d = get(f"{CLOB}/prices-history", {"market": token, "startTs": s, "endTs": x, "fidelity": 60})
        pts += (d or {}).get("history") or []
        s = x
    return pts


def pm_rows(events, sports=False):
    rows = []
    for ev in events:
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
            won = 1 if p0 > 0.99 else (0 if p0 < 0.01 else None)
            if won is None:
                continue
            q = m.get("question") or ""
            if sports:
                o = [str(x).lower() for x in outs]
                smt = (m.get("sportsMarketType") or "").lower()
                if smt and smt != "moneyline":
                    continue
                if not smt and ({"yes", "no"} & set(o) or {"over", "under"} & set(o) or
                                re.search(r"spread|o/u|total|1h|half|quarter|points|draw", q, re.I)):
                    continue
            try:
                vol = float(m.get("volumeNum") or m.get("volume") or 0)
            except (TypeError, ValueError):
                vol = 0.0
            rows.append({"market_id": m.get("id"), "token0": toks[0], "question": q, "event_title": ev.get("title"),
                         "outcome0": outs[0], "outcome1": outs[1], "won0": won, "volume": vol,
                         "created_ts": ts(m.get("createdAt")), "start_ts": ts(m.get("startDate")) or ts(ev.get("startDate")),
                         "end_ts": ts(m.get("endDate")) or ts(ev.get("endDate")), "closed_ts": ts(m.get("closedTime")),
                         "game_ts": ts(m.get("gameStartTime")) or ts(ev.get("startTime")),
                         "tags": ",".join(sorted({(t.get("slug") or "") for t in (ev.get("tags") or []) if isinstance(t, dict)}))})
    return pd.DataFrame(rows).drop_duplicates("token0") if rows else pd.DataFrame()


def fetch_histories(mk, window, label, workers=8):
    recs, done = [], 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(pm_history, r.token0, *window(r)): r.token0 for r in mk.itertuples()}
        for f in as_completed(futs):
            tok = futs[f]
            try:
                recs += [(tok, int(p["t"]), float(p["p"])) for p in f.result()]
            except Exception:  # noqa: BLE001
                pass
            done += 1
            if done % 1000 == 0:
                log(f"{label}: {done}/{len(mk)} historiales, {len(recs)} puntos")
    return pd.DataFrame(recs, columns=["token", "t", "p"])


# --------------------------------------------------------------------------- jobs

def job_pm_new():
    o = out("pm_new")
    ev = page_events({"closed": "true", "end_date_min": "2024-01-01T00:00:00Z", "volume_min": 10000,
                      "order": "volume", "ascending": "false"}, 220, "pm_new")
    mk = pm_rows(ev)
    mk = mk[mk["start_ts"].notna()].sort_values("volume", ascending=False).head(14000)
    mk.to_csv(f"{o}/markets.csv.gz", index=False)
    log(f"pm_new: {len(mk)} mercados")
    px = fetch_histories(mk, lambda r: (max(r.start_ts, 1704067200) - D, min(r.start_ts + 10 * D, (r.closed_ts or r.end_ts or NOW))), "pm_new")
    px.to_csv(f"{o}/prices.csv.gz", index=False)


KAL_SERIES = ["KXNBAGAME", "KXNFLGAME", "KXMLBGAME", "KXNHLGAME", "KXNCAAFGAME", "KXNCAAMBGAME"]
PM_SPORT_TAGS = ["nba", "nfl", "mlb", "nhl", "cfb", "ncaab", "college-football", "college-basketball"]


def kal_list(path, series):
    res, cur = [], ""
    for _ in range(200):
        p = {"series_ticker": series, "limit": 1000}
        if path == "/markets":
            p["status"] = "settled"
        if cur:
            p["cursor"] = cur
        d = get(f"{KAL}{path}", p)
        if not d:
            break
        res += d.get("markets") or []
        cur = d.get("cursor") or ""
        if not cur:
            break
    return res


def kal_candles(m):
    tk, ser = m["ticker"], m["series"]
    e = ts(m.get("close_time")) or NOW
    s = max(ts(m.get("open_time")) or e - 7 * D, e - 7 * D)
    url = f"{KAL}/historical/markets/{tk}/candlesticks" if m["hist"] else f"{KAL}/series/{ser}/markets/{tk}/candlesticks"
    d = get(url, {"start_ts": s, "end_ts": e, "period_interval": 60})
    if d is None and m["hist"]:
        d = get(f"{KAL}/series/{ser}/markets/{tk}/candlesticks", {"start_ts": s, "end_ts": e, "period_interval": 60})
    def g(c, k):
        x = c.get(k)
        if not isinstance(x, dict):
            return None
        for f in ("close_dollars", "close"):
            v = x.get(f)
            if v is None:
                continue
            try:
                v = float(v)
            except (TypeError, ValueError):
                continue
            return v / 100 if f == "close" and v > 1.5 else v
        return None
    rows = []
    for c in (d or {}).get("candlesticks") or []:
        rows.append((tk, int(c["end_period_ts"]), g(c, "price"), g(c, "yes_bid"), g(c, "yes_ask"),
                     c.get("volume_fp") or c.get("volume")))
    return rows


def job_sports():
    o = out("sports")
    allm = []
    for ser in KAL_SERIES:
        for path, hist in (("/markets", False), ("/historical/markets", True)):
            ms = kal_list(path, ser)
            for m in ms:
                allm.append({"ticker": m.get("ticker"), "event_ticker": m.get("event_ticker"), "series": ser, "hist": hist,
                             "title": m.get("title"), "yes_sub_title": m.get("yes_sub_title"),
                             "rules": (m.get("rules_primary") or "")[:400], "open_time": m.get("open_time"),
                             "close_time": m.get("close_time"), "result": m.get("result"),
                             "volume": m.get("volume_fp") or m.get("volume")})
            log(f"kalshi {ser} {path}: {len(ms)}")
    km = pd.DataFrame(allm).drop_duplicates("ticker", keep="last")
    km = km[km["result"].isin(["yes", "no"])]
    km.to_csv(f"{o}/kalshi_markets.csv.gz", index=False)
    log(f"kalshi mercados: {len(km)}")
    rows, done = [], 0
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(kal_candles, m) for m in km.to_dict("records")]
        for f in as_completed(futs):
            try:
                rows += f.result()
            except Exception:  # noqa: BLE001
                pass
            done += 1
            if done % 2000 == 0:
                log(f"kalshi velas: {done}/{len(km)}")
    pd.DataFrame(rows, columns=["ticker", "t", "price", "bid", "ask", "volume"]).to_csv(f"{o}/kalshi_candles.csv.gz", index=False)

    evs = []
    for tag in PM_SPORT_TAGS:
        evs += page_events({"closed": "true", "end_date_min": "2025-01-01T00:00:00Z", "tag_slug": tag, "volume_min": 5000,
                            "order": "volume", "ascending": "false"}, 120, f"pm {tag}")
    pm = pm_rows(evs, sports=True)
    pm.to_csv(f"{o}/pm_markets.csv.gz", index=False)
    log(f"polymarket partidos: {len(pm)}")
    ref = lambda r: (r.game_ts or r.end_ts or r.closed_ts or NOW)  # noqa: E731
    px = fetch_histories(pm, lambda r: (ref(r) - 5 * D, ref(r) + D), "pm sports")
    px.to_csv(f"{o}/pm_prices.csv.gz", index=False)


def job_wide():
    o = out("wide")
    info = get(f"{BIN}/api/v3/exchangeInfo") or {}
    syms = [s["symbol"] for s in info.get("symbols", []) if s.get("quoteAsset") == "USDT"]
    log(f"binance pares USDT: {len(syms)}")

    def kl(sym):
        rows, cur = [], 1672531200 * 1000
        while cur < NOW * 1000:
            d = get(f"{BIN}/api/v3/klines", {"symbol": sym, "interval": "4h", "startTime": cur, "limit": 1000})
            if not d:
                break
            rows += [(sym, r[0] // 1000 + 4 * H, float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[7]), float(r[10]))
                     for r in d]
            cur = d[-1][0] + 4 * H * 1000
            time.sleep(0.05)
        return rows
    rows, done = [], 0
    with ThreadPoolExecutor(max_workers=4) as ex:
        for f in as_completed([ex.submit(kl, s) for s in syms]):
            try:
                rows += f.result()
            except Exception:  # noqa: BLE001
                pass
            done += 1
            if done % 100 == 0:
                log(f"binance 4h: {done}/{len(syms)}")
    df = pd.DataFrame(rows, columns=["sym", "close_ts", "open", "high", "low", "close", "quote_volume", "taker_buy_quote"])
    df.to_csv(f"{o}/binance_4h.csv.gz", index=False)

    meta = post({"type": "meta"}) or {}
    uni = meta.get("universe") or []
    pd.DataFrame(uni).to_csv(f"{o}/hl_meta.csv.gz", index=False)
    log(f"hyperliquid perps: {len(uni)}")
    hr = []
    for i, u in enumerate(uni):
        c = u.get("name")
        for iv, start in (("1d", 1672531200), ("4h", NOW - 5000 * 4 * H)):
            d = post({"type": "candleSnapshot", "req": {"coin": c, "interval": iv, "startTime": start * 1000, "endTime": NOW * 1000}})
            for x in d or []:
                hr.append((c, iv, int(x["t"]) // 1000, float(x["o"]), float(x["h"]), float(x["l"]), float(x["c"]), float(x["v"])))
            time.sleep(3.0 if iv == "4h" else 1.5)
        if i % 50 == 0:
            log(f"hyperliquid velas: {i}/{len(uni)}")
    pd.DataFrame(hr, columns=["coin", "interval", "open_ts", "open", "high", "low", "close", "volume"]).to_csv(f"{o}/hl_candles.csv.gz", index=False)


TOP20 = ["BTC", "ETH", "SOL", "XRP", "DOGE", "BNB", "ADA", "AVAX", "LINK", "SUI",
         "LTC", "DOT", "NEAR", "APT", "ARB", "OP", "INJ", "TIA", "WIF", "PEPE"]


def job_m5():
    o = out("m5")
    start = NOW - 365 * D

    def kl(c):
        rows, cur = [], start * 1000
        while cur < NOW * 1000:
            d = get(f"{BIN}/api/v3/klines", {"symbol": f"{c}USDT", "interval": "5m", "startTime": cur, "limit": 1000})
            if not d:
                break
            rows += [(c, r[0] // 1000 + 300, float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[7]), float(r[10]), int(r[8]))
                     for r in d]
            cur = d[-1][0] + 300 * 1000
            time.sleep(0.03)
        log(f"5m {c}: {len(rows)}")
        return rows
    rows = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        for f in as_completed([ex.submit(kl, c) for c in TOP20]):
            rows += f.result()
    df = pd.DataFrame(rows, columns=["sym", "close_ts", "open", "high", "low", "close", "quote_volume", "taker_buy_quote", "trades"])
    df.to_csv(f"{o}/binance_5m.csv.gz", index=False)


if __name__ == "__main__":
    t0 = time.time()
    {"pm_new": job_pm_new, "sports": job_sports, "wide": job_wide, "m5": job_m5}[sys.argv[1]]()
    log(f"LISTO {sys.argv[1]} en {time.time()-t0:.0f}s")
