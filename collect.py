#!/usr/bin/env python3
"""Recolector de datos para probar hipótesis (corre en GitHub Actions).

Escribe en data/:
  markets.csv.gz   mercados resueltos de Polymarket (general + BTC por precio)
  prices.csv.gz    historial horario del token 0 de cada mercado (token, t, p)
  candles.csv.gz   velas 1h de Binance spot (sym, close_ts, open, high, low, close, volume)
  funding.csv.gz   funding horario de Hyperliquid (coin, time, rate, premium)
"""
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests

GAMMA = "https://gamma-api.polymarket.com"
CLOB = "https://clob.polymarket.com"
HL = "https://api.hyperliquid.xyz/info"
BIN = ["https://data-api.binance.vision", "https://api.binance.com"]
H = 3600
START = "2024-01-01T00:00:00Z"
START_TS = 1704067200
NOW = int(time.time())
os.makedirs("data", exist_ok=True)

COINS = ["BTC", "ETH", "SOL", "XRP", "DOGE", "BNB", "ADA", "AVAX", "LINK", "SUI",
         "LTC", "DOT", "NEAR", "APT", "ARB", "OP", "INJ", "TIA", "WIF", "PEPE"]
BTC_RX = re.compile(r"\b(bitcoin|btc)\b", re.I)
BTC_STRIKE_RX = re.compile(r"\b(above|below|between|greater than|less than|over|under|reach|hit|dip)\b", re.I)


def get(url, params=None, tries=5):
    for i in range(tries):
        try:
            r = requests.get(url, params=params, timeout=40, headers={"User-Agent": "research/1.0"})
            if r.status_code == 429:
                time.sleep(3 * (i + 1)); continue
            if r.status_code in (400, 403, 404, 422, 451):
                return None
            if r.status_code >= 500:
                time.sleep(2 * (i + 1)); continue
            return r.json()
        except Exception:  # noqa: BLE001
            time.sleep(2 * (i + 1))
    return None


def post(url, body, tries=5):
    for i in range(tries):
        try:
            r = requests.post(url, json=body, timeout=40)
            if r.status_code == 429:
                time.sleep(3 * (i + 1)); continue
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


def page_events(params, max_pages, label):
    out, off = [], 0
    for _ in range(max_pages):
        p = dict(params, limit=100, offset=off)
        d = get(f"{GAMMA}/events", p)
        if d is None and "order" in p:
            params = {k: v for k, v in params.items() if k not in ("order", "ascending")}
            continue
        if not d:
            break
        out += d
        off += 100
        if off % 1000 == 0:
            print(f"  {label}: {len(out)} eventos", flush=True)
    return out


def market_rows(events, group):
    rows = []
    for ev in events:
        tags = ",".join(sorted({(t.get("slug") or t.get("label") or "") for t in (ev.get("tags") or []) if isinstance(t, dict)}))
        for m in ev.get("markets") or []:
            try:
                toks = json.loads(m.get("clobTokenIds") or "[]")
                outs = json.loads(m.get("outcomes") or "[]")
                prices = json.loads(m.get("outcomePrices") or "[]")
            except (TypeError, ValueError):
                continue
            if len(toks) != 2 or len(outs) != 2:
                continue
            won = None
            try:
                p0 = float(prices[0])
                won = 1 if p0 > 0.99 else (0 if p0 < 0.01 else None)
            except (IndexError, TypeError, ValueError):
                pass
            if won is None:
                continue
            q = m.get("question") or ""
            if group == "btc" and not (BTC_RX.search(q) and BTC_STRIKE_RX.search(q)):
                continue
            try:
                vol = float(m.get("volumeNum") or m.get("volume") or 0)
            except (TypeError, ValueError):
                vol = 0.0
            rows.append({"market_id": m.get("id"), "token0": toks[0], "token1": toks[1],
                         "question": q, "event_title": ev.get("title"), "tags": tags,
                         "outcome0": outs[0], "outcome1": outs[1], "won0": won, "volume": vol,
                         "start_ts": ts(m.get("startDate")) or ts(ev.get("startDate")),
                         "end_ts": ts(m.get("endDate")) or ts(ev.get("endDate")),
                         "closed_ts": ts(m.get("closedTime")), "group": group})
    return rows


def history(token, s, e):
    d = get(f"{CLOB}/prices-history", {"market": token, "interval": "max", "fidelity": 60})
    pts = (d or {}).get("history") or []
    if len(pts) >= 12:
        return pts
    pts, s = [], max(s or START_TS, START_TS)
    stop = min((e or NOW) + 3 * 86400, NOW)
    while s < stop:
        x = min(s + 14 * 86400, stop)
        d = get(f"{CLOB}/prices-history", {"market": token, "startTs": s, "endTs": x, "fidelity": 60})
        pts += (d or {}).get("history") or []
        s = x
    return pts


def main():
    t0 = time.time()
    print("== Polymarket: eventos generales", flush=True)
    gen = page_events({"closed": "true", "end_date_min": START, "volume_min": 50000,
                       "order": "volume", "ascending": "false"}, 60, "general")
    print("== Polymarket: eventos BTC", flush=True)
    btc_ev = []
    for slug in ("bitcoin", "crypto-prices", "crypto"):
        btc_ev += page_events({"closed": "true", "end_date_min": "2024-06-01T00:00:00Z", "tag_slug": slug,
                               "volume_min": 10000, "order": "volume", "ascending": "false"}, 80, f"btc/{slug}")
    rows = market_rows(gen, "general") + market_rows(btc_ev, "btc")
    mk = pd.DataFrame(rows).drop_duplicates("token0")
    gen_mk = mk[mk.group == "general"].sort_values("volume", ascending=False).head(4500)
    btc_mk = mk[mk.group == "btc"].sort_values("volume", ascending=False).head(3500)
    mk = pd.concat([gen_mk, btc_mk]).drop_duplicates("token0")
    mk.to_csv("data/markets.csv.gz", index=False)
    print(f"  mercados: {len(mk)} (general {len(gen_mk)}, btc {len(btc_mk)})  [{time.time()-t0:.0f}s]", flush=True)

    print("== Polymarket: historiales", flush=True)
    recs, done = [], 0
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(history, r.token0, r.start_ts, r.closed_ts or r.end_ts): r.token0 for r in mk.itertuples()}
        for f in as_completed(futs):
            tok = futs[f]
            try:
                for p in f.result():
                    recs.append((tok, int(p["t"]), float(p["p"])))
            except Exception:  # noqa: BLE001
                pass
            done += 1
            if done % 500 == 0:
                print(f"  {done}/{len(mk)} historiales, {len(recs)} puntos [{time.time()-t0:.0f}s]", flush=True)
    pd.DataFrame(recs, columns=["token", "t", "p"]).to_csv("data/prices.csv.gz", index=False)

    print("== Binance velas 1h", flush=True)
    cr = []
    for c in COINS:
        sym = "PEPE" if c == "PEPE" else c
        got = False
        for base in BIN:
            cur, rows_c = (START_TS - 30 * 86400) * 1000, []
            while cur < NOW * 1000:
                d = get(f"{base}/api/v3/klines", {"symbol": f"{sym}USDT", "interval": "1h", "startTime": cur, "limit": 1000})
                if not d:
                    break
                rows_c += d
                cur = d[-1][0] + H * 1000
            if rows_c:
                cr += [(c, r[0] // 1000 + H, float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[7])) for r in rows_c]
                got = True
                break
        print(f"  {c}: {'ok' if got else 'sin datos'}", flush=True)
    pd.DataFrame(cr, columns=["sym", "close_ts", "open", "high", "low", "close", "quote_volume"]) \
        .drop_duplicates(["sym", "close_ts"]).to_csv("data/candles.csv.gz", index=False)

    print("== Hyperliquid funding", flush=True)
    fr = []
    hl_name = {"PEPE": "kPEPE"}
    for c in COINS:
        coin, cur, n = hl_name.get(c, c), (START_TS - 30 * 86400) * 1000, 0
        while cur < NOW * 1000:
            d = post(HL, {"type": "fundingHistory", "coin": coin, "startTime": cur})
            if not d:
                break
            fr += [(c, int(x["time"]) // 1000, float(x["fundingRate"]), float(x.get("premium") or 0)) for x in d]
            n += len(d)
            nxt = int(d[-1]["time"]) + 1
            if nxt <= cur or len(d) < 2:
                break
            cur = nxt
            time.sleep(0.1)
        print(f"  {c}: {n}", flush=True)
    pd.DataFrame(fr, columns=["coin", "time", "rate", "premium"]).drop_duplicates(["coin", "time"]) \
        .to_csv("data/funding.csv.gz", index=False)
    print(f"LISTO en {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
