#!/usr/bin/env python3
"""Recolector acotado de deportes: solo NBA y NFL desde 2025-06, con límites de tiempo por fase.
Reutiliza funciones de collect2.py. Salida: out/sports_lite/
"""
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

import collect2 as C

SINCE = 1748736000  # 2025-06-01
SERIES = ["KXNBAGAME", "KXNFLGAME"]


def kal_list(series, max_pages=30):
    res = []
    for path in ("/markets", "/historical/markets"):
        cur = ""
        for _ in range(max_pages):
            p = {"series_ticker": series, "limit": 1000}
            if path == "/markets":
                p["min_close_ts"] = SINCE
            if cur:
                p["cursor"] = cur
            d = C.get(f"{C.KAL}{path}", p, tries=3)
            if not d:
                break
            for m in d.get("markets") or []:
                m["_hist"] = path != "/markets"
                res.append(m)
            cur = d.get("cursor") or ""
            if not cur:
                break
    return res


def main():
    t0 = time.time()
    o = C.out("sports_lite")
    allm = []
    for ser in SERIES:
        ms = kal_list(ser)
        for m in ms:
            if (C.ts(m.get("close_time")) or 0) < SINCE:
                continue
            allm.append({"ticker": m.get("ticker"), "event_ticker": m.get("event_ticker"), "series": ser, "hist": m["_hist"],
                         "title": m.get("title"), "yes_sub_title": m.get("yes_sub_title"),
                         "rules": (m.get("rules_primary") or "")[:400], "open_time": m.get("open_time"),
                         "close_time": m.get("close_time"), "result": m.get("result"),
                         "volume": m.get("volume_fp") or m.get("volume")})
        C.log(f"kalshi {ser}: {len(ms)} listados")
    km = pd.DataFrame(allm).drop_duplicates("ticker", keep="last")
    km = km[km["result"].isin(["yes", "no"])]
    km.to_csv(f"{o}/kalshi_markets.csv.gz", index=False)
    C.log(f"kalshi mercados resueltos desde 2025-06: {len(km)}")

    rows, done, deadline = [], 0, time.time() + 25 * 60
    with ThreadPoolExecutor(max_workers=5) as ex:
        futs = [ex.submit(C.kal_candles, m) for m in km.to_dict("records")]
        for f in as_completed(futs):
            try:
                rows += f.result()
            except Exception:  # noqa: BLE001
                pass
            done += 1
            if done % 500 == 0:
                C.log(f"kalshi velas: {done}/{len(km)}")
            if time.time() > deadline:
                C.log("límite de tiempo en velas de Kalshi; guardo lo que hay")
                for x in futs:
                    x.cancel()
                break
    pd.DataFrame(rows, columns=["ticker", "t", "price", "bid", "ask", "volume"]).to_csv(f"{o}/kalshi_candles.csv.gz", index=False)

    evs = []
    for tag in ("nba", "nfl"):
        evs += C.page_events({"closed": "true", "end_date_min": "2025-06-01T00:00:00Z", "tag_slug": tag, "volume_min": 20000,
                              "order": "volume", "ascending": "false"}, 40, f"pm {tag}")
    pm = C.pm_rows(evs, sports=True)
    pm.to_csv(f"{o}/pm_markets.csv.gz", index=False)
    C.log(f"polymarket partidos: {len(pm)}")
    ref = lambda r: (r.game_ts or r.end_ts or r.closed_ts or C.NOW)  # noqa: E731
    px = C.fetch_histories(pm, lambda r: (ref(r) - 5 * C.D, ref(r) + C.D), "pm sports")
    px.to_csv(f"{o}/pm_prices.csv.gz", index=False)
    C.log(f"LISTO en {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
