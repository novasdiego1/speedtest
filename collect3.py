#!/usr/bin/env python3
"""Funding de perps para monedas recién listadas en Binance (días -1 a +35 tras el listado).

Fuentes: Binance Futures (fapi) e Hyperliquid. Salida: out/funding_listings/funding.csv.gz
"""
import json
import os
import time

import pandas as pd
import requests

D = 86400
S = requests.Session()


def get(url, params, tries=4):
    for i in range(tries):
        try:
            r = S.get(url, params=params, timeout=30)
            if r.status_code in (400, 403, 404, 451):
                return None, r.status_code
            if r.status_code == 429:
                time.sleep(5 * (i + 1)); continue
            if r.status_code >= 500:
                time.sleep(2 * (i + 1)); continue
            return r.json(), 200
        except Exception:  # noqa: BLE001
            time.sleep(2 * (i + 1))
    return None, 0


def hl(coin, s, e):
    for i in range(4):
        try:
            r = S.post("https://api.hyperliquid.xyz/info", json={"type": "fundingHistory", "coin": coin,
                                                                 "startTime": s * 1000, "endTime": e * 1000}, timeout=30)
            if r.status_code == 429:
                time.sleep(5 * (i + 1)); continue
            if r.status_code >= 400:
                return []
            return r.json() or []
        except Exception:  # noqa: BLE001
            time.sleep(2 * (i + 1))
    return []


def main():
    os.makedirs("out/funding_listings", exist_ok=True)
    lst = json.load(open("listings.json"))
    rows, codes = [], {}
    for x in lst:
        s, e = x["t0"] - D, x["t0"] + 35 * D
        for name in (x["coin"], "1000" + x["coin"]):
            d, code = get("https://fapi.binance.com/fapi/v1/fundingRate", {"symbol": f"{name}USDT", "startTime": s * 1000,
                                                                           "endTime": e * 1000, "limit": 1000})
            codes[code] = codes.get(code, 0) + 1
            if d:
                rows += [("binance", x["coin"], int(f["fundingTime"]) // 1000, float(f["fundingRate"])) for f in d]
                break
        for name in (x["coin"], "k" + x["coin"]):
            cur, got = s, []
            while cur < e:
                d = hl(name, cur, e)
                if not d:
                    break
                got += d
                nxt = int(d[-1]["time"]) // 1000 + 1
                if nxt <= cur or len(d) < 500:
                    break
                cur = nxt
            if got:
                rows += [("hyperliquid", x["coin"], int(f["time"]) // 1000, float(f["fundingRate"])) for f in got]
                break
            time.sleep(0.3)
    print("binance fapi códigos:", codes, flush=True)
    df = pd.DataFrame(rows, columns=["venue", "coin", "time", "rate"])
    print(df.groupby("venue")["coin"].nunique(), flush=True)
    df.to_csv("out/funding_listings/funding.csv.gz", index=False)


if __name__ == "__main__":
    main()
