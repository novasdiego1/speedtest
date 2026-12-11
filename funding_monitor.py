#!/usr/bin/env python3
"""Alerta + paper trading del carry de funding (spot largo + perp corto) en Hyperliquid. Solo lectura: no opera.

  python funding_monitor.py --hours 5.6            (se encadena en tramos desde el workflow)

Reglas (las de analisis/f1_funding_carry.py, fijadas antes):
  - Decision diaria a las 00:00 UTC con 20 monedas. Senal = funding medio de las ultimas 168 h x 8760 (anual).
  - Entrada (posicion en papel): senal >= 20% anual y la moneda no esta en cartera; hasta 5 posiciones, las de mayor senal.
  - Salida: funding medio de las ultimas 72 h < 0, o 30 dias de tenencia.
  - Neto por posicion = funding cobrado - (premium_salida - premium_entrada) - 0.50% de costo ida y vuelta.
  - Cada entrada o salida abre un Issue en el repo (llega por correo al duenio) y queda en data9/funding_monitor/.
Salidas: daily_signals.csv (senal por moneda y dia), paper_positions.csv (posiciones cerradas), state.json, ALERTA.txt.
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time

import requests

HL = "https://api.hyperliquid.xyz/info"
COINS = ["ADA", "APT", "ARB", "AVAX", "BNB", "BTC", "DOGE", "DOT", "ETH", "INJ", "LINK", "LTC", "NEAR", "OP", "PEPE", "SOL", "SUI", "TIA", "WIF", "XRP"]
HL_NAME = {"PEPE": "kPEPE"}
TH_ENTRADA, SLOTS, MAX_DIAS, COSTO = 0.20, 5, 30, 0.005
END_TS = 1798675200          # 2026-12-31 00:00 UTC
OUT = "data9/funding_monitor"
STATE = f"{OUT}/state.json"
S = requests.Session()


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def history(coin, start_s, end_s):
    for i in range(4):
        try:
            r = S.post(HL, json={"type": "fundingHistory", "coin": HL_NAME.get(coin, coin), "startTime": int(start_s * 1000), "endTime": int(end_s * 1000)}, timeout=30)
            if r.status_code == 200:
                return [(int(x["time"]) // 1000, float(x["fundingRate"]), float(x.get("premium") or 0)) for x in r.json()]
            log(f"HL {coin} HTTP {r.status_code} {r.text[:80]!r}")
        except Exception as e:  # noqa: BLE001
            log(f"HL {coin} error {e}")
        time.sleep(3 * (i + 1))
    return []


def signals(pts, h0):
    """pts = [(t, rate, prem)] -> (sig7, sig3, prem_h0, n7) con ventanas (h0-168h, h0] y (h0-72h, h0]."""
    w7 = [r for t, r, p in pts if h0 - 168 * 3600 < t <= h0]
    w3 = [r for t, r, p in pts if h0 - 72 * 3600 < t <= h0]
    if len(w7) < 134 or len(w3) < 58:
        return None
    prem = [p for t, r, p in pts if t <= h0]
    return sum(w7) / len(w7) * 8760, sum(w3) / len(w3) * 8760, (prem[-1] if prem else 0.0), len(w7)


def decide(state, sig, h0, fund_sum):
    """Aplica las reglas del dia. sig = {coin: (sig7, sig3, prem)}; fund_sum(coin, t0, t1) = funding cobrado. Devuelve (cierres, aperturas)."""
    cierres, aperturas = [], []
    for c in list(state["pos"]):
        p = state["pos"][c]
        if c not in sig:
            continue
        held = (h0 - p["t0"]) / 86400
        if sig[c][1] < 0 or held >= MAX_DIAS:
            f = fund_sum(c, p["t0"], h0)
            base = sig[c][2] - p["prem0"]
            neto = f - base - COSTO
            cierres.append(dict(coin=c, t0=p["t0"], t1=h0, dias=round(held, 1), funding=f, base=-base, costo=COSTO, neto=neto, sig7_entrada=p["sig7"]))
            del state["pos"][c]
    cand = sorted(((s[0], c) for c, s in sig.items() if s[0] >= TH_ENTRADA and c not in state["pos"]), reverse=True)
    for s7, c in cand:
        if len(state["pos"]) >= SLOTS:
            break
        state["pos"][c] = dict(t0=h0, prem0=sig[c][2], sig7=s7)
        aperturas.append(dict(coin=c, sig7=s7, prem0=sig[c][2]))
    return cierres, aperturas


def issue(title, body):
    try:
        r = subprocess.run(["gh", "issue", "create", "--title", title, "--body", body], capture_output=True, text=True, timeout=60)
        log("issue:", (r.stdout or r.stderr).strip()[:160])
    except Exception as e:  # noqa: BLE001
        log("issue fallo:", e)


def daily(state, now):
    h0 = int(now // 86400 * 86400)
    data, sig = {}, {}
    for c in COINS:
        pts = history(c, h0 - 10 * 86400, now)
        data[c] = pts
        s = signals(pts, h0)
        if s:
            sig[c] = (s[0], s[1], s[2])
        time.sleep(0.15)
    fs = lambda c, t0, t1: sum(r for t, r, p in data[c] if t0 < t <= t1)
    cierres, aperturas = decide(state, sig, h0, fs)
    day = time.strftime("%Y-%m-%d", time.gmtime(h0))
    new = not os.path.exists(f"{OUT}/daily_signals.csv")
    with open(f"{OUT}/daily_signals.csv", "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["dia", "moneda", "sig7_anual", "sig3_anual", "premium", "en_cartera"])
        for c, (s7, s3, pr) in sorted(sig.items()):
            w.writerow([day, c, round(s7, 4), round(s3, 4), round(pr, 6), int(c in state["pos"])])
    if cierres:
        new = not os.path.exists(f"{OUT}/paper_positions.csv")
        with open(f"{OUT}/paper_positions.csv", "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(cierres[0].keys()))
            if new:
                w.writeheader()
            w.writerows(cierres)
    top = sorted(((s[0], c) for c, s in sig.items()), reverse=True)[:3]
    log(f"{day}: monedas con senal {len(sig)}/{len(COINS)} | top sig7: " + ", ".join(f"{c} {v:.1%}" for v, c in top) + f" | en cartera {list(state['pos'])}")
    if aperturas:
        txt = ", ".join(f"{a['coin']} {a['sig7']:.0%} anual" for a in aperturas)
        open(f"{OUT}/ALERTA.txt", "a").write(f"{day} ENTRADA en papel: {txt}\n")
        issue(f"Funding alto ({day}): {txt}", "El funding medio de 7 dias supero el 20% anual. Se abrio una posicion EN PAPEL (spot largo + perp corto) segun las reglas fijadas en "
              "analisis/f1_funding_carry.py. No se opera dinero. Validar: ver paper_positions.csv al cerrarse (neto debe cubrir el 0.5% de costos).\n\n" + txt)
    for c in cierres:
        open(f"{OUT}/ALERTA.txt", "a").write(f"{day} SALIDA en papel: {c['coin']} neto {c['neto']:+.2%} en {c['dias']} dias\n")
        issue(f"Cierre en papel {c['coin']}: neto {c['neto']:+.2%}", json.dumps(c, indent=1))
    state["last_day"] = day
    json.dump(state, open(STATE, "w"), indent=1)


def run(hours):
    os.makedirs(OUT, exist_ok=True)
    state = json.load(open(STATE)) if os.path.exists(STATE) else {"pos": {}, "last_day": None}
    t_end = min(time.time() + hours * 3600, END_TS)
    while time.time() < t_end:
        now = time.time()
        day = time.strftime("%Y-%m-%d", time.gmtime(now))
        if state["last_day"] != day and now % 86400 >= 300:
            daily(state, now)
        time.sleep(600)
    log("tramo terminado")


def selftest():
    h0 = 1796688000
    pts = [(h0 - k * 3600, 0.0001, 0.0005) for k in range(0, 200)]      # 0.0001/h = 87.6% anual
    s = signals(pts, h0)
    assert s and abs(s[0] - 0.876) < 1e-6 and abs(s[1] - 0.876) < 1e-6
    assert signals(pts[:50], h0) is None
    st = {"pos": {}, "last_day": None}
    sig = {"AAA": (0.5, 0.5, 0.001), "BBB": (0.1, 0.1, 0.0), "CCC": (0.3, 0.3, 0.002)}
    c, a = decide(st, sig, h0, lambda *_: 0)
    assert [x["coin"] for x in a] == ["AAA", "CCC"] and not c
    sig2 = {"AAA": (0.2, -0.01, 0.0015), "CCC": (0.3, 0.3, 0.002)}
    c, a = decide(st, sig2, h0 + 5 * 86400, lambda coin, t0, t1: 0.004)
    assert len(c) == 1 and c[0]["coin"] == "AAA" and abs(c[0]["neto"] - (0.004 - 0.0005 - 0.005)) < 1e-9 and "CCC" in st["pos"]
    print("OK: autopruebas del monitor de funding")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=5.6)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    selftest()
    if not a.selftest:
        run(a.hours)
