#!/usr/bin/env python3
"""Diagnóstico de recompensas y costos para los mercados del bot (solo lectura, ~20 min).

1. Guarda la ficha completa de recompensa que publica Polymarket (incluye 'competitiveness' si existe).
2. Cada minuto: libros SÍ y NO, Q de la competencia según nuestra fórmula y el dato oficial.
3. Comisiones: fee-rate por token y campos de comisión del libro.
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pmbot import config as C  # noqa: E402
from pmbot.core import competition_q, fetch_books, http, parse_book, qmin, score  # noqa: E402

OUT = "diag/out"
os.makedirs(OUT, exist_ok=True)
st = json.load(open("bot_data/state_paper.json"))
mk = {cid: m for cid, m in st["markets"].items() if m.get("active", True)}
cids = set(mk)

# 1) fichas oficiales de recompensa
raw, cur = {}, ""
for _ in range(6):
    p = {"order_by": "rate_per_day", "position": "DESC", "page_size": 500}
    if cur:
        p["next_cursor"] = cur
    d = http("GET", f"{C.CLOB}/rewards/markets/multi", params=p)
    if not d:
        break
    for r in d.get("data") or []:
        if r.get("condition_id") in cids:
            raw[r["condition_id"]] = r
    cur = d.get("next_cursor") or ""
    if not cur or cur == "LTE=" or len(raw) == len(cids):
        break
for cid in cids - set(raw):
    d = http("GET", f"{C.CLOB}/rewards/markets/{cid}")
    if d:
        raw[cid] = d
json.dump(raw, open(f"{OUT}/fichas_recompensa.json", "w"), indent=1)
print("fichas encontradas:", len(raw), "de", len(cids))
for cid, r in raw.items():
    print(mk[cid]["question"][:50], "| campos:", sorted(r.keys()) if isinstance(r, dict) else type(r))

# 3) comisiones
fees = {}
for cid, m in mk.items():
    for k in ("yes", "no"):
        fees[f"{cid}|{k}"] = {"fee_rate": http("GET", f"{C.CLOB}/fee-rate", params={"token_id": m[k]}),
                              "fee_rate_bps": http("GET", f"{C.CLOB}/fee-rate-bps", params={"token_id": m[k]})}
json.dump(fees, open(f"{OUT}/comisiones.json", "w"), indent=1)

# 2) muestreo de libros y Q
rows = []
for i in range(20):
    books = fetch_books([t for m in mk.values() for t in (m["yes"], m["no"])])
    for cid, m in mk.items():
        yb, nb = books.get(m["yes"]), books.get(m["no"])
        if not yb:
            continue
        ybk = parse_book(yb)
        bids, asks, _ = ybk
        if not bids or not asks:
            continue
        mid = (bids[0][0] + asks[0][0]) / 2
        v, size = m["v"], m["size"]
        qb_all = competition_q(ybk, parse_book(nb) if nb else None, mid, v)
        # versión estricta: solo niveles con tamaño >= mínimo (las órdenes chicas no puntúan)
        big = lambda lv: [(p, s) for p, s in lv if s >= size]  # noqa: E731
        nbk = parse_book(nb) if nb else ([], [], 0)
        qb_big = competition_q((big(bids), big(asks), 0), (big(nbk[0]), big(nbk[1]), 0), mid, v)
        off = C.OFFSET_FRAC * v
        qo = qmin(score(v, off) * size, score(v, off) * size, mid)
        rows.append({"t": int(time.time()), "cid": cid, "mid": mid, "spread": asks[0][0] - bids[0][0],
                     "q_nuestro": qo, "q_comp": qb_all, "q_comp_grandes": qb_big,
                     "parte_estimada": qo / (qo + qb_all) if qb_all + qo else None,
                     "niveles_en_rango": sum(1 for p, _ in bids if mid - p < v) + sum(1 for p, _ in asks if p - mid < v),
                     "fee_libro": yb.get("fee_rate_bps") or yb.get("taker_base_fee")})
    if i < 19:
        time.sleep(60)
json.dump(rows, open(f"{OUT}/muestras.json", "w"), indent=1)
print("muestras:", len(rows))
