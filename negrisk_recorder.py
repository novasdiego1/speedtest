#!/usr/bin/env python3
"""NR1: registrador SOLO DE LECTURA de arbitraje de conjunto completo en eventos negRisk de Polymarket.

  python negrisk_recorder.py <minutos> <segmento>

Hipotesis fijada antes de mirar nada: en un evento negRisk con todos sus resultados nombrados (no 'augmented'), exactamente un "Si" gana.
  A) comprar el "Si" de todos los mercados abiertos cuesta sum(costo_si); paga 1. Ganancia por conjunto = 1 - sum(costo_si).
  B) comprar el "No" de todos paga n-1. Ganancia por conjunto = (n-1) - sum(costo_no).
Costo efectivo de un token = min(mejor venta del token, 1 - mejor compra del token contrario) (se cruzan por complemento).
Se exige que TODOS los mercados no cerrados del evento acepten ordenes y tengan libro; si no, el evento se salta ese ciclo.
Cada ~60 s se leen los libros (POST /books) de todos los tokens. No se envian ordenes.
Criterio para decir que hay algo ejecutable (fijado de antemano, ver analisis/nr1_report.py): >= 20 episodios distintos (evento-direccion) con
ganancia >= 2c por conjunto, tamano >= 20 conjuntos, que duren >= 2 ciclos seguidos, y rendimiento anualizado mediano >= 15% sobre el capital
inmovilizado hasta la fecha de cierre. Las comisiones se cubren con el margen de 2c (no se asumen comisiones adicionales).
"""
import json
import sys
import time

import pandas as pd

import collect2 as C
import collect5 as K5
from live_dead_recorder import best_ask, best_bids, books

CYCLE_S = 60
MIN_EDGE_LOG = -0.03


def jl(x):
    if isinstance(x, str):
        try:
            return json.loads(x)
        except Exception:  # noqa: BLE001
            return None
    return x


def _parse_event(e, out):
    if not (e.get("enableNegRisk") or e.get("negRisk")) or e.get("negRiskAugmented"):
        return
    mk = []
    for m in e.get("markets") or []:
        if m.get("closed"):
            continue
        ids = jl(m.get("clobTokenIds"))
        if not ids or len(ids) != 2 or not m.get("acceptingOrders", True) or not m.get("enableOrderBook", True) or not m.get("active", True):
            return
        mk.append((str(ids[0]), str(ids[1])))
    if len(mk) < 3:
        return
    end = pd.to_datetime(e.get("endDate"), utc=True, errors="coerce")
    out[e["slug"]] = dict(end=end.timestamp() if end is not None and end == end else None, vol=float(e.get("volume") or 0), mk=mk, title=(e.get("title") or "")[:80])


def _keyset(out):
    """Pagina con /events/keyset (el offset se corta en 2100). Devuelve cuantos eventos leyo, o 0 si el formato no sirve."""
    cur, n_all, first = None, 0, True
    for _ in range(400):
        params = {"active": "true", "closed": "false", "limit": 100}
        if cur:
            params["after_cursor"] = cur
        js = K5.get_json(f"{C.GAMMA}/events/keyset", params, label="gamma keyset")
        if js is None:
            return n_all
        lst, nxt = None, None
        if isinstance(js, list):
            lst = js
        elif isinstance(js, dict):
            if first:
                C.log("keyset: claves " + str({k: (len(v) if isinstance(v, list) else str(v)[:40]) for k, v in js.items()}))
            for k, v in js.items():
                if isinstance(v, list) and v and isinstance(v[0], dict) and "slug" in v[0]:
                    lst = v
                if "cursor" in k.lower() and isinstance(v, str) and v:
                    nxt = v
        first = False
        if not lst:
            return n_all
        n_all += len(lst)
        for e in lst:
            _parse_event(e, out)
        if not nxt:
            return n_all
        cur = nxt
    return n_all


def refresh_events():
    """Eventos negRisk abiertos y sin 'augmented': {slug: dict(end, vol, mk=[(tok_yes, tok_no)])}."""
    out = {}
    n_all = _keyset(out)
    C.log(f"keyset: eventos leidos {n_all}, negRisk completos {len(out)}")
    if n_all < 3000:  # keyset no sirvio: union de varios ordenes con offset (tope 2100 por orden)
        for order in ("volume", "liquidity", "startDate", "endDate", "id"):
            for asc in ("false", "true"):
                off = 0
                while off <= 2000:
                    js = K5.get_json(f"{C.GAMMA}/events", {"active": "true", "closed": "false", "archived": "false", "limit": 100, "offset": off,
                                                          "order": order, "ascending": asc}, label=f"gamma {order}")
                    if not js:
                        break
                    n_all += len(js)
                    for e in js:
                        _parse_event(e, out)
                    if len(js) < 100:
                        break
                    off += 100
        C.log(f"offset con varios ordenes: negRisk completos {len(out)}")
    C.log(f"eventos negRisk completos con >=3 mercados abiertos: {len(out)}; tokens {2 * sum(len(v['mk']) for v in out.values())}")
    return out


def eff_cost(book_self, book_other):
    """(costo, tamano) de comprar el token: min(mejor venta propia, 1 - mejor compra del contrario)."""
    c = []
    a = best_ask(book_self)
    if a:
        c.append((a[0][0], a[0][1]))
    b = best_bids(book_other)
    if b:
        c.append((1 - b[0][0], b[0][1]))
    return min(c, key=lambda z: z[0]) if c else None


def event_edges(mk, bk):
    """A y B se calculan por separado: cada uno solo necesita los costos de su lado (None si falta alguno)."""
    cy, cn = [], []
    for ty, tn in mk:
        by, bn = bk.get(ty), bk.get(tn)
        cy.append(eff_cost(by, bn))
        cn.append(eff_cost(bn, by))
    n = len(mk)
    r = dict(n=n, sumA=None, edgeA=None, sizeA=None, sumB=None, edgeB=None, sizeB=None)
    if all(x is not None for x in cy):
        r["sumA"] = sum(x[0] for x in cy)
        r["edgeA"] = 1 - r["sumA"]
        r["sizeA"] = min(x[1] for x in cy)
    if all(x is not None for x in cn):
        r["sumB"] = sum(x[0] for x in cn)
        r["edgeB"] = (n - 1) - r["sumB"]
        r["sizeB"] = min(x[1] for x in cn)
    return r if (r["edgeA"] is not None or r["edgeB"] is not None) else None


def selftest():
    mk = [("y1", "n1"), ("y2", "n2"), ("y3", "n3")]
    bk = {}
    for i in (1, 2, 3):
        bk[f"y{i}"] = {"asks": [{"price": "0.30", "size": "50"}], "bids": [{"price": "0.28", "size": "10"}]}
        bk[f"n{i}"] = {"asks": [{"price": "0.74", "size": "40"}], "bids": [{"price": "0.69", "size": "30"}]}
    r = event_edges(mk, bk)
    assert abs(r["edgeA"] - 0.10) < 1e-9 and r["sizeA"] == 50      # costo Si = min(0.30, 1-0.69=0.31) = 0.30 -> 0.9 ; tam del 0.30 = 50
    assert abs(r["sumB"] - 3 * min(0.74, 1 - 0.28)) < 1e-9 and abs(r["edgeB"] - (2 - 3 * 0.72)) < 1e-9
    assert event_edges(mk, {k: v for k, v in bk.items() if k not in ("n3", "y3")}) is None
    r2 = event_edges(mk, {k: v for k, v in bk.items() if k != "n3"})   # sin libro del "No" 3: A y B siguen salen por complemento
    assert r2 is not None and r2["edgeA"] is not None
    bk2 = dict(bk)
    bk2["y3"], bk2["n3"] = {"asks": [], "bids": []}, {"asks": [], "bids": []}
    r3 = event_edges(mk, bk2)
    assert r3 is None
    bk3 = dict(bk)
    bk3["y3"] = {"asks": [], "bids": []}
    bk3["n3"] = {"asks": [{"price": "0.74", "size": "40"}], "bids": []}
    r4 = event_edges(mk, bk3)          # falta lado A (ni venta de Si ni compra de No en el 3) pero B se puede
    assert r4 is not None and r4["edgeA"] is None and r4["edgeB"] is not None
    print("OK: autopruebas de NR1")


def main():
    selftest()
    minutes = float(sys.argv[1]) if len(sys.argv) > 1 else 5
    seg = sys.argv[2] if len(sys.argv) > 2 else "0"
    o = C.out("negrisk2")
    ev, last_ref, n, rows, cyc = {}, 0, 0, [], []
    t_end = time.time() + minutes * 60
    while time.time() < t_end:
        t0 = time.time()
        if t0 - last_ref > 1800 or not ev:
            ev = refresh_events()
            last_ref = t0
        toks = [t for v in ev.values() for pair in v["mk"] for t in pair]
        bk = books(toks) if toks else {}
        ts = int(time.time())
        n_ok, ok_a, ok_b, best_a, best_b = 0, 0, 0, -9.0, -9.0
        for slug, v in ev.items():
            r = event_edges(v["mk"], bk)
            if r is None:
                continue
            n_ok += 1
            ea, eb = r["edgeA"], r["edgeB"]
            if ea is not None:
                ok_a += 1
                best_a = max(best_a, ea)
            if eb is not None:
                ok_b += 1
                best_b = max(best_b, eb)
            if (ea is not None and ea >= MIN_EDGE_LOG) or (eb is not None and eb >= MIN_EDGE_LOG):
                days = (v["end"] - ts) / 86400 if v["end"] else None
                rd = lambda x: None if x is None else round(x, 4)  # noqa: E731
                rows.append((ts, slug, r["n"], rd(r["sumA"]), rd(ea), r["sizeA"], rd(r["sumB"]), rd(eb), r["sizeB"], days, v["vol"]))
        cyc.append((ts, len(ev), len(toks), len(bk), n_ok, ok_a, ok_b, round(best_a, 4), round(best_b, 4), round(time.time() - t0, 1)))
        n += 1
        if n % 10 == 1:
            C.log(f"ciclo {n}: eventos {len(ev)}, tokens {len(toks)}, libros {len(bk)}, eventos con libros A {ok_a} / B {ok_b}, mejor ganancia A {best_a:+.3f} B {best_b:+.3f}, {time.time() - t0:.0f}s")
        if n % 20 == 0:
            flush(o, rows, cyc, seg)
        time.sleep(max(1, CYCLE_S - (time.time() - t0)))
    flush(o, rows, cyc, seg)
    C.log(f"LISTO: {n} ciclos, {len(rows)} filas")


def flush(o, rows, cyc, seg):
    pd.DataFrame(rows, columns=["ts", "slug", "n", "sumA", "edgeA", "sizeA", "sumB", "edgeB", "sizeB", "dias_cierre", "vol"]).to_csv(f"{o}/negrisk_s{seg}.csv.gz", index=False)
    pd.DataFrame(cyc, columns=["ts", "eventos", "tokens", "libros", "eventos_ok", "ok_A", "ok_B", "mejor_A", "mejor_B", "seg_ciclo"]).to_csv(f"{o}/negrisk_cycles_s{seg}.csv", index=False)


if __name__ == "__main__":
    main()
