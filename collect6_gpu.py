"""Sondeo de los mercados de computo/GPU: reglas y precios en Polymarket (Gamma) y donde publica Ornn su historial diario.

Solo registra lo que encuentra (log + JSON en out/gpu/); no opera nada.
"""
import json
import re
import time

import collect2 as C

UA = {"User-Agent": "Mozilla/5.0 (research script; low volume)"}
GAMMA = "https://gamma-api.polymarket.com"


def get(url, **kw):
    for i in range(3):
        try:
            r = C.S.get(url, headers=UA, timeout=60, **kw)
            return r
        except Exception as e:  # noqa: BLE001
            C.log(f"error {url}: {e}")
            time.sleep(3 * (i + 1))
    return None


def probe_ornn(o):
    found = set()
    for u in ["https://data.ornn.com/", "https://data.ornn.com/docs", "https://data.ornn.com/markets/h100-sxm",
              "https://data.ornn.com/docs/quickstart", "https://data.ornn.com/api", "https://api.ornn.com/"]:
        r = get(u)
        if r is None:
            continue
        txt = r.text
        C.log(f"ORNN {u}: HTTP {r.status_code} tipo={r.headers.get('content-type')} bytes={len(txt)} inicio={txt[:300]!r}")
        open(f"{o}/ornn_{re.sub(r'[^a-z0-9]+', '_', u.lower())}.html", "w").write(txt[:400000])
        for m in re.findall(r"""(?:href|src)=["']([^"']+)["']""", txt):
            if re.search(r"api|csv|docs|quickstart|\.js|download", m, re.I):
                found.add(m if m.startswith("http") else "https://data.ornn.com" + (m if m.startswith("/") else "/" + m))
        for m in re.findall(r"https?://[a-z0-9.\-]*ornn[a-z0-9./_\-?=&%]*", txt, re.I):
            found.add(m)
    C.log(f"ORNN enlaces candidatos ({len(found)}): {sorted(found)[:60]}")
    hits = set()
    for u in sorted(found):
        if u.endswith(".js") or "/_next/static/" in u:
            r = get(u)
            if r is None or r.status_code != 200:
                continue
            for m in re.findall(r"""["'](/api/[A-Za-z0-9/_\-.?=&{}$]*)["']""", r.text):
                hits.add(m)
            for m in re.findall(r"https?://[a-z0-9.\-]*ornn[a-z0-9./_\-?=&%]*", r.text, re.I):
                hits.add(m)
    C.log(f"ORNN rutas /api y urls encontradas en los .js ({len(hits)}): {sorted(hits)[:80]}")
    for u in ["https://data.ornn.com/api/markets/h100-sxm", "https://data.ornn.com/api/v1/markets/h100-sxm",
              "https://data.ornn.com/markets/h100-sxm.csv", "https://data.ornn.com/api/indices/h100-sxm"] + [
              "https://data.ornn.com" + h for h in sorted(hits) if h.startswith("/api/") and "{" not in h][:15]:
        r = get(u)
        if r is not None:
            C.log(f"ORNN prueba {u}: HTTP {r.status_code} tipo={r.headers.get('content-type')} inicio={r.text[:300]!r}")
            if r.status_code == 200 and len(r.text) > 50:
                open(f"{o}/ornn_resp_{re.sub(r'[^a-z0-9]+', '_', u.lower())[-60:]}.txt", "w").write(r.text[:300000])


def probe_poly(o):
    slugs = ["h100-average-rental-price-in-december-2026", "h100-average-rental-price-in-november-2026",
             "h100-average-rental-price-in-october-2026", "h100-average-rental-price-in-january-2027",
             "gpu-rental-prices-h100-end-of-november", "gpu-rental-prices-h100-end-of-december"]
    out = {}
    for s in slugs:
        r = get(f"{GAMMA}/events", params={"slug": s})
        if r is None or r.status_code != 200:
            C.log(f"GAMMA slug {s}: {None if r is None else r.status_code}")
            continue
        js = r.json()
        C.log(f"GAMMA slug {s}: {len(js)} eventos")
        if js:
            out[s] = js[0]
    for q in ("H100 average rental price", "GPU rental prices", "B200 rental", "H200 rental"):
        r = get(f"{GAMMA}/public-search", params={"q": q, "limit_per_type": 30})
        if r is not None and r.status_code == 200:
            ev = r.json().get("events", [])
            C.log(f"GAMMA busqueda {q!r}: {[(e.get('slug'), e.get('volume'), e.get('closed')) for e in ev][:30]}")
            for e in ev:
                out.setdefault(e.get("slug"), e)
        else:
            C.log(f"GAMMA busqueda {q!r}: {None if r is None else r.status_code}")
    json.dump(out, open(f"{o}/poly_gpu_events.json", "w"))
    for s, e in out.items():
        ms = e.get("markets", [])
        C.log(f"EVENTO {s} | {e.get('title')} | vol={e.get('volume')} | cierra={e.get('endDate')} | mercados={len(ms)}")
    if out:
        e = next(iter(out.values()))
        C.log(f"REGLAS del primer evento: {str(e.get('description'))[:1500]!r}")
        for m in e.get("markets", [])[:14]:
            C.log(f"   {m.get('question')} | precios={m.get('outcomePrices')} | mejor compra={m.get('bestBid')} venta={m.get('bestAsk')} | vol={m.get('volume')}")


PH = "https://data-api.polymarket.com/v2/prices-history"


def ornn_history(o):
    """Historial diario publico (3 meses) que usa la propia pagina data.ornn.com, sin clave."""
    out = {}
    for g in ["H100 SXM", "H200", "B200", "B300", "A100 SXM4", "RTX 5090", "RTX PRO 6000 WS"]:
        url = "https://data.ornn.com/api/public-index/gpu/" + g.replace(" ", "%20") + "/index-history"
        r = get(url)
        if r is None:
            continue
        C.log(f"ORNN historial {g}: HTTP {r.status_code} bytes={len(r.text)} inicio={r.text[:260]!r}")
        if r.status_code == 200:
            try:
                out[g] = r.json()
            except Exception:  # noqa: BLE001
                out[g] = r.text[:100000]
        time.sleep(1)
    json.dump(out, open(f"{o}/ornn_history.json", "w"))


def poly_ladder_history(o):
    """Precio (serie v2) de cada umbral del promedio de diciembre H100/B200/H200, desde que abrieron."""
    try:
        evs = json.load(open(f"{o}/poly_gpu_events.json"))
    except Exception:  # noqa: BLE001
        return
    rows = []
    for slug in ("h100-average-rental-price-in-december-2026", "b200-average-rental-price-in-december-2026", "h200-average-rental-price-in-december-2026",
                 "h100-average-rental-price-in-january-2027"):
        e = evs.get(slug)
        if not e:
            continue
        for m in e.get("markets", []):
            try:
                tok = json.loads(m["clobTokenIds"])[0]
            except Exception:  # noqa: BLE001
                continue
            now = int(time.time())
            t0 = now - 25 * 86400
            while t0 < now:
                t1 = min(t0 + 14 * 86400, now)
                cur = None
                for _ in range(20):
                    params = {"token_id": tok, "start": t0, "end": t1, "limit": 10000, "bucket_seconds": 1800}
                    if cur:
                        params["cursor"] = cur
                    r = get(PH, params=params)
                    if r is None or r.status_code != 200:
                        C.log(f"PH {slug} {m.get('question')[-30:]}: HTTP {None if r is None else r.status_code} {None if r is None else r.text[:120]!r}")
                        break
                    js = r.json()
                    for x in js.get("data", []):
                        rows.append((slug, m.get("question"), tok, x["timestamp"], x["price"], x.get("resolution_seconds")))
                    cur = (js.get("pagination") or {}).get("next_cursor")
                    if not (js.get("pagination") or {}).get("has_more") or not cur:
                        break
                t0 = t1
            time.sleep(0.3)
    import pandas as pd
    df = pd.DataFrame(rows, columns=["slug", "question", "token", "t", "p", "res"])
    df.to_csv(f"{o}/poly_ladder_prices.csv.gz", index=False)
    C.log(f"PH escalera: {len(df)} puntos, {df['token'].nunique() if len(df) else 0} tokens")


def ornn_latest(o):
    """Ultimo valor diario publicado (todas las GPUs) + hora de consulta, para ver si ya hay dato del dia."""
    r = get("https://data.ornn.com/api/public-index/daily-index/all")
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    if r is None or r.status_code != 200:
        C.log(f"ORNN daily-index/all: HTTP {None if r is None else r.status_code}")
        return
    open(f"{o}/ornn_daily_latest.json", "w").write(json.dumps({"consultado": stamp, "datos": r.json()}))
    C.log(f"ORNN daily-index/all consultado {stamp}: {r.text[:700]!r}")


if __name__ == "__main__":
    o = C.out("gpu")
    probe_poly(o)
    ornn_history(o)
    ornn_latest(o)
    poly_ladder_history(o)
    C.log("LISTO")
