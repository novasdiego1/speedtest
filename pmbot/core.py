"""Piezas comunes: red, WebSocket, libro, fórmula de recompensa, selección de mercados, cotización, freno."""
import calendar
import json
import math
import threading
import time

import requests
import websocket

from . import config as C

S = requests.Session()
S.headers["User-Agent"] = "pmbot/1.0"


def log(*a):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, flush=True)


def fnum(x, d=None):
    try:
        return float(x)
    except (TypeError, ValueError):
        return d


def http(method, url, tries=3, **kw):
    for i in range(tries):
        try:
            r = S.request(method, url, timeout=15, **kw)
            if r.status_code == 429:
                time.sleep(2 * (i + 1)); continue
            if r.status_code >= 400:
                return None
            return r.json()
        except Exception:  # noqa: BLE001
            time.sleep(1 + i)
    return None


# --------------------------------------------------------------------------- WebSocket

class Feed:
    """Trades (last_trade_price) y aviso de cambios de libro (price_change/book) en tiempo real."""

    def __init__(self, assets):
        self.assets = list(assets)
        self.buf, self.lock, self.wake, self.n, self.alive = [], threading.Lock(), threading.Event(), 0, True
        threading.Thread(target=self._run, daemon=True).start()

    def stop(self):
        self.alive = False

    def _run(self):
        while self.alive:
            try:
                ws = websocket.create_connection(C.WS_URL, timeout=5)
                ws.send(json.dumps({"assets_ids": self.assets, "type": "market"}))
                ping = time.time()
                while self.alive:
                    if time.time() - ping > 9:
                        ws.send("PING"); ping = time.time()
                    try:
                        msg = ws.recv()
                    except websocket.WebSocketTimeoutException:
                        continue
                    if not msg or msg in ("PONG", "pong"):
                        continue
                    try:
                        data = json.loads(msg)
                    except ValueError:
                        continue
                    for e in data if isinstance(data, list) else [data]:
                        if not isinstance(e, dict):
                            continue
                        et = e.get("event_type")
                        if et == "last_trade_price":
                            ts = fnum(e.get("timestamp"), time.time() * 1000)
                            ts = ts / 1000 if ts > 1e12 else ts
                            with self.lock:
                                self.buf.append((ts, str(e.get("asset_id")), fnum(e.get("price")), fnum(e.get("size"))))
                                self.n += 1
                            self.wake.set()
                        elif et in ("price_change", "book"):
                            self.wake.set()
            except Exception as ex:  # noqa: BLE001
                log("websocket reconecta:", str(ex)[:80])
                time.sleep(5)

    def drain(self):
        with self.lock:
            out, self.buf = self.buf, []
        return out


# --------------------------------------------------------------------------- libro y recompensa

def parse_book(b):
    bids = sorted(((fnum(x["price"]), fnum(x["size"])) for x in b.get("bids") or []), reverse=True)
    asks = sorted((fnum(x["price"]), fnum(x["size"])) for x in b.get("asks") or [])
    return bids, asks, fnum(b.get("tick_size"), 0.01)


def score(v, dist):
    return ((v - dist) / v) ** 2 if 0 <= dist < v else 0.0


def qmin(q1, q2, mid):
    if 0.10 <= mid <= 0.90:
        return max(min(q1, q2), max(q1 / C.C_SINGLE, q2 / C.C_SINGLE))
    return min(q1, q2)


def competition_q(yes_book, no_book, mid, v):
    """Q del resto del libro: SÍ + espejo del NO (conservador si el libro ya viene unificado)."""
    bids, asks, _ = yes_book
    cb, ca = list(bids), list(asks)
    if no_book:
        nb, na, _ = no_book
        cb += [(round(1 - p, 4), s) for p, s in na]
        ca += [(round(1 - p, 4), s) for p, s in nb]
    q1 = sum(score(v, mid - p) * s for p, s in cb)
    q2 = sum(score(v, p - mid) * s for p, s in ca)
    return qmin(q1, q2, mid)


def fetch_books(tokens):
    res = http("POST", f"{C.CLOB}/books", json=[{"token_id": t} for t in tokens]) or []
    return {str(b.get("asset_id")): b for b in res if isinstance(b, dict)}


# --------------------------------------------------------------------------- selección

def _ts(s):
    try:
        return calendar.timegm(time.strptime(s[:19], "%Y-%m-%dT%H:%M:%S")) if s else None
    except ValueError:
        return None


def current_rate(entry, now=None):
    """Suma solo las configuraciones de recompensa vigentes hoy (start_date <= hoy <= end_date)."""
    today = time.strftime("%Y-%m-%d", time.gmtime(now or time.time()))
    tot = 0.0
    for c in (entry or {}).get("rewards_config") or []:
        s, e = (c.get("start_date") or "")[:10], (c.get("end_date") or "")[:10]
        if (s and s > today) or (e and e < today):
            continue
        tot += fnum(c.get("rate_per_day"), 0)
    return tot


def excluded(text):
    t = f" {text.lower()} "
    return next((k for k in C.EXCLUDE_KW if k in t), None)


def select_markets(keep=None, now=None):
    """Elige mercados con recompensa, libro sano, sin eventos programados y que quepan en el capital."""
    now = now or time.time()
    keep = keep or {}
    budget = C.CAPITAL * 0.8 - sum(m["size"] for m in keep.values())
    rows, cur = [], ""
    for _ in range(4):
        p = {"order_by": "rate_per_day", "position": "DESC", "page_size": 500}
        if cur:
            p["next_cursor"] = cur
        d = http("GET", f"{C.CLOB}/rewards/markets/multi", params=p)
        if not d:
            break
        rows += d.get("data") or []
        cur = d.get("next_cursor") or ""
        if not cur or cur == "LTE=":
            break
    cands = []
    for m in rows:
        rate = current_rate(m, now)
        cid = m.get("condition_id")
        if cid and cid not in keep and rate >= C.MIN_RATE:
            cands.append((rate, m))
    cands.sort(key=lambda x: -x[0])
    scored, skipped = [], {}
    for rate, m in cands[:150]:
        g = http("GET", f"{C.GAMMA}/markets", params={"condition_ids": m["condition_id"]})
        if not g:
            continue
        gm = g[0]
        q = gm.get("question") or ""
        why = excluded(f"{q} {gm.get('slug', '')}")
        if why:
            skipped[why] = skipped.get(why, 0) + 1
            continue
        try:
            toks = json.loads(gm.get("clobTokenIds") or "[]")
        except ValueError:
            continue
        end_ts = _ts(gm.get("endDate"))
        if len(toks) != 2 or gm.get("closed") or not gm.get("acceptingOrders", True):
            continue
        if not end_ts or end_ts < now + C.MIN_DAYS_TO_END * 86400:
            continue
        # confirmar la tasa con el mismo endpoint que usa el bot al revisar (evita entrar y salir a los 30 min)
        chk = http("GET", f"{C.CLOB}/rewards/markets/{m['condition_id']}")
        rows_chk = (chk or {}).get("data") if isinstance(chk, dict) else None
        if not rows_chk or current_rate(rows_chk[0], now) < C.MIN_RATE:
            skipped["recompensa vigente baja"] = skipped.get("recompensa vigente baja", 0) + 1
            continue
        rate = current_rate(rows_chk[0], now)
        v = fnum(m.get("rewards_max_spread"), 0) / 100
        size = fnum(m.get("rewards_min_size"), 0)
        if v <= 0 or size <= 0 or size > C.MAX_MIN_SIZE:
            continue
        books = fetch_books(toks)
        yb, nb = books.get(str(toks[0])), books.get(str(toks[1]))
        if not yb:
            continue
        ybk = parse_book(yb)
        bids, asks, tick = ybk
        if not bids or not asks:
            continue
        mid = (bids[0][0] + asks[0][0]) / 2
        last = fnum(yb.get("last_trade_price"))
        if not (0.15 <= mid <= 0.85) or asks[0][0] - bids[0][0] > v or (last is not None and abs(last - mid) > v):
            continue
        qb = competition_q(ybk, parse_book(nb) if nb else None, mid, v)
        if qb <= 0:
            continue
        qo = 2 * score(v, C.OFFSET_FRAC * v) * size
        est = rate * qo / (qb + qo)
        scored.append((est / size, {"cid": m["condition_id"], "question": q, "yes": str(toks[0]), "no": str(toks[1]),
                                    "rate": rate, "v": v, "size": size, "tick": tick, "end_ts": end_ts,
                                    "est_day": round(est, 2)}))
    scored.sort(key=lambda x: -x[0])
    chosen = {}
    for _, info in scored:
        if len(chosen) + len(keep) >= C.MAX_MARKETS:
            break
        if info["size"] > budget:
            continue
        chosen[info["cid"]] = info
        budget -= info["size"]
    if skipped:
        log("excluidos por evento programado:", ", ".join(f"{k.strip()}={n}" for k, n in sorted(skipped.items(), key=lambda x: -x[1])[:8]))
    return chosen


# --------------------------------------------------------------------------- cotización y freno

def target_quotes(mid, v, tick, best_bid, best_ask, inv, size):
    """Precios objetivo de compra/venta (en términos del SÍ) respetando el libro y el tope de inventario."""
    off = C.OFFSET_FRAC * v
    tb = round((mid - off) / tick) * tick   # al tick más cercano (más puntaje que redondear hacia afuera)
    ta = round((mid + off) / tick) * tick
    tb = min(tb, mid - tick / 2) if tb >= mid else tb
    ta = max(ta, mid + tick / 2) if ta <= mid else ta
    tb = min(tb, best_ask - tick)
    ta = max(ta, best_bid + tick)
    cap = C.INV_CAP_MULT * size
    # una orden llena completa no debe pasar el tope (antes podía pasarlo por hasta un tamaño)
    bid = round(tb, 4) if inv + size <= cap + 1e-9 and 0 < tb < 1 else None
    ask = round(ta, 4) if inv - size >= -cap - 1e-9 and 0 < ta < 1 else None
    return bid, ask


class Freno:
    def __init__(self):
        self.hist, self.until = {}, {}

    def update(self, cid, t, mid, v):
        h = [x for x in self.hist.get(cid, []) if x[0] >= t - C.FRENO_WIN] + [(t, mid)]
        self.hist[cid] = h
        mids = [x[1] for x in h]
        if max(mids) - min(mids) > C.FRENO_MOVE_FRAC * v and t >= self.until.get(cid, 0):
            self.until[cid] = t + C.FRENO_PAUSE
            return True
        return False

    def paused(self, cid, t):
        return t < self.until.get(cid, 0)


def day_key(t):
    return time.strftime("%Y-%m-%d", time.gmtime(t))
