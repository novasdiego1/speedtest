#!/usr/bin/env python3
"""Market making EN PAPEL en Polymarket: cuánto pagan las recompensas vs cuánto se pierde por llenados.

No envía órdenes. Cada ~45 s:
  1. Lee el libro real de cada mercado con recompensas elegido.
  2. Mantiene órdenes VIRTUALES (compra y venta) a una distancia fija del punto medio.
  3. Simula llenados con los trades reales: una orden se llena si un trade la atraviesa,
     o si llega a su precio después de consumir la cola que ya había delante (conservador).
  4. Estima la recompensa con la fórmula oficial (S=((v-s)/v)^2, Q_one/Q_two, factor 3 si
     es de un solo lado, reparto proporcional frente al resto del libro).
  5. Valora la posición al punto medio (pérdida por selección adversa).
Tres variantes en paralelo: 'cerca' (35% del spread máximo), 'lejos' (70%) y 'freno' (como cerca,
pero retira sus órdenes 2 h si el punto medio se mueve más que el spread máximo en 30 min).
Estado en mm/state.json; registros en mm/*.csv.
"""
import argparse
import calendar
import csv
import json
import math
import os
import threading
import time

import requests
import websocket

CLOB = "https://clob.polymarket.com"
GAMMA = "https://gamma-api.polymarket.com"
DATA = "https://data-api.polymarket.com"
OUT = "mm"
STATE = f"{OUT}/state.json"
END_TS = int(os.environ.get("MM_END_TS", "0")) or calendar.timegm((2026, 12, 15, 0, 0, 0))  # fin de la prueba (UTC)
VARIANTS = {"cerca": 0.35, "lejos": 0.70, "freno": 0.35}
BREAK_WIN, BREAK_PAUSE = 1800, 7200  # freno: si el medio se mueve > spread máximo en 30 min, pausa 2 h
N_MARKETS = 20
MIN_RATE = 20.0          # USD/día mínimo de recompensa
MAX_CAPITAL_MKT = 250.0  # capital máximo por mercado y variante (USD)
C_SINGLE = 3.0
S = requests.Session()
S.headers["User-Agent"] = "mm-paper/1.0"
WS_URL = "wss://ws-subscriptions-clob.polymarket.com/ws/market"


class Feed:
    """Trades en vivo por WebSocket público (evento last_trade_price)."""

    def __init__(self, assets):
        self.assets, self.buf, self.lock, self.n, self.sample = list(assets), [], threading.Lock(), 0, []
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            try:
                ws = websocket.create_connection(WS_URL, timeout=5)
                ws.send(json.dumps({"assets_ids": self.assets, "type": "market"}))
                ping = time.time()
                while True:
                    if time.time() - ping > 9:
                        ws.send("PING")
                        ping = time.time()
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
                        if isinstance(e, dict) and e.get("event_type") == "last_trade_price":
                            ts = fnum(e.get("timestamp"), time.time() * 1000)
                            ts = ts / 1000 if ts > 1e12 else ts
                            with self.lock:
                                self.buf.append((ts, str(e.get("asset_id")), fnum(e.get("price")), fnum(e.get("size")), e.get("side")))
                                self.n += 1
                                if len(self.sample) < 5:
                                    self.sample.append(e)
            except Exception as ex:  # noqa: BLE001
                log("websocket reconecta:", str(ex)[:80])
                time.sleep(5)

    def drain(self):
        with self.lock:
            out, self.buf = self.buf, []
        return out


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def get(url, params=None, tries=3):
    for i in range(tries):
        try:
            r = S.get(url, params=params, timeout=20)
            if r.status_code == 429:
                time.sleep(3 * (i + 1)); continue
            if r.status_code >= 400:
                return None
            return r.json()
        except Exception:  # noqa: BLE001
            time.sleep(2 * (i + 1))
    return None


def post(url, body, tries=3):
    for i in range(tries):
        try:
            r = S.post(url, json=body, timeout=20)
            if r.status_code == 429:
                time.sleep(3 * (i + 1)); continue
            if r.status_code >= 400:
                return None
            return r.json()
        except Exception:  # noqa: BLE001
            time.sleep(2 * (i + 1))
    return None


def fnum(x, d=None):
    try:
        return float(x)
    except (TypeError, ValueError):
        return d


def parse_book(b):
    bids = sorted(((fnum(x["price"]), fnum(x["size"])) for x in b.get("bids") or []), reverse=True)
    asks = sorted((fnum(x["price"]), fnum(x["size"])) for x in b.get("asks") or [])
    return bids, asks, fnum(b.get("tick_size"), 0.01)


def score(v, dist):
    return ((v - dist) / v) ** 2 if 0 <= dist < v else 0.0


def qmin(q1, q2, mid):
    if 0.10 <= mid <= 0.90:
        return max(min(q1, q2), max(q1 / C_SINGLE, q2 / C_SINGLE))
    return min(q1, q2)


def book_q(bids, asks, mid, v):
    q1 = sum(score(v, mid - p) * s for p, s in bids)
    q2 = sum(score(v, p - mid) * s for p, s in asks)
    return q1, q2


# --------------------------------------------------------------------------- selección

def reward_markets():
    res, cur = [], ""
    for _ in range(4):
        p = {"order_by": "rate_per_day", "position": "DESC", "page_size": 500}
        if cur:
            p["next_cursor"] = cur
        d = get(f"{CLOB}/rewards/markets/multi", p)
        if not d:
            break
        res += d.get("data") or []
        cur = d.get("next_cursor") or ""
        if not cur or cur == "LTE=":
            break
    return res


def daily_rate(m, now):
    r = 0.0
    for c in m.get("rewards_config") or []:
        s, e = c.get("start_date"), c.get("end_date")
        try:
            if e and calendar.timegm(time.strptime(e[:10], "%Y-%m-%d")) < now - 86400:
                continue
        except ValueError:
            pass
        r += fnum(c.get("rate_per_day"), 0.0)
    return r


def select(state, now):
    have = {cid for cid, m in state["markets"].items() if m.get("active")}
    need = N_MARKETS - len(have)
    if need <= 0:
        return
    cands = []
    for m in reward_markets():
        cid = m.get("condition_id")
        rate = daily_rate(m, now)
        if not cid or cid in state["markets"] or rate < MIN_RATE:
            continue
        cands.append((rate, m))
    cands.sort(key=lambda x: -x[0])
    log(f"candidatos con recompensa >= ${MIN_RATE}/día: {len(cands)}")
    scored = []
    for rate, m in cands[:120]:
        cid = m["condition_id"]
        g = get(f"{GAMMA}/markets", {"condition_ids": cid})
        if not g:
            continue
        gm = g[0]
        try:
            toks = json.loads(gm.get("clobTokenIds") or "[]")
            outs = json.loads(gm.get("outcomes") or "[]")
        except ValueError:
            continue
        if len(toks) != 2 or gm.get("closed") or not gm.get("acceptingOrders", True):
            continue
        end = gm.get("endDate")
        try:
            end_ts = calendar.timegm(time.strptime(end[:19], "%Y-%m-%dT%H:%M:%S")) if end else None
        except ValueError:
            end_ts = None
        if end_ts and end_ts < now + 3 * 86400:
            continue
        b = get(f"{CLOB}/book", {"token_id": toks[0]})
        if not b:
            continue
        bids, asks, tick = parse_book(b)
        if not bids or not asks:
            continue
        mid = (bids[0][0] + asks[0][0]) / 2
        v = fnum(m.get("rewards_max_spread"), 0) / 100
        size = fnum(m.get("rewards_min_size"), 0)
        if not (0.15 <= mid <= 0.85) or v <= 0 or size <= 0 or size * mid > MAX_CAPITAL_MKT:
            continue
        last = fnum(b.get("last_trade_price"))
        if asks[0][0] - bids[0][0] > v or (last is not None and abs(last - mid) > v):
            continue  # libro roto o punto medio sin sentido
        q1, q2 = book_q(bids, asks, mid, v)
        if qmin(q1, q2, mid) <= 0:
            continue
        qo = 2 * score(v, VARIANTS["cerca"] * v) * size
        share = qo / (qmin(q1, q2, mid) + qo)
        est = rate * share
        scored.append((est / max(size * mid, 1), {
            "cid": cid, "question": gm.get("question"), "yes": toks[0], "no": toks[1], "outcomes": outs,
            "rate": rate, "v": v, "size": size, "tick": tick, "end_ts": end_ts, "slug": gm.get("slug"),
            "tags": gm.get("category") or "", "est_reward_day": est, "active": True}))
    scored.sort(key=lambda x: -x[0])
    for _, info in scored[:need]:
        state["markets"][info["cid"]] = info
        state["last_trade_ts"][info["cid"]] = now
        for var in VARIANTS:
            state["books"][f"{info['cid']}|{var}"] = {"pos": 0.0, "cash": 0.0, "reward": 0.0, "fills": 0,
                                                     "bid": None, "ask": None}
        log(f"+ {info['question'][:70]} | ${info['rate']:.0f}/día | v={info['v']*100:.1f}c | min {info['size']:.0f} "
            f"| recompensa estimada ${info['est_reward_day']:.2f}/día")


# --------------------------------------------------------------------------- simulación

def trades_for(m, evs):
    out = []
    for ts, asset, price, size, side in evs:
        if price is None or size is None:
            continue
        if asset == str(m["no"]):
            price = 1 - price
        elif asset != str(m["yes"]):
            continue
        out.append((ts, round(price, 4), size))
    return sorted(out)


def apply_trades(st, m, trades, fills_w):
    """Llenado solo por precio: un trade a precio <= nuestra compra la llena; >= nuestra venta la llena.
    Si el trade es justo a nuestro precio, primero se consume la cola que había delante."""
    for ts, price, size in trades:
        for side in ("bid", "ask"):
            o = st[side]
            if not o or ts <= o["t"]:
                continue
            hit = price <= o["p"] + 1e-9 if side == "bid" else price >= o["p"] - 1e-9
            if not hit:
                continue
            left = size
            if abs(price - o["p"]) < 1e-9:
                eat = min(left, o["queue"])
                o["queue"] -= eat
                left -= eat
            q = min(left, o["rem"])
            if q > 0:
                o["rem"] -= q
                sgn = 1 if side == "bid" else -1
                st["pos"] += sgn * q
                st["cash"] -= sgn * q * o["p"]
                st["fills"] += 1
                fills_w.writerow([int(ts), m["cid"], st["var"], "compra" if side == "bid" else "venta", o["p"], round(q, 4), price])
            if o["rem"] <= 1e-9:
                st[side] = None
            break


def level_size(levels, p):
    return sum(s for q, s in levels if abs(q - p) < 1e-9)


def requote(st, m, bids, asks, mid, now):
    v, tick, size = m["v"], m["tick"], m["size"]
    off = VARIANTS[st["var"]] * v
    stop = (m["end_ts"] and now > m["end_ts"] - 86400) or not (0.05 <= mid <= 0.95)
    max_pos = 3 * size
    tb = math.floor((mid - off) / tick + 1e-9) * tick
    ta = math.ceil((mid + off) / tick - 1e-9) * tick
    tb = min(tb, asks[0][0] - tick)
    ta = max(ta, bids[0][0] + tick)
    for side, target, levels, allowed in (("bid", tb, bids, st["pos"] < max_pos), ("ask", ta, asks, st["pos"] > -max_pos)):
        o = st[side]
        if stop or not allowed or target <= 0 or target >= 1:
            st[side] = None
            continue
        if o and abs(o["p"] - target) < tick / 2 and o["rem"] >= size - 1e-9:
            continue  # se mantiene y conserva la cola
        st[side] = {"p": round(target, 4), "rem": size, "queue": level_size(levels, target), "t": now}


def our_q(st, m, mid):
    v, size = m["v"], m["size"]
    q1 = score(v, mid - st["bid"]["p"]) * size if st["bid"] and st["bid"]["rem"] >= size - 1e-9 else 0.0
    q2 = score(v, st["ask"]["p"] - mid) * size if st["ask"] and st["ask"]["rem"] >= size - 1e-9 else 0.0
    return qmin(q1, q2, mid)


def run(hours):
    os.makedirs(OUT, exist_ok=True)
    state = json.load(open(STATE)) if os.path.exists(STATE) else {"markets": {}, "books": {}, "last_trade_ts": {}, "started": time.time()}
    now = time.time()
    if now > END_TS:
        log("prueba terminada (fecha de fin alcanzada)")
        return
    select(state, now)
    newf = not os.path.exists(f"{OUT}/fills.csv")
    ff = open(f"{OUT}/fills.csv", "a", newline="")
    fills_w = csv.writer(ff)
    if newf:
        fills_w.writerow(["ts", "cid", "variante", "lado", "precio", "cantidad", "precio_trade"])
    news = not os.path.exists(f"{OUT}/snap.csv")
    sf = open(f"{OUT}/snap.csv", "a", newline="")
    snap_w = csv.writer(sf)
    if news:
        snap_w.writerow(["ts", "cid", "variante", "mid", "pos", "cash", "mtm", "recompensa", "llenados", "q_nuestro", "q_libro"])
    for cid in state["markets"]:
        for var in VARIANTS:
            state["books"].setdefault(f"{cid}|{var}", {"pos": 0.0, "cash": 0.0, "reward": 0.0, "fills": 0, "bid": None, "ask": None})
    state.setdefault("mid_hist", {})
    state.setdefault("pause_until", {})
    act0 = [m for m in state["markets"].values() if m.get("active")]
    feed = Feed([m["yes"] for m in act0] + [m["no"] for m in act0])
    deadline, last, cycle = now + hours * 3600, time.time(), 0
    while time.time() < min(deadline, END_TS):
        t0 = time.time()
        act = {cid: m for cid, m in state["markets"].items() if m.get("active")}
        books = post(f"{CLOB}/books", [{"token_id": t} for m in act.values() for t in (m["yes"], m["no"])]) or []
        bymap = {str(b.get("asset_id")): b for b in books if isinstance(b, dict)}
        dt = min(t0 - last, 120)
        last = t0
        evs = feed.drain()
        for cid, m in act.items():
            b = bymap.get(str(m["yes"]))
            if not b:
                continue
            bids, asks, _ = parse_book(b)
            if not bids or not asks:
                continue
            mid = (bids[0][0] + asks[0][0]) / 2
            tr = trades_for(m, evs)
            # Competencia: libro del SÍ + libro del NO convertido (compra NO a q = venta SÍ a 1-q).
            # Si el libro del SÍ ya incluyera el espejo, esto cuenta doble: sesgo conservador.
            nb = bymap.get(str(m["no"]))
            cb, ca = list(bids), list(asks)
            if nb:
                nbids, nasks, _ = parse_book(nb)
                cb += [(round(1 - p, 4), sz) for p, sz in nasks]
                ca += [(round(1 - p, 4), sz) for p, sz in nbids]
            q1, q2 = book_q(cb, ca, mid, m["v"])
            qb = qmin(q1, q2, mid)
            hist = [x for x in state["mid_hist"].get(cid, []) if x[0] >= t0 - BREAK_WIN] + [[t0, mid]]
            state["mid_hist"][cid] = hist
            mids = [x[1] for x in hist]
            if max(mids) - min(mids) > m["v"] and t0 >= state["pause_until"].get(cid, 0):
                state["pause_until"][cid] = t0 + BREAK_PAUSE
                log(f"freno activado 2h: {m['question'][:50]} (medio {min(mids):.3f}-{max(mids):.3f})")
            paused = t0 < state["pause_until"].get(cid, 0)
            for var in VARIANTS:
                st = state["books"][f"{cid}|{var}"]
                st["var"] = var
                apply_trades(st, m, tr, fills_w)
                qo = our_q(st, m, mid)
                if qo > 0:
                    st["reward"] += m["rate"] * (dt / 86400) * qo / (qb + qo)
                if var == "freno" and paused:
                    st["bid"] = st["ask"] = None
                else:
                    requote(st, m, bids, asks, mid, t0)
                st["mid"] = mid
                if cycle % 10 == 0:
                    mtm = st["cash"] + st["pos"] * mid
                    snap_w.writerow([int(t0), cid, var, round(mid, 4), round(st["pos"], 3), round(st["cash"], 4),
                                     round(mtm, 4), round(st["reward"], 4), st["fills"], round(qo, 3), round(qb, 1)])
            if m["end_ts"] and t0 > m["end_ts"]:
                m["active"] = False
        cycle += 1
        if cycle % 40 == 0:
            ff.flush(); sf.flush()
            json.dump(state, open(STATE, "w"))
            tot = {v: (sum(s["reward"] for k, s in state["books"].items() if k.endswith(v)),
                       sum(s["cash"] + s["pos"] * s.get("mid", 0) for k, s in state["books"].items() if k.endswith(v)))
                   for v in VARIANTS}
            if feed.sample and not os.path.exists(f"{OUT}/debug_ws.json"):
                json.dump(feed.sample, open(f"{OUT}/debug_ws.json", "w"), indent=1)
            log("ciclo", cycle, f"trades vistos {feed.n} |", " | ".join(f"{v}: recompensa ${r:.2f}, mtm ${p:.2f}" for v, (r, p) in tot.items()))
        time.sleep(max(5, 45 - (time.time() - t0)))
    ff.close(); sf.close()
    json.dump(state, open(STATE, "w"))
    log("fin del tramo")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=5.7)
    run(ap.parse_args().hours)
