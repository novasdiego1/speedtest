"""Bot de market making con recompensas de liquidez en Polymarket.

  python -m pmbot.main                 # modo papel (por defecto), corre indefinidamente
  python -m pmbot.main --hours 5.6     # corre un tramo (para GitHub Actions)
  MODE=live CONFIRM_LIVE=si POLYMARKET_PRIVATE_KEY=... POLYMARKET_WALLET=0x... python -m pmbot.main

Reglas: freno ante movimientos bruscos, sin mercados con anuncios programados, refresco cada pocos
segundos, tamaño mínimo de recompensa, tope de inventario, tope de pérdida diario y total.
"""
import argparse
import csv
import json
import os
import signal
import sys
import time

from . import config as C
from .core import (Feed, Freno, competition_q, current_rate, day_key, excluded, fetch_books, http, log,
                   parse_book, qmin, score, select_markets, target_quotes)
from .executors import LiveExecutor, PaperExecutor


class Bot:
    def __init__(self):
        os.makedirs(C.DATA_DIR, exist_ok=True)
        self.state_path = f"{C.DATA_DIR}/state_{C.MODE}.json"
        self.state = json.load(open(self.state_path)) if os.path.exists(self.state_path) else {}
        self.state.setdefault("markets", {})
        self.state.setdefault("rewards", {})       # recompensa estimada por día UTC
        self.state.setdefault("day_start_pnl", {})
        self.state.setdefault("halted_day", None)
        self.ex = LiveExecutor(self.state) if C.MODE == "live" else PaperExecutor(self.state)
        self.freno = Freno()
        fr = self.state.setdefault("freno", {})
        self.freno.until = {k: v for k, v in fr.items()}
        self.feed, self.last_select = None, 0
        new = not os.path.exists(f"{C.DATA_DIR}/fills_{C.MODE}.csv")
        self.ff = open(f"{C.DATA_DIR}/fills_{C.MODE}.csv", "a", newline="")
        self.fw = csv.writer(self.ff)
        if new:
            self.fw.writerow(["ts", "mercado", "lado", "precio", "cantidad", "precio_trade"])
        new = not os.path.exists(f"{C.DATA_DIR}/snap_{C.MODE}.csv")
        self.sf = open(f"{C.DATA_DIR}/snap_{C.MODE}.csv", "a", newline="")
        self.sw = csv.writer(self.sf)
        if new:
            self.sw.writerow(["ts", "mercado", "medio", "inventario", "pnl_total", "recompensa_hoy", "pausado", "detenido"])

    # ----------------------------------------------------------------- utilidades
    def save(self):
        self.state["freno"] = self.freno.until
        tmp = self.state_path + ".tmp"
        json.dump(self.state, open(tmp, "w"))
        os.replace(tmp, self.state_path)
        self.ff.flush(); self.sf.flush()

    def log_fill(self, m, side, p, q, price):
        self.fw.writerow([int(time.time()), m["question"][:60], "compra" if side == "bid" else "venta", p, round(q, 2), price])
        log(f"llenado {('compra' if side == 'bid' else 'venta')} {q:.0f} @ {p} | {m['question'][:50]}")

    def active(self):
        return {cid: m for cid, m in self.state["markets"].items() if m.get("active", True)}

    def unwinding(self):
        """Mercados retirados que todavía tienen inventario: solo se cotiza el lado que lo reduce."""
        return {cid: m for cid, m in self.state["markets"].items()
                if not m.get("active", True) and abs(self.ex.inventory(m)) >= 5 and not (m["end_ts"] and time.time() > m["end_ts"])}

    def maybe_select(self, now):
        act = self.active()
        if now - self.last_select < C.RESELECT_SEC and act:
            return
        self.last_select = now
        for m in act.values():  # retirar mercados que se acercan a su fin
            if m["end_ts"] and now > m["end_ts"] - max(2, C.MIN_DAYS_TO_END - 2) * 86400:  # 5 días antes por defecto
                self.ex.cancel_market(m); m["active"] = False
                log("mercado retirado por cercanía al cierre:", m["question"][:60])
        act = self.active()
        if len(act) < C.MAX_MARKETS:
            new = select_markets(keep=act, now=now)
            for cid, info in new.items():
                info["active"] = True
                self.state["markets"][cid] = info
                log(f"+ {info['question'][:70]} | ${info['rate']:.0f}/día | v={info['v']*100:.1f}c | "
                    f"mín {info['size']:.0f} | recompensa estimada ${info['est_day']:.2f}/día")
        act = self.active()
        assets = sorted(t for m in {**act, **self.unwinding()}.values() for t in (m["yes"], m["no"]))
        if self.feed is None or sorted(self.feed.assets) != assets:
            if self.feed:
                self.feed.stop()
            self.feed = Feed(assets) if assets else None

    def refresh_rates(self, now):
        """La tasa de recompensa de un mercado puede bajar (OpenAI pasó de $66 a $4/día): releerla cada 30 min."""
        if now - self.state.get("last_rates", 0) < 1800:
            return
        self.state["last_rates"] = now
        for cid, m in self.active().items():
            d = http("GET", f"{C.CLOB}/rewards/markets/{cid}")
            rows = (d or {}).get("data") if isinstance(d, dict) else None
            if rows is None:
                continue
            r = rows[0] if rows else {}
            rate = current_rate(r, now)
            if abs(rate - m["rate"]) > 0.10 * max(m["rate"], 1):
                log(f"tasa de recompensa cambió {m['rate']:.0f} -> {rate:.0f} $/día: {m['question'][:50]}")
            m["rate"] = rate
            why = excluded(m["question"])
            if why:
                self.ex.cancel_market(m); m["active"] = False
                log(f"mercado retirado por evento programado ('{why.strip()}'):", m["question"][:60])
                continue
            m["competitiveness"] = r.get("market_competitiveness")
            if rate < C.MIN_RATE:
                self.ex.cancel_market(m); m["active"] = False
                log("mercado retirado por recompensa baja:", m["question"][:60])

    def stop_all(self, why):
        log("DETENIDO:", why)
        self.ex.cancel_all(self.active())
        self.save()

    # ----------------------------------------------------------------- bucle
    def run(self, hours=None):
        log(f"modo {self.ex.name} | capital ${C.CAPITAL:.0f} | hasta {C.MAX_MARKETS} mercados")
        if os.path.exists(f"{C.DATA_DIR}/KILL_{C.MODE}"):
            log("existe el archivo KILL: el tope de pérdida total se alcanzó antes. Bórralo para reanudar.")
            return
        deadline = time.time() + hours * 3600 if hours else float("inf")
        if C.MODE == "paper":
            deadline = min(deadline, C.END_TS)
        last, last_snap = time.time(), 0
        while time.time() < deadline:
            now = time.time()
            self.maybe_select(now)
            self.refresh_rates(now)
            act = self.active()
            if not act:
                log("sin mercados elegibles; reintento en 10 min"); time.sleep(600); continue
            if self.feed:
                self.feed.wake.wait(timeout=C.LOOP_SEC)
                self.feed.wake.clear()
            time.sleep(max(0, 1 - (time.time() - now)))
            now = time.time()
            dt, last = min(now - last, 120), now
            unw = self.unwinding()
            books = fetch_books([t for m in {**act, **unw}.values() for t in (m["yes"], m["no"])])
            trades = self.feed.drain() if self.feed else []
            self.ex.refresh(act)
            mids, day = {}, day_key(now)
            for cid, m in act.items():
                yb = books.get(m["yes"])
                if not yb:
                    continue
                ybk = parse_book(yb)
                bids, asks, tick = ybk
                if not bids or not asks:
                    continue
                m["tick"] = tick or m["tick"]
                mid = (bids[0][0] + asks[0][0]) / 2
                mids[cid] = m["mid"] = mid
                tr = sorted((ts, round(1 - p if a == m["no"] else p, 4), s) for ts, a, p, s in trades
                            if a in (m["yes"], m["no"]) and p is not None and s is not None)
                self.ex.on_trades(m, tr, self.log_fill)
                # recompensa estimada con las órdenes que estuvieron puestas
                nb = books.get(m["no"])
                qb = competition_q(ybk, parse_book(nb) if nb else None, mid, m["v"])
                broken = (asks[0][0] - bids[0][0] > m["v"]) or qb <= 0  # libro vacío o roto: el medio no significa nada
                q = dict(self.ex.quotes(m))
                q1 = score(m["v"], mid - q["bid"]) * m["size"] if "bid" in q else 0.0
                q2 = score(m["v"], q["ask"] - mid) * m["size"] if "ask" in q else 0.0
                qo = qmin(q1, q2, mid)
                m["last_q"] = [round(qo, 2), round(qb, 2)]
                if qo > 0 and not broken:
                    inc = m["rate"] * (dt / 86400) * qo / (qb + qo)
                    self.state["rewards"][day] = self.state["rewards"].get(day, 0) + inc
                    rm = self.state.setdefault("rewards_mkt", {}).setdefault(day, {})
                    rm[cid] = rm.get(cid, 0) + inc
                if self.freno.update(cid, now, mid, m["v"]):
                    log(f"freno 2h: {m['question'][:55]}")
                halted = self.state["halted_day"] == day
                if halted or broken or self.freno.paused(cid, now) or not (0.05 <= mid <= 0.95):
                    self.ex.cancel_market(m)
                    continue
                bid, ask = target_quotes(mid, m["v"], m["tick"], bids[0][0], asks[0][0], self.ex.inventory(m), m["size"])
                self.ex.set_quotes(m, bid, ask, ybk, now)
            for cid, m in unw.items():
                yb = books.get(m["yes"])
                if not yb:
                    continue
                ybk = parse_book(yb)
                bids, asks, tick = ybk
                if not bids or not asks:
                    continue
                mid = (bids[0][0] + asks[0][0]) / 2
                m["mid"] = mid
                tr = sorted((ts, round(1 - p if a == m["no"] else p, 4), s) for ts, a, p, s in trades
                            if a in (m["yes"], m["no"]) and p is not None and s is not None)
                self.ex.on_trades(m, tr, self.log_fill)
                inv = self.ex.inventory(m)
                mu = dict(m, size=min(m["size"], abs(inv)))
                bid, ask = target_quotes(mid, m["v"], m["tick"], bids[0][0], asks[0][0], 0, mu["size"])
                self.ex.set_quotes(mu, bid if inv < 0 else None, ask if inv > 0 else None, ybk, now)
            # topes de pérdida (sin contar recompensas estimadas)
            allm = self.state["markets"]
            pnl = self.ex.pnl(allm, {cid: mm.get("mid", 0) for cid, mm in allm.items()})
            ds = self.state["day_start_pnl"].setdefault(day, pnl)
            if pnl <= C.TOTAL_STOP:
                self.stop_all(f"tope de pérdida total ({pnl:.2f} <= {C.TOTAL_STOP})")
                open(f"{C.DATA_DIR}/KILL_{C.MODE}", "w").write(f"{time.ctime()} pnl={pnl:.2f}\n")
                return
            if pnl - ds <= C.DAILY_STOP and self.state["halted_day"] != day:
                self.state["halted_day"] = day
                self.stop_all(f"tope de pérdida diaria ({pnl - ds:.2f} <= {C.DAILY_STOP}); se reanuda mañana (UTC)")
            if now - last_snap >= 60:
                last_snap = now
                with open(f"{C.DATA_DIR}/competencia_{C.MODE}.csv", "a", newline="") as cf:
                    cw = csv.writer(cf)
                    for cid, m in act.items():
                        if m.get("last_q"):
                            cw.writerow([int(now), cid, m["last_q"][0], m["last_q"][1], round(m["rate"], 2)])
                for cid, m in act.items():
                    self.sw.writerow([int(now), m["question"][:60], round(mids.get(cid, 0), 4), round(self.ex.inventory(m), 2),
                                      round(pnl, 2), round(self.state["rewards"].get(day, 0), 3),
                                      int(self.freno.paused(cid, now)), int(self.state["halted_day"] == day)])
                self.save()
        self.save()
        allm = self.state["markets"]
        log(f"fin del tramo | pnl posiciones ${self.ex.pnl(allm, {c: mm.get('mid', 0) for c, mm in allm.items()}):.2f} | "
            f"recompensa estimada hoy ${self.state['rewards'].get(day_key(time.time()), 0):.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=None)
    a = ap.parse_args()
    bot = Bot()

    def bye(*_):
        bot.stop_all("señal de apagado")
        sys.exit(0)
    signal.signal(signal.SIGTERM, bye)
    signal.signal(signal.SIGINT, bye)
    try:
        bot.run(a.hours)
    except Exception:
        bot.stop_all("error inesperado")
        raise


if __name__ == "__main__":
    main()
