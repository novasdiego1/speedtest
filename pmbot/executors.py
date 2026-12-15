"""Ejecutores: PaperExecutor (simulación con trades reales) y LiveExecutor (órdenes reales, protegido)."""
import time

from . import config as C
from .core import fnum, http, log


class PaperExecutor:
    """Órdenes virtuales. Se llenan si un trade real las atraviesa o llega a su precio tras consumir la cola."""

    name = "papel"

    def __init__(self, state):
        self.st = state.setdefault("paper", {})

    def _m(self, cid):
        return self.st.setdefault(cid, {"pos": 0.0, "cash": 0.0, "fills": 0, "bid": None, "ask": None})

    def on_trades(self, m, trades, log_fill):
        s = self._m(m["cid"])
        for ts, price, size in trades:
            for side in ("bid", "ask"):
                o = s[side]
                if not o or ts <= o["t"]:
                    continue
                if not (price <= o["p"] + 1e-9 if side == "bid" else price >= o["p"] - 1e-9):
                    continue
                left = size
                if abs(price - o["p"]) < 1e-9:
                    eat = min(left, o["queue"]); o["queue"] -= eat; left -= eat
                q = min(left, o["rem"])
                if q > 0:
                    sg = 1 if side == "bid" else -1
                    o["rem"] -= q
                    s["pos"] += sg * q
                    s["cash"] -= sg * q * o["p"]
                    s["fills"] += 1
                    log_fill(m, side, o["p"], q, price)
                if o["rem"] <= 1e-9:
                    s[side] = None
                break

    def set_quotes(self, m, bid, ask, yes_book, now):
        s = self._m(m["cid"])
        for side, p in (("bid", bid), ("ask", ask)):
            o = s[side]
            if p is None:
                s[side] = None
            elif not (o and abs(o["p"] - p) < m["tick"] / 2 and o["rem"] >= m["size"] - 1e-9):
                levels = yes_book[0] if side == "bid" else yes_book[1]
                queue = sum(sz for q, sz in levels if abs(q - p) < 1e-9)
                s[side] = {"p": p, "rem": m["size"], "queue": queue, "t": now}

    def quotes(self, m):
        s = self._m(m["cid"])
        return [(side, s[side]["p"]) for side in ("bid", "ask") if s[side] and s[side]["rem"] >= m["size"] - 1e-9]

    def cancel_market(self, m):
        s = self._m(m["cid"]); s["bid"] = s["ask"] = None

    def cancel_all(self, markets):
        for m in markets.values():
            self.cancel_market(m)

    def inventory(self, m):
        return self._m(m["cid"])["pos"]

    def pnl(self, markets, mids):
        return sum(self._m(cid)["cash"] + self._m(cid)["pos"] * mids.get(cid, 0) for cid in markets)

    def refresh(self, markets):
        pass


class LiveExecutor:
    """Órdenes reales vía el SDK oficial (polymarket-client). Solo con MODE=live y CONFIRM_LIVE=si.

    - Solo órdenes post-only (nunca toma liquidez).
    - Comprar SÍ o vender NO para la punta de compra; vender SÍ o comprar NO para la de venta,
      según el inventario que haya (así no hace falta tener SÍ para cotizar la venta).
    - El inventario real se reconcilia con la API pública de posiciones cada 30 s.
    - Solo cancela órdenes que el propio bot creó.
    """

    name = "real"

    def __init__(self, state):
        if not (C.MODE == "live" and C.CONFIRM_LIVE and C.PRIVATE_KEY and C.WALLET):
            raise SystemExit("Modo real bloqueado: requiere MODE=live, CONFIRM_LIVE=si, POLYMARKET_PRIVATE_KEY y POLYMARKET_WALLET.")
        from polymarket import SecureClient  # pip install polymarket-client (Python >= 3.11)
        self.client = SecureClient.create(private_key=C.PRIVATE_KEY)
        self.st = state.setdefault("live", {"orders": {}, "base_pnl": None})
        self.pos, self.pnl_by_asset, self.last_ref = {}, {}, 0

    def refresh(self, markets, force=False):
        if not force and time.time() - self.last_ref < 30:
            return
        d = http("GET", f"{C.DATA}/positions", params={"user": C.WALLET, "sizeThreshold": 0, "limit": 500}) or []
        self.pos = {str(p.get("asset")): fnum(p.get("size"), 0) for p in d}
        self.pnl_by_asset = {str(p.get("asset")): fnum(p.get("cashPnl"), 0) + fnum(p.get("realizedPnl"), 0) for p in d}
        self.last_ref = time.time()
        # Órdenes que ya no están abiertas (llenadas o canceladas por el exchange): dejar de seguirlas
        for m in markets.values():
            cur = self.st["orders"].get(m["cid"], {})
            if not any(cur.values()):
                continue
            open_ids = set()
            for asset in (m["yes"], m["no"]):
                try:
                    for o in self.client.list_open_orders(asset_id=asset, market=m["cid"]) or []:
                        oid = getattr(o, "id", None) or getattr(o, "order_id", None) or (o.get("id") if isinstance(o, dict) else None)
                        open_ids.add(str(oid))
                except Exception as ex:  # noqa: BLE001
                    log("no se pudieron listar órdenes abiertas:", str(ex)[:80])
                    open_ids = None
                    break
            if open_ids is None:
                continue
            for side, o in list(cur.items()):
                if o and str(o["id"]) not in open_ids:
                    log(f"orden {side} ya no está abierta (llenada o cancelada): {m['question'][:40]}")
                    cur[side] = None

    def inventory(self, m):
        return self.pos.get(m["yes"], 0) - self.pos.get(m["no"], 0)

    def pnl(self, markets, mids):
        tot = sum(self.pnl_by_asset.get(m[k], 0) for m in markets.values() for k in ("yes", "no"))
        if self.st["base_pnl"] is None:
            self.st["base_pnl"] = tot
        return tot - self.st["base_pnl"]

    def _place(self, m, side, p):
        size = m["size"]
        if side == "bid":
            asset, sd, px = ((m["no"], "SELL", 1 - p) if self.pos.get(m["no"], 0) >= size else (m["yes"], "BUY", p))
        else:
            asset, sd, px = ((m["yes"], "SELL", p) if self.pos.get(m["yes"], 0) >= size else (m["no"], "BUY", 1 - p))
        dec = max(0, -int(round(__import__("math").log10(m["tick"]))))
        try:
            r = self.client.place_limit_order(asset_id=asset, side=sd, price=f"{px:.{dec}f}", size=f"{size:.2f}", post_only=True)
        except Exception as ex:  # noqa: BLE001
            log("orden rechazada (excepción):", str(ex)[:120]); return None
        if not getattr(r, "ok", False):
            log("orden rechazada:", getattr(r, "code", ""), getattr(r, "message", "")); return None
        return {"id": r.order_id, "p": p}

    def _cancel(self, o):
        try:
            self.client.cancel_order(order_id=o["id"])
        except Exception as ex:  # noqa: BLE001
            log("no se pudo cancelar", o.get("id"), str(ex)[:80])

    def set_quotes(self, m, bid, ask, yes_book, now):
        cur = self.st["orders"].setdefault(m["cid"], {})
        for side, p in (("bid", bid), ("ask", ask)):
            o = cur.get(side)
            if o and p is not None and abs(o["p"] - p) < m["tick"] / 2:
                continue
            if o:
                self._cancel(o); cur[side] = None
            if p is not None:
                cur[side] = self._place(m, side, p)

    def quotes(self, m):
        cur = self.st["orders"].get(m["cid"], {})
        return [(s, o["p"]) for s, o in cur.items() if o]

    def on_trades(self, m, trades, log_fill):
        pass  # los llenados se ven en las posiciones reconciliadas

    def cancel_market(self, m):
        for side, o in list(self.st["orders"].get(m["cid"], {}).items()):
            if o:
                self._cancel(o)
            self.st["orders"][m["cid"]][side] = None

    def cancel_all(self, markets):
        for m in markets.values():
            self.cancel_market(m)
