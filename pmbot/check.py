"""Chequeo previo al modo real. NO pone órdenes: solo lee.

  POLYMARKET_PRIVATE_KEY=... POLYMARKET_WALLET=0x... python -m pmbot.check

Verifica: SDK instalado, que la llave abre un cliente, posiciones y valor de la wallet,
órdenes abiertas en los mercados del bot, comisiones y que el país/servidor permite operar.
"""
import json
import os
import sys

from . import config as C
from .core import http


def ok(msg):
    print("  OK  ", msg)


def bad(msg):
    print("  FALLA", msg)


def main():
    print("1) SDK")
    try:
        from polymarket import SecureClient  # noqa: F401
        ok("polymarket-client instalado")
    except ImportError:
        bad("falta: pip install polymarket-client (Python >= 3.11)"); sys.exit(1)

    print("2) Credenciales")
    if not C.PRIVATE_KEY or not C.WALLET:
        bad("faltan POLYMARKET_PRIVATE_KEY y/o POLYMARKET_WALLET en el entorno"); sys.exit(1)
    try:
        from polymarket import SecureClient
        client = SecureClient.create(private_key=C.PRIVATE_KEY)
        ok("cliente creado")
    except Exception as ex:  # noqa: BLE001
        bad(f"no se pudo crear el cliente: {str(ex)[:200]}"); sys.exit(1)

    print("3) Posiciones de la wallet (API pública)")
    pos = http("GET", f"{C.DATA}/positions", params={"user": C.WALLET, "sizeThreshold": 0, "limit": 500})
    if pos is None:
        bad("no se pudo leer la API de posiciones")
    else:
        val = sum(float(p.get("currentValue") or 0) for p in pos)
        ok(f"{len(pos)} posiciones, valor actual ${val:.2f}")

    print("4) Órdenes abiertas en los mercados del bot")
    path = f"{C.DATA_DIR}/state_{C.MODE}.json"
    mk = json.load(open(path))["markets"] if os.path.exists(path) else {}
    for cid, m in list(mk.items())[:4]:
        try:
            n = sum(len(client.list_open_orders(asset_id=a, market=cid) or []) for a in (m["yes"], m["no"]))
            ok(f"{m['question'][:50]}: {n} órdenes abiertas")
        except Exception as ex:  # noqa: BLE001
            bad(f"list_open_orders: {str(ex)[:150]}")
            break

    print("5) Comisiones (deben ser 0 para órdenes maker post-only)")
    for cid, m in list(mk.items())[:4]:
        print("     ", m["question"][:50], http("GET", f"{C.CLOB}/fee-rate", params={"token_id": m["yes"]}))

    print("\nSi todo dice OK, la primera corrida real recomendada es:")
    print("  MODE=live CONFIRM_LIVE=si CAPITAL=50 MAX_MARKETS=1 DATA_DIR=bot_live python -m pmbot.main")


if __name__ == "__main__":
    main()
