#!/usr/bin/env python3
"""Recolector de opciones de ingreso pasivo (solo lectura): boveda HLP de Hyperliquid + pools de stablecoins en DeFiLlama.

Guarda en data11/income/:
  hl_vaults_top.json      las ~40 bovedas de Hyperliquid con mas TVL (nombre, direccion, tvl, apr, pnl por periodo) desde stats-data.hyperliquid.xyz
  hl_vault_<addr>.json    vaultDetails completo (historial de valor de cuenta y pnl) de HLP y de las 5 bovedas con mas TVL
  llama_stable_pools.json pools de stablecoins con TVL >= 20M USD (todos los apy), para ver donde esta el rendimiento y cuanto es de recompensas
Imprime la estructura que recibe para poder ajustar el analisis.
"""
import json
import os
import time

import requests

OUT = "data11/income"
HL = "https://api.hyperliquid.xyz/info"
HLP_FALLBACK = "0xdfc24b077bc1425ad1dea75bcb6f8158e10df303"
S = requests.Session()


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def get(url, **kw):
    for i in range(4):
        try:
            r = S.get(url, timeout=90, **kw)
            if r.status_code == 200:
                return r.json()
            log(f"GET {url[:70]} HTTP {r.status_code} {r.text[:120]!r}")
        except Exception as e:  # noqa: BLE001
            log(f"GET {url[:70]} error {e}")
        time.sleep(3 * (i + 1))
    return None


def post(body):
    for i in range(4):
        try:
            r = S.post(HL, json=body, timeout=60)
            if r.status_code == 200:
                return r.json()
            log(f"POST {body.get('type')} HTTP {r.status_code} {r.text[:120]!r}")
        except Exception as e:  # noqa: BLE001
            log(f"POST error {e}")
        time.sleep(3 * (i + 1))
    return None


def main():
    os.makedirs(OUT, exist_ok=True)
    vs = get("https://stats-data.hyperliquid.xyz/Mainnet/vaults")
    top, hlp = [], HLP_FALLBACK
    if isinstance(vs, list):
        log(f"bovedas: {len(vs)}; claves de la primera: {list(vs[0].keys()) if vs else None}")
        if vs:
            log("ejemplo:", json.dumps(vs[0])[:600])
        rows = []
        for v in vs:
            s = v.get("summary") or {}
            rows.append(dict(name=s.get("name"), addr=s.get("vaultAddress"), leader=s.get("leader"), tvl=float(s.get("tvl") or 0),
                             closed=s.get("isClosed"), apr=v.get("apr"), pnls=v.get("pnls")))
        rows.sort(key=lambda z: -z["tvl"])
        top = rows[:40]
        for r in rows:
            if r["name"] and "hyperliquidity provider" in r["name"].lower():
                hlp = r["addr"]
                log(f"HLP: {r['name']} {hlp} tvl {r['tvl']:.0f} apr {r['apr']}")
                break
        json.dump(top, open(f"{OUT}/hl_vaults_top.json", "w"))
    addrs = [hlp] + [r["addr"] for r in top[:6] if r["addr"] and r["addr"] != hlp][:5]
    for a in addrs:
        d = post({"type": "vaultDetails", "vaultAddress": a})
        if d is None:
            continue
        pf = d.get("portfolio") if isinstance(d, dict) else None
        log(f"vaultDetails {a[:10]}: claves {list(d.keys()) if isinstance(d, dict) else type(d)}; periodos {[p[0] for p in pf] if pf else None}")
        if pf:
            for name, blk in pf:
                log(f"   {name}: puntos valor {len(blk.get('accountValueHistory', []))}, pnl {len(blk.get('pnlHistory', []))}")
        json.dump(d, open(f"{OUT}/hl_vault_{a}.json", "w"))
        time.sleep(0.5)
    pools = get("https://yields.llama.fi/pools")
    if isinstance(pools, dict) and pools.get("data"):
        keep = [p for p in pools["data"] if p.get("stablecoin") and (p.get("tvlUsd") or 0) >= 20e6]
        keep.sort(key=lambda p: -(p.get("apy") or 0))
        log(f"DeFiLlama: {len(pools['data'])} pools, stablecoin con TVL>=20M: {len(keep)}")
        json.dump(keep, open(f"{OUT}/llama_stable_pools.json", "w"))
    log("LISTO")


if __name__ == "__main__":
    main()
