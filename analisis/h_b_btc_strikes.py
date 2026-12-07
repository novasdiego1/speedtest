"""H-B: mercados de BTC por precio en Polymarket vs modelo lognormal.

Para cada mercado tipo "¿BTC above $K on <fecha>?" (y between / below / reach / dip)
calculamos la probabilidad teórica con el precio spot de Binance y la volatilidad
realizada reciente. Si el modelo difiere del precio de Polymarket por más de un
umbral, compramos el lado barato. Costo: 1 centavo sobre el precio observado.
Clúster = día de resolución (todos los strikes del mismo día están correlacionados).
"""
import math
import re
import sys

import numpy as np
import pandas as pd

from common import evaluate, holdout_pass, show

H = 3600
COST = 0.01
OFFSETS = {"2h": 2 * H, "12h": 12 * H, "2d": 48 * H}
EDGES = [0.05, 0.10, 0.15]

NUM = r"\$?\s*([\d][\d,]*(?:\.\d+)?)\s*([kK])?"


def _num(s, k):
    v = float(s.replace(",", ""))
    if k:
        v *= 1000
    if v < 1000:  # "100" en "100k" mal parseado
        v *= 1000
    return v


def parse(q):
    ql = q.lower()
    if not re.search(r"\b(bitcoin|btc)\b", ql) or re.search(r"\b(eth|ethereum|solana|xrp|dominance|etf|microstrategy|mstr|reserve)\b", ql):
        return None
    m = re.search(r"between\s+" + NUM + r"\s+and\s+" + NUM, q, re.I)
    if m:
        return ("between", _num(m.group(1), m.group(2)), _num(m.group(3), m.group(4)))
    m = re.search(r"\b(above|greater than|over|higher than)\s+" + NUM, q, re.I)
    if m:
        return ("above", _num(m.group(2), m.group(3)), None)
    m = re.search(r"\b(below|less than|under|lower than)\s+" + NUM, q, re.I)
    if m:
        return ("below", _num(m.group(2), m.group(3)), None)
    m = re.search(r"\b(reach|hit|touch)\s+" + NUM, q, re.I)
    if m:
        return ("reach", _num(m.group(2), m.group(3)), None)
    m = re.search(r"\b(dip|drop|fall)\s+(?:to|below)?\s*" + NUM, q, re.I)
    if m:
        return ("dip", _num(m.group(2), m.group(3)), None)
    return None


def N(x):
    return 0.5 * math.erfc(-x / math.sqrt(2))


def model_prob(kind, k1, k2, S, sig_h, tau_h):
    if tau_h <= 0 or sig_h <= 0 or S <= 0:
        return np.nan
    s = sig_h * math.sqrt(tau_h)
    if kind == "above":
        return N((math.log(S / k1) - 0.5 * s * s) / s)
    if kind == "below":
        return 1 - N((math.log(S / k1) - 0.5 * s * s) / s)
    if kind == "between":
        lo, hi = min(k1, k2), max(k1, k2)
        return N((math.log(S / lo) - 0.5 * s * s) / s) - N((math.log(S / hi) - 0.5 * s * s) / s)
    if kind == "reach":
        return np.nan if S >= k1 else min(1.0, 2 * N(-math.log(k1 / S) / s))
    if kind == "dip":
        return np.nan if S <= k1 else min(1.0, 2 * N(math.log(k1 / S) / s))
    return np.nan


def build(data):
    mk = pd.read_csv(f"{data}/markets.csv.gz")
    mk = mk[mk["group"] == "btc"].copy()
    mk = mk[mk["outcome0"].str.lower().eq("yes")]
    parsed = mk["question"].map(parse)
    mk = mk[parsed.notna()].copy()
    mk[["kind", "k1", "k2"]] = pd.DataFrame(parsed.dropna().tolist(), index=mk.index)
    mk["T"] = mk["end_ts"]  # hora de resolución programada
    px = pd.read_csv(f"{data}/prices.csv.gz")
    c = pd.read_csv(f"{data}/candles.csv.gz")
    btc = c[c["sym"] == "BTC"].sort_values("close_ts").set_index("close_ts")["close"]
    lr = np.log(btc).diff()
    vol30 = lr.rolling(24 * 30, min_periods=24 * 20).std()
    vol7 = lr.rolling(24 * 7, min_periods=24 * 5).std()
    return mk, px, btc, vol30, vol7


def samples(mk, px, btc, vol, offset, max_stale=2 * H, align_to_quote=True):
    q = mk.assign(at=(mk["T"] - offset).astype("int64"))
    q = q[q["at"] > q["start_ts"].fillna(0)]
    q = q.sort_values("at")
    p2 = px.rename(columns={"t": "pt", "token": "token0"}).sort_values("pt")
    s = pd.merge_asof(q, p2, left_on="at", right_on="pt", by="token0", direction="backward")
    s = s[(s["at"] - s["pt"] <= max_stale)].dropna(subset=["p"])
    # Sin mirar el futuro: BTC y volatilidad a la hora de la cotización de Polymarket,
    # no a la hora de muestreo (si la cotización está vieja, BTC ya se movió después).
    ref = s["pt"] if align_to_quote else s["at"]
    hr = (ref // H) * H  # última vela cerrada antes de la cotización
    s = s.assign(at=ref.values)
    s["S"] = btc.reindex(hr.values).values
    s["sig"] = vol.reindex(hr.values).values
    s = s.dropna(subset=["S", "sig"])
    s["model"] = [model_prob(k, a, b, S, sg, (T - t) / H) for k, a, b, S, sg, T, t in
                  zip(s["kind"], s["k1"], s["k2"], s["S"], s["sig"], s["T"], s["at"])]
    s = s.dropna(subset=["model"])
    s = s[(s["p"] > 0.02) & (s["p"] < 0.98)]
    return s


def trades(s, edge):
    d = s["model"] - s["p"]
    yes = s[d > edge]
    no = s[d < -edge]
    r_yes = yes["won0"] / (yes["p"] + COST) - 1
    r_no = (1 - no["won0"]) / ((1 - no["p"]) + COST) - 1
    t = pd.concat([pd.DataFrame({"time": yes["at"], "ret": r_yes, "cluster": yes["T"] // 86400}),
                   pd.DataFrame({"time": no["at"], "ret": r_no, "cluster": no["T"] // 86400})])
    return t


def main(data="data"):
    mk, px, btc, vol30, vol7 = build(data)
    print(f"H-B | mercados BTC parseados: {len(mk)}")
    print(mk["kind"].value_counts().to_string())
    cfgs = {}
    for vname, vol in (("vol30d", vol30), ("vol7d", vol7)):
        for oname, off in OFFSETS.items():
            s = samples(mk, px, btc, vol, off)
            if vname == "vol30d" and oname == "12h":
                err_m = ((s["model"] - s["won0"]) ** 2).mean()
                err_p = ((s["p"] - s["won0"]) ** 2).mean()
                print(f"Brier (menor = mejor) a 12h: modelo {err_m:.4f} vs Polymarket {err_p:.4f}  (n={len(s)})")
            for e in EDGES:
                cfgs[f"{vname} {oname} edge>{e:.2f}"] = trades(s, e)
    tab, w = evaluate(cfgs, "H-B")
    show(tab)
    if w is None:
        print("H-B: NINGUNA configuración pasa entrenamiento + validación.")
        return None
    print(f"H-B candidata: {w['config']} | holdout media {w['hold_media%']:.3f}% t={w['hold_t']:.2f} k={w['hold_k']}")
    print("H-B PASA HOLDOUT" if holdout_pass(w) else "H-B FALLA EN HOLDOUT")
    return w


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data")
