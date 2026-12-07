"""P2: red de adelanto entre monedas.

Regla agnóstica: si la moneda A tuvo un movimiento grande la última hora
(fuera de su tercil medio de los últimos 30 días), tomo posición en la moneda B
a favor o en contra de ese movimiento por las siguientes 1h o 4h.
400 pares (incluye A=B) x 2 horizontes. Retorno crudo de B. Costo 0.10% ida y vuelta.
"""
import numpy as np
import pandas as pd

from panel import bh, build, pval, tstat_by_day

COST = 0.001


def main():
    P = build()
    r1 = P["r1"]
    lo = r1.shift(1).rolling(720, min_periods=300).quantile(1 / 3)
    hi = r1.shift(1).rolling(720, min_periods=300).quantile(2 / 3)
    sig = pd.DataFrame(np.where(r1 > hi, 1.0, np.where(r1 < lo, -1.0, 0.0)), index=r1.index, columns=r1.columns)
    sig = sig.where(lo.notna())
    sp = P["split"]
    coins = list(r1.columns)
    rows = []
    for A in coins:
        sA = sig[A]
        for B in coins:
            for h in (1, 4):
                x = (sA * P["fwd"][h][B]).replace(0, np.nan)  # solo horas con señal
                for part in ("train",):
                    m = sp == part
                    mean, t, k = tstat_by_day(x[m].values, x[m].index.values)
                rows.append({"A": A, "B": B, "h": h, "train_bps": mean * 1e4, "train_t": t, "p": pval(t)})
    res = pd.DataFrame(rows)
    res["bh"] = bh(res["p"].fillna(1).values)
    print(f"P2 | pruebas: {len(res)} | p<0.05 crudo: {(res.p<0.05).sum()} (azar ~{0.05*len(res):.0f}) | sobreviven BH: {res.bh.sum()}")
    surv = res[res["bh"]]
    out = []
    for r in surv.itertuples():
        sgn = np.sign(r.train_bps)
        x = sgn * sig[r.A] * P["fwd"][r.h][r.B]
        x = x[sig[r.A] != 0]
        rec = {"A": r.A, "B": r.B, "h": r.h, "train_bps": r.train_bps, "train_t": r.train_t}
        for part in ("val", "hold"):
            xs = x[sp.reindex(x.index) == part]
            m, t, k = tstat_by_day(xs.values, xs.index.values)
            mn, tn, _ = tstat_by_day(xs.values - COST, xs.index.values)
            rec.update({f"{part}_bps": m * 1e4, f"{part}_t": t, f"{part}_neto_bps": mn * 1e4, f"{part}_neto_t": tn})
        out.append(rec)
    out = pd.DataFrame(out)
    if out.empty:
        print("P2: ningún par sobrevive la corrección.")
        return
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print(out.sort_values("train_t", key=abs, ascending=False).head(25).round(2).to_string(index=False))
    ok = out[(out["val_t"] >= 2) & (out["hold_t"] >= 2)]
    print(f"pasan val y holdout (bruto): {len(ok)}")
    good = ok[(ok["hold_neto_bps"] >= 20) & (ok["hold_neto_t"] >= 2)]
    print(f"P2 VALE LA PENA: {len(good)}" if len(good) else "P2: ninguno deja >= 0.20% neto por operación en holdout.")


if __name__ == "__main__":
    main()
